//! Single-environment state machine wrapping `jackdaw_core::game::Game`.
//!
//! Features:
//! - Semantic fixed-slot action space (`ACTION_DIM = 1377`).
//! - 100% pure RL learned Joker & Hand ordering (`SwapJokerRight`, `SwapHandRight`, `SortHand`)
//!   protected by both a per-turn free-move budget and an exact visited-order cycle guard.
//! - Full 1..=3 card targeting sub-phase (`TargetSelect`) for every Tarot & Spectral card
//!   (both owned consumables and Arcana/Spectral booster packs), honoring Cerulean Bell.
//! - Outcome-aligned milestone or win-only rewards (zero myopic build shaping).
//! - Snapshot/restore and `resample_hidden(seed)` for late-ante boss practice & zero-leak tests.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::game::Game;
use jackdaw_core::rng::Rng;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{BlindSlot, GameState, HandSort, Phase};
use jackdaw_data::{CenterId, center_by_key};

use crate::constants::{
    ACT_BUY_AND_USE_START, ACT_BUY_SHOP_START, ACT_CANCEL_TARGET, ACT_CASH_OUT, ACT_CONFIRM_TARGET,
    ACT_DISCARD_START, ACT_META_START, ACT_NEXT_ROUND, ACT_OPEN_BOOSTER_START, ACT_PICK_PACK_START,
    ACT_PLAY_START, ACT_REDEEM_VOUCHER_START, ACT_REROLL_BOSS, ACT_REROLL_SHOP, ACT_SELECT_BLIND,
    ACT_SELL_CONSUMABLE_START, ACT_SELL_JOKER_START, ACT_SKIP_BLIND, ACT_SKIP_PACK,
    ACT_SORT_HAND_RANK, ACT_SORT_HAND_SUIT, ACT_SWAP_HAND_RIGHT_START, ACT_SWAP_JOKER_RIGHT_START,
    ACT_TARGET_CARD_START, ACT_USE_CONSUMABLE_START, ACTION_DIM, HAND_WINDOW, MAX_BOOSTER_TOKENS,
    MAX_CONSUMABLE_TOKENS, MAX_HAND_TOKENS, MAX_JOKER_TOKENS, MAX_PACK_TOKENS,
    MAX_SHOP_CARD_TOKENS, MAX_VOUCHER_TOKENS, SUBSETS,
};
use crate::obs::{ObsOut, TargetSelectView, encode_obs};
use crate::preview::compute_play_previews;

const BALATRO_SEED_ALPHABET: &[u8] = b"123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewardMode {
    /// Outcome-only sparse milestones: +0.10 per blind cleared (+0.15 extra on Boss) + 4.0 win.
    Milestone,
    /// Pure terminal win signal (+1.0 on Ante 8 clear, 0.0 otherwise).
    WinOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingKind {
    UseConsumable(usize),
    BuyAndUse(usize),
    PickPackCard(usize),
}

#[derive(Clone, Copy, Debug)]
struct PendingTarget {
    kind: PendingKind,
    card_sort_id: u32,
    center: CenterId,
    check_use: bool,
    min_cards: usize,
    max_cards: usize,
    selected_mask: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StepResult {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub ep_won: bool,
    pub ep_ante: f32,
    pub ep_rounds: f32,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn random_balatro_seed(state: &mut u64) -> String {
    let mut val = splitmix64(state);
    let mut buf = [0u8; 8];
    let n = BALATRO_SEED_ALPHABET.len() as u64;
    for b in &mut buf {
        let rem = (val % n) as usize;
        val /= n;
        *b = BALATRO_SEED_ALPHABET[rem];
    }
    String::from_utf8(buf.to_vec()).expect("ascii seed")
}

/// Hash the current (joker sort_ids, hand sort_ids) order for exact cycle prevention.
fn order_hash(joker_ids: &[u32], hand_ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, x: u64| {
        *h ^= x;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, joker_ids.len() as u64);
    for &id in joker_ids {
        mix(&mut h, u64::from(id));
    }
    mix(&mut h, 0xffff_ffff);
    mix(&mut h, hand_ids.len() as u64);
    for &id in hand_ids {
        mix(&mut h, u64::from(id));
    }
    h
}

/// Whether the run counts as won, mirroring `jackdaw_env::reward::run_won`.
///
/// Balatro sets `G.GAME.won` before the game-over test for the boss of exactly
/// `win_ante` (G260), so a loss to the Ante-8 Boss leaves `won == true`; that is
/// not a victory. A loss later in Endless mode keeps the win.
#[inline]
fn is_run_won(gs: &GameState) -> bool {
    gs.won && !(gs.phase == Phase::GameOver && gs.round_resets.ante == gs.win_ante)
}

pub struct SingleEnv {
    pub game: Game,
    scratch: Game,
    back_keys: Vec<CenterId>,
    stakes: Vec<u8>,
    max_steps: u32,
    max_free_moves: u8,
    pub reward_mode: RewardMode,
    pub zero_previews: bool,
    pub auto_reset: bool,
    pub endless: bool,

    rng_state: u64,
    step_count: u32,
    free_moves_used: u8,
    target_cancels_this_turn: u8,
    visited_orders: Vec<u64>,
    pending_target: Option<PendingTarget>,
    blinds_cleared: u32,
}

impl SingleEnv {
    pub fn new(
        env_idx: usize,
        base_seed: u64,
        back_keys: Vec<CenterId>,
        stakes: Vec<u8>,
        max_steps: u32,
        max_free_moves: u8,
        reward_mode: RewardMode,
        zero_previews: bool,
        auto_reset: bool,
        endless: bool,
    ) -> Self {
        let mut rng_state = base_seed
            .wrapping_add((env_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0xA076_1D64_78BD_642F;
        let back = back_keys[env_idx % back_keys.len()];
        let stake = stakes[env_idx % stakes.len()];
        let seed = random_balatro_seed(&mut rng_state);
        let game = Game::new_run(&RunSpec {
            back,
            stake,
            seed,
            challenge: None,
        })
        .expect("valid RunSpec");
        let scratch = game.clone();

        let mut env = SingleEnv {
            game,
            scratch,
            back_keys,
            stakes,
            max_steps,
            max_free_moves,
            reward_mode,
            zero_previews,
            auto_reset,
            endless,
            rng_state,
            step_count: 0,
            free_moves_used: 0,
            target_cancels_this_turn: 0,
            visited_orders: Vec::with_capacity(16),
            pending_target: None,
            blinds_cleared: 0,
        };
        env.clear_free_move_history();
        env
    }

    fn clear_free_move_history(&mut self) {
        self.free_moves_used = 0;
        self.target_cancels_this_turn = 0;
        self.visited_orders.clear();
        let j = self.game.gs.areas.ids(AreaId::Jokers);
        let h = self.game.gs.areas.ids(AreaId::Hand);
        self.visited_orders.push(order_hash(&j, &h));
    }

    fn record_current_order(&mut self) {
        let j = self.game.gs.areas.ids(AreaId::Jokers);
        let h = self.game.gs.areas.ids(AreaId::Hand);
        let hash = order_hash(&j, &h);
        if !self.visited_orders.contains(&hash) {
            self.visited_orders.push(hash);
        }
    }

    /// Reset to a freshly generated random seed (or explicit seed/back/stake).
    pub fn reset(
        &mut self,
        explicit_seed: Option<&str>,
        back_key: Option<&str>,
        stake: Option<u8>,
    ) {
        let back = back_key.and_then(center_by_key).unwrap_or_else(|| {
            let idx = (splitmix64(&mut self.rng_state) as usize) % self.back_keys.len();
            self.back_keys[idx]
        });
        let st = stake.unwrap_or_else(|| {
            let idx = (splitmix64(&mut self.rng_state) as usize) % self.stakes.len();
            self.stakes[idx]
        });
        let seed = explicit_seed
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| random_balatro_seed(&mut self.rng_state));

        self.game = Game::new_run(&RunSpec {
            back,
            stake: st,
            seed,
            challenge: None,
        })
        .expect("valid RunSpec");
        self.step_count = 0;
        self.pending_target = None;
        self.blinds_cleared = 0;
        self.clear_free_move_history();
    }

    /// Serialize canonical JSON snapshot bytes for saved-state boss practice.
    pub fn snapshot_json(&self) -> String {
        self.game.snapshot().to_string()
    }

    /// Restore from canonical JSON snapshot, optionally resampling all hidden state (deck order + RNG).
    pub fn restore_snapshot(
        &mut self,
        json_str: &str,
        resample_seed: Option<u64>,
    ) -> Result<(), String> {
        let val: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| format!("invalid snapshot json: {e}"))?;
        let mut restored =
            Game::from_snapshot(&val).map_err(|e| format!("snapshot load error: {e}"))?;
        if let Some(seed_u64) = resample_seed {
            resample_hidden_state(&mut restored, seed_u64);
        }
        self.game = restored;
        self.step_count = 0;
        self.pending_target = None;
        self.blinds_cleared = 0;
        self.clear_free_move_history();
        Ok(())
    }

    /// Resample hidden state in place (unseen deck order + RNG streams) without altering public state.
    pub fn resample_hidden(&mut self, seed_u64: u64) {
        resample_hidden_state(&mut self.game, seed_u64);
    }

    fn forced_card_index(&self) -> Option<usize> {
        self.game
            .gs
            .areas
            .hand()
            .iter()
            .position(|c| c.ability.forced_selection)
    }

    /// True if this step belongs to the slow macro (between-blind) SMDP chain.
    pub fn is_macro_step(&self) -> bool {
        self.game.gs.phase != Phase::SelectingHand
    }

    fn target_select_view(&self) -> TargetSelectView {
        match self.pending_target {
            Some(pt) => TargetSelectView {
                active: true,
                selected_mask: pt.selected_mask,
                min_cards: pt.min_cards,
                max_cards: pt.max_cards,
                source_center: Some(pt.center),
            },
            None => TargetSelectView::default(),
        }
    }

    /// Extract selected hand indices from a bitmask in ascending slot order.
    fn mask_to_indices(mask: u32) -> Vec<usize> {
        let mut out = Vec::with_capacity(mask.count_ones() as usize);
        let mut m = mask;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            out.push(bit);
            m &= m - 1;
        }
        out
    }

    /// Build the exact legality mask over `ACTION_DIM = 1377` (`0` = illegal, `1` = legal).
    pub fn write_action_mask(&self, mask: &mut [u8]) {
        debug_assert_eq!(mask.len(), ACTION_DIM);
        mask.fill(0);

        let gs = &self.game.gs;
        if gs.phase == Phase::GameOver {
            return;
        }

        // Sub-phase: selecting 1..=max_cards hand targets for a chosen Tarot/Spectral.
        // Monotonic (add-only): once selected, a card is masked out so toggling cannot loop.
        if let Some(pt) = self.pending_target {
            let hand_len = gs.areas.hand().len().min(MAX_HAND_TOKENS);
            let cur_count = pt.selected_mask.count_ones() as usize;
            let mut any_select_legal = false;

            if cur_count < pt.max_cards {
                for i in 0..hand_len {
                    let bit = 1u32 << i;
                    if (pt.selected_mask & bit) != 0 {
                        continue;
                    }
                    // If adding card `i` hits max_cards, ensure the resulting target set is usable
                    // (e.g. prevents Aura from selecting an already-editioned dead-end card).
                    if cur_count + 1 == pt.max_cards {
                        let next_sel = Self::mask_to_indices(pt.selected_mask | bit);
                        if !self
                            .game
                            .usable_with(pt.card_sort_id, &next_sel, pt.check_use)
                        {
                            continue;
                        }
                    }
                    mask[ACT_TARGET_CARD_START + i] = 1;
                    any_select_legal = true;
                }
            }

            if cur_count >= pt.min_cards && cur_count <= pt.max_cards {
                let sel = Self::mask_to_indices(pt.selected_mask);
                if self.game.usable_with(pt.card_sort_id, &sel, pt.check_use) {
                    mask[ACT_CONFIRM_TARGET] = 1;
                }
            }

            // Allow cancel only once per turn, or as an emergency fallback if no select or confirm is legal.
            let can_confirm = mask[ACT_CONFIRM_TARGET] != 0;
            if self.target_cancels_this_turn == 0 || (!can_confirm && !any_select_legal) {
                mask[ACT_CANCEL_TARGET] = 1;
            }
            return;
        }

        let can_free_move = self.free_moves_used < self.max_free_moves;
        let forced = self.forced_card_index();
        let forced_bit: u16 = match forced {
            Some(f) if f < HAND_WINDOW => 1u16 << f,
            _ => 0,
        };
        let forced_outside_window = forced.is_some_and(|f| f >= HAND_WINDOW);

        match gs.phase {
            Phase::BlindSelect => {
                mask[ACT_SELECT_BLIND] = 1;
                if matches!(
                    gs.blind_on_deck.unwrap_or(BlindSlot::Small),
                    BlindSlot::Small | BlindSlot::Big
                ) {
                    mask[ACT_SKIP_BLIND] = 1;
                }
                if self.game.boss_reroll_allowed() {
                    mask[ACT_REROLL_BOSS] = 1;
                }
            }
            Phase::SelectingHand => {
                let n_hand = gs.areas.hand().len();
                let n_win = n_hand.min(HAND_WINDOW);
                let subsets = &*SUBSETS;

                if n_win > 0 && !forced_outside_window {
                    let can_play = gs.current_round.hands_left > 0.0;
                    let can_discard = gs.current_round.discards_left > 0.0;
                    if can_play || can_discard {
                        for (s_idx, entry) in subsets.iter().enumerate() {
                            if usize::from(entry.max_idx) >= n_win {
                                continue;
                            }
                            if forced_bit != 0 && (entry.bitmask & forced_bit) == 0 {
                                continue;
                            }
                            if can_play {
                                mask[ACT_PLAY_START + s_idx] = 1;
                            }
                            if can_discard {
                                mask[ACT_DISCARD_START + s_idx] = 1;
                            }
                        }
                    }
                }

                if can_free_move && n_hand > 1 {
                    if !self.would_revisit_hand_sort(HandSort::Desc) {
                        mask[ACT_SORT_HAND_RANK] = 1;
                    }
                    if !self.would_revisit_hand_sort(HandSort::SuitDesc) {
                        mask[ACT_SORT_HAND_SUIT] = 1;
                    }
                    self.mark_hand_swaps(mask);
                } else if forced_outside_window && n_hand > 1 {
                    // Always allow swapping a forced card > index 9 back into the 10-card window.
                    self.mark_hand_swaps(mask);
                }
            }
            Phase::RoundEval => {
                mask[ACT_CASH_OUT] = 1;
            }
            Phase::Shop => {
                for act in self.game.legal_actions() {
                    match act {
                        Action::BuyCard(i) if i < MAX_SHOP_CARD_TOKENS => {
                            mask[ACT_BUY_SHOP_START + i] = 1;
                        }
                        Action::BuyAndUse { index: i, .. } if i < MAX_SHOP_CARD_TOKENS => {
                            mask[ACT_BUY_AND_USE_START + i] = 1;
                        }
                        Action::RedeemVoucher(i) if i < MAX_VOUCHER_TOKENS => {
                            mask[ACT_REDEEM_VOUCHER_START + i] = 1;
                        }
                        Action::OpenBooster(i) if i < MAX_BOOSTER_TOKENS => {
                            mask[ACT_OPEN_BOOSTER_START + i] = 1;
                        }
                        Action::Reroll => mask[ACT_REROLL_SHOP] = 1,
                        Action::NextRound => mask[ACT_NEXT_ROUND] = 1,
                        _ => {}
                    }
                }
            }
            Phase::PackOpening => {
                for act in self.game.legal_actions() {
                    match act {
                        Action::PickPackCard { index: i, .. } if i < MAX_PACK_TOKENS => {
                            mask[ACT_PICK_PACK_START + i] = 1;
                        }
                        Action::SkipPack => mask[ACT_SKIP_PACK] = 1,
                        _ => {}
                    }
                }
                if can_free_move && gs.areas.hand().len() > 1 {
                    self.mark_hand_swaps(mask);
                }
            }
            Phase::GameOver => {}
        }

        // Anytime actions: Sell Jokers, Sell Consumables, Use Consumables, Swap Jokers.
        for (i, j) in gs.areas.jokers().iter().take(MAX_JOKER_TOKENS).enumerate() {
            if jackdaw_core::legal::can_sell(j, AreaId::Jokers) {
                mask[ACT_SELL_JOKER_START + i] = 1;
            }
        }
        for (i, c) in gs
            .areas
            .consumables()
            .iter()
            .take(MAX_CONSUMABLE_TOKENS)
            .enumerate()
        {
            if jackdaw_core::legal::can_sell(c, AreaId::Consumables) {
                mask[ACT_SELL_CONSUMABLE_START + i] = 1;
            }
            if self.game.consumable_usable(c.sort_id, true) {
                mask[ACT_USE_CONSUMABLE_START + i] = 1;
            }
        }
        if can_free_move {
            self.mark_joker_swaps(mask);
        }
    }

    fn mark_joker_swaps(&self, mask: &mut [u8]) {
        let jokers = self.game.gs.areas.jokers();
        let n = jokers.len().min(MAX_JOKER_TOKENS);
        if n <= 1 {
            return;
        }
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h_ids = self.game.gs.areas.ids(AreaId::Hand);
        for i in 0..n - 1 {
            if jokers[i].pinned || jokers[i + 1].pinned {
                continue;
            }
            let mut next_j = j_ids.clone();
            next_j.swap(i, i + 1);
            let h = order_hash(&next_j, &h_ids);
            if !self.visited_orders.contains(&h) {
                mask[ACT_SWAP_JOKER_RIGHT_START + i] = 1;
            }
        }
    }

    fn mark_hand_swaps(&self, mask: &mut [u8]) {
        let hand = self.game.gs.areas.hand();
        let n = hand.len().min(MAX_HAND_TOKENS);
        if n <= 1 {
            return;
        }
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h_ids = self.game.gs.areas.ids(AreaId::Hand);
        for i in 0..n - 1 {
            let mut next_h = h_ids.clone();
            next_h.swap(i, i + 1);
            let h = order_hash(&j_ids, &next_h);
            if !self.visited_orders.contains(&h) {
                mask[ACT_SWAP_HAND_RIGHT_START + i] = 1;
            }
        }
    }

    fn would_revisit_hand_sort(&self, mode: HandSort) -> bool {
        let hand = self.game.gs.areas.hand();
        let mut keyed: Vec<(f64, u32)> = hand
            .iter()
            .map(|c| (c.get_nominal(mode == HandSort::SuitDesc), c.sort_id))
            .collect();
        // Descending nominal sort matching CardArea:sort.
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sorted_ids: Vec<u32> = keyed.into_iter().map(|(_, id)| id).collect();
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h = order_hash(&j_ids, &sorted_ids);
        self.visited_orders.contains(&h)
    }

    /// Encode full observation + play previews + action mask into caller buffers.
    pub fn write_state(
        &mut self,
        obs_out: &mut ObsOut<'_>,
        previews_out: &mut [f32],
        mask_out: &mut [u8],
    ) {
        let tview = self.target_select_view();
        encode_obs(
            &self.game,
            tview,
            self.free_moves_used,
            self.max_free_moves,
            obs_out,
        );
        let forced = self.forced_card_index();
        let skip_previews = self.zero_previews || self.pending_target.is_some();
        compute_play_previews(
            &self.game,
            &mut self.scratch,
            forced,
            skip_previews,
            previews_out,
        );
        self.write_action_mask(mask_out);
    }

    /// Enter `TargetSelect` if the consumable requires hand card targets, else return `None`.
    fn maybe_start_target_select(
        &mut self,
        kind: PendingKind,
        card_sort_id: u32,
        center: CenterId,
        check_use: bool,
    ) -> bool {
        let Some(min_cards) = self.game.selection_size(card_sort_id) else {
            return false;
        };
        let max_cards = if center.get().name == "Aura" {
            1
        } else {
            center
                .get()
                .config_num("max_highlighted")
                .map_or(min_cards, |v| v as usize)
        };
        let mut selected_mask = 0u32;
        if let Some(forced) = self.forced_card_index()
            && forced < MAX_HAND_TOKENS
        {
            selected_mask |= 1u32 << forced;
        }
        self.pending_target = Some(PendingTarget {
            kind,
            card_sort_id,
            center,
            check_use,
            min_cards,
            max_cards: max_cards.max(min_cards),
            selected_mask,
        });
        true
    }

    /// Execute one discrete action ID in `0..ACTION_DIM`.
    pub fn step(
        &mut self,
        action_id: usize,
        obs_out: &mut ObsOut<'_>,
        previews_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> StepResult {
        self.step_count = self.step_count.saturating_add(1);
        let phase_before = self.game.gs.phase;
        let was_boss = self.game.gs.blind.as_ref().is_some_and(|b| b.boss);
        let mut is_free_move = false;
        let mut refused = false;

        if let Some(mut pt) = self.pending_target {
            if (ACT_TARGET_CARD_START..ACT_TARGET_CARD_START + MAX_HAND_TOKENS).contains(&action_id)
            {
                let idx = action_id - ACT_TARGET_CARD_START;
                let bit = 1u32 << idx;
                let hand_len = self.game.gs.areas.hand().len().min(MAX_HAND_TOKENS);
                if idx < hand_len
                    && (pt.selected_mask & bit) == 0
                    && (pt.selected_mask.count_ones() as usize) < pt.max_cards
                {
                    pt.selected_mask |= bit;
                    self.pending_target = Some(pt);
                } else {
                    refused = true;
                }
            } else if action_id == ACT_CONFIRM_TARGET {
                let targets = Some(Self::mask_to_indices(pt.selected_mask));
                self.pending_target = None;
                let act = match pt.kind {
                    PendingKind::UseConsumable(index) => Action::UseConsumable { index, targets },
                    PendingKind::BuyAndUse(index) => Action::BuyAndUse { index, targets },
                    PendingKind::PickPackCard(index) => Action::PickPackCard { index, targets },
                };
                if self.game.step(&act).is_err() {
                    refused = true;
                }
            } else if action_id == ACT_CANCEL_TARGET {
                self.pending_target = None;
                self.target_cancels_this_turn = self.target_cancels_this_turn.saturating_add(1);
                is_free_move = true;
            } else {
                refused = true;
            }
        } else {
            let core_action: Option<Action> = if action_id < ACT_DISCARD_START {
                let entry = SUBSETS[action_id - ACT_PLAY_START];
                let cards: Vec<usize> = entry.cards[..usize::from(entry.len)]
                    .iter()
                    .map(|&c| usize::from(c))
                    .collect();
                Some(Action::PlayHand(cards))
            } else if action_id < ACT_META_START {
                let entry = SUBSETS[action_id - ACT_DISCARD_START];
                let cards: Vec<usize> = entry.cards[..usize::from(entry.len)]
                    .iter()
                    .map(|&c| usize::from(c))
                    .collect();
                Some(Action::Discard(cards))
            } else if action_id == ACT_SELECT_BLIND {
                Some(Action::SelectBlind)
            } else if action_id == ACT_SKIP_BLIND {
                Some(Action::SkipBlind)
            } else if action_id == ACT_REROLL_BOSS {
                Some(Action::RerollBoss)
            } else if action_id == ACT_CASH_OUT {
                Some(Action::CashOut)
            } else if action_id == ACT_REROLL_SHOP {
                Some(Action::Reroll)
            } else if action_id == ACT_NEXT_ROUND {
                Some(Action::NextRound)
            } else if action_id == ACT_SKIP_PACK {
                Some(Action::SkipPack)
            } else if action_id == ACT_SORT_HAND_RANK {
                is_free_move = true;
                Some(Action::SortHand(HandSort::Desc))
            } else if action_id == ACT_SORT_HAND_SUIT {
                is_free_move = true;
                Some(Action::SortHand(HandSort::SuitDesc))
            } else if (ACT_BUY_SHOP_START..ACT_BUY_AND_USE_START).contains(&action_id) {
                Some(Action::BuyCard(action_id - ACT_BUY_SHOP_START))
            } else if (ACT_BUY_AND_USE_START..ACT_REDEEM_VOUCHER_START).contains(&action_id) {
                let idx = action_id - ACT_BUY_AND_USE_START;
                if let Some(c) = self.game.gs.areas.shop_jokers().get(idx).copied() {
                    if self.maybe_start_target_select(
                        PendingKind::BuyAndUse(idx),
                        c.sort_id,
                        c.center,
                        false,
                    ) {
                        None
                    } else {
                        Some(Action::BuyAndUse {
                            index: idx,
                            targets: None,
                        })
                    }
                } else {
                    refused = true;
                    None
                }
            } else if (ACT_REDEEM_VOUCHER_START..ACT_OPEN_BOOSTER_START).contains(&action_id) {
                Some(Action::RedeemVoucher(action_id - ACT_REDEEM_VOUCHER_START))
            } else if (ACT_OPEN_BOOSTER_START..ACT_PICK_PACK_START).contains(&action_id) {
                Some(Action::OpenBooster(action_id - ACT_OPEN_BOOSTER_START))
            } else if (ACT_PICK_PACK_START..ACT_SELL_JOKER_START).contains(&action_id) {
                let idx = action_id - ACT_PICK_PACK_START;
                if let Some(c) = self.game.gs.areas.pack_cards().get(idx).copied() {
                    if c.center().consumeable
                        && self.maybe_start_target_select(
                            PendingKind::PickPackCard(idx),
                            c.sort_id,
                            c.center,
                            true,
                        )
                    {
                        None
                    } else {
                        Some(Action::PickPackCard {
                            index: idx,
                            targets: None,
                        })
                    }
                } else {
                    refused = true;
                    None
                }
            } else if (ACT_SELL_JOKER_START..ACT_SELL_CONSUMABLE_START).contains(&action_id) {
                Some(Action::SellCard {
                    area: AreaId::Jokers,
                    index: action_id - ACT_SELL_JOKER_START,
                })
            } else if (ACT_SELL_CONSUMABLE_START..ACT_USE_CONSUMABLE_START).contains(&action_id) {
                Some(Action::SellCard {
                    area: AreaId::Consumables,
                    index: action_id - ACT_SELL_CONSUMABLE_START,
                })
            } else if (ACT_USE_CONSUMABLE_START..ACT_SWAP_JOKER_RIGHT_START).contains(&action_id) {
                let idx = action_id - ACT_USE_CONSUMABLE_START;
                if let Some(c) = self.game.gs.areas.consumables().get(idx).copied() {
                    if self.maybe_start_target_select(
                        PendingKind::UseConsumable(idx),
                        c.sort_id,
                        c.center,
                        true,
                    ) {
                        None
                    } else {
                        Some(Action::UseConsumable {
                            index: idx,
                            targets: None,
                        })
                    }
                } else {
                    refused = true;
                    None
                }
            } else if (ACT_SWAP_JOKER_RIGHT_START..ACT_SWAP_HAND_RIGHT_START).contains(&action_id) {
                is_free_move = true;
                Some(Action::SwapJokersRight(
                    action_id - ACT_SWAP_JOKER_RIGHT_START,
                ))
            } else if (ACT_SWAP_HAND_RIGHT_START..ACT_TARGET_CARD_START).contains(&action_id) {
                is_free_move = true;
                Some(Action::SwapHandRight(action_id - ACT_SWAP_HAND_RIGHT_START))
            } else {
                refused = true;
                None
            };

            if let Some(act) = core_action
                && self.game.step(&act).is_err()
            {
                refused = true;
            }
        }

        if is_free_move {
            self.free_moves_used = self.free_moves_used.saturating_add(1);
            self.record_current_order();
        } else if self.pending_target.is_none() {
            self.clear_free_move_history();
        }

        // Compute outcome-aligned reward.
        let won = is_run_won(&self.game.gs);
        let terminated = if self.endless {
            self.game.gs.phase == Phase::GameOver
        } else {
            won || self.game.gs.phase == Phase::GameOver
        };
        let blind_cleared = phase_before == Phase::SelectingHand
            && (self.game.gs.phase == Phase::RoundEval || (!self.endless && won));
        if blind_cleared {
            self.blinds_cleared = self.blinds_cleared.saturating_add(1);
        }

        let mut reward = 0.0f32;
        match self.reward_mode {
            RewardMode::Milestone => {
                if is_free_move {
                    reward -= 0.001;
                }
                if blind_cleared {
                    reward += 0.10;
                    if was_boss {
                        reward += 0.15;
                    }
                }
                if won {
                    reward += 4.0;
                } else if terminated {
                    let target = self
                        .game
                        .gs
                        .blind
                        .as_ref()
                        .map_or(1.0, |b| b.chips.max(1.0));
                    let progress = (self.game.gs.chips / target).clamp(0.0, 0.99) as f32;
                    reward += 0.02 * progress;
                }
            }
            RewardMode::WinOnly => {
                if won {
                    reward += 1.0;
                }
            }
        }

        let truncated = !terminated && (refused || self.step_count >= self.max_steps);
        let ep_ante = self.game.gs.round_resets.ante as f32;
        let ep_rounds = self.blinds_cleared as f32;

        if (terminated || truncated) && self.auto_reset {
            self.reset(None, None, None);
        }

        self.write_state(obs_out, previews_out, mask_out);

        StepResult {
            reward,
            terminated,
            truncated,
            ep_won: won,
            ep_ante,
            ep_rounds,
        }
    }
}

/// Resample all hidden state (unseen draw-pile order + PRNG seed/streams) without changing any public state.
///
/// Guarantees: `encode_obs(before) == encode_obs(after)` byte-for-byte
pub fn resample_hidden_state(game: &mut Game, seed_u64: u64) {
    let mut rng_state = seed_u64 ^ 0xD1B5_4A32_D192_ED03;

    // 1) Shuffle the unseen draw pile via Fisher-Yates permutation on AreaId::Deck.
    let n = game.gs.areas.deck().len();
    if n > 1 {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (splitmix64(&mut rng_state) as usize) % (i + 1);
            order.swap(i, j);
        }
        game.gs.areas.reorder(AreaId::Deck, &order);
    }

    // 2) Replace the PRNG with a fresh seed (keeping roll_bound untouched).
    let old_bound = game.roll_bound();
    let fresh_seed = random_balatro_seed(&mut rng_state);
    game.gs.rng = Rng::new(&fresh_seed);
    game.set_roll_bound(old_bound);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS};
    use crate::obs::ObsOut;

    fn won_game(phase: Phase, ante: f64) -> Game {
        let mut game = Game::new_run(&RunSpec {
            back: center_by_key("b_red").expect("b_red"),
            stake: 1,
            seed: "G260TEST".to_owned(),
            challenge: None,
        })
        .expect("valid RunSpec");
        game.gs.won = true;
        game.gs.win_ante = 8.0;
        game.gs.phase = phase;
        game.gs.round_resets.ante = ante;
        game
    }

    #[test]
    fn ante8_boss_loss_is_not_a_win() {
        let game = won_game(Phase::GameOver, 8.0);
        assert!(!is_run_won(&game.gs));
    }

    #[test]
    fn ante8_clear_is_a_win() {
        let game = won_game(Phase::RoundEval, 8.0);
        assert!(is_run_won(&game.gs));
    }

    #[test]
    fn endless_loss_after_ante8_keeps_the_win() {
        let game = won_game(Phase::GameOver, 9.0);
        assert!(is_run_won(&game.gs));
    }

    /// Drive one `step` with a harmless out-of-range action to check the reported outcome.
    fn step_once(env: &mut SingleEnv) -> StepResult {
        let mut global = [0.0f32; D_GLOBAL];
        let mut tok_valid = [0u8; MAX_TOKENS];
        let mut tok_kind = [0i16; MAX_TOKENS];
        let mut tok_center = [0i16; MAX_TOKENS];
        let mut tok_slot = [0i16; MAX_TOKENS];
        let mut tok_feats = [0.0f32; MAX_TOKENS * D_TOKEN];
        let mut previews = [0.0f32; NUM_SUBSETS * D_PREVIEW];
        let mut mask = [0u8; ACTION_DIM];
        let mut obs = ObsOut {
            global: &mut global,
            tok_valid: &mut tok_valid,
            tok_kind: &mut tok_kind,
            tok_center: &mut tok_center,
            tok_slot: &mut tok_slot,
            tok_feats: &mut tok_feats,
        };
        env.step(ACTION_DIM, &mut obs, &mut previews, &mut mask)
    }

    fn test_env() -> SingleEnv {
        SingleEnv::new(
            0,
            0x5EED,
            vec![center_by_key("b_red").expect("b_red")],
            vec![1],
            100,
            3,
            RewardMode::Milestone,
            true,
            false,
            false,
        )
    }

    #[test]
    fn step_reports_ante8_boss_loss_as_not_won() {
        let mut env = test_env();
        env.game = won_game(Phase::GameOver, 8.0);

        let res = step_once(&mut env);
        assert!(!res.ep_won);
        assert!(res.terminated);
        assert!(res.reward < 4.0, "boss loss must not pay the win reward");
    }

    #[test]
    fn step_reports_ante8_clear_as_won() {
        let mut env = test_env();
        env.game = won_game(Phase::RoundEval, 8.0);

        let res = step_once(&mut env);
        assert!(res.ep_won);
        assert!(res.terminated);
        assert_eq!(res.reward, 4.0, "a true Ante-8 clear pays the win reward");
    }
}
