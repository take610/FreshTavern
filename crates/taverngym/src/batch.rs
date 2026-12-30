//! Batched environment for reinforcement-learning frameworks: many independent games
//! stepped together.
//!
//! Every game is a full eight-player lobby. The caller controls a fixed set of seats
//! (`controlled`: e.g. `[0]` for one learner against seven scripted bots, or all eight for
//! self-play); the other seats are played by [`crate::bot`]. A *slot* is one controlled
//! seat of one game: slot `i` is seat `controlled[i % k]` of game `i / k`, with
//! `k = controlled.len()`.
//!
//! One round of the protocol:
//! 1. [`BatchEnv::observe`] writes, for every slot, the player's observation
//!    ([`crate::obs::observe`]), its legal-action mask and whether it must act now
//!    (`ready`). Several seats of one game can be ready at once: the recruit phase is
//!    simultaneous.
//! 2. [`BatchEnv::step`] takes one action per slot (ignored for slots that are not ready),
//!    applies them seat by seat, lets the bots act, and runs every game on until one of its
//!    controlled seats must act again. Only the slots that were ready when the step began
//!    act; a seat that comes to need an action meanwhile acts after the next `observe`. It reports a [`SlotResult`] per slot: the reward
//!    (the placement reward when the seat's episode ends), whether it ended, the final
//!    placement, and whether the action was rejected.
//! 3. A game whose controlled seats (or only the learners among them,
//!    [`BatchEnv::set_learners`]) have all finished starts again with a new seed (its
//!    episode index goes up). Seeds follow from the environment's seed, the game's index
//!    and the episode index, so a run is reproducible.
//!
//! Some of the other seats can field the warbands of recorded games instead of the bot
//! ([`crate::recorded`], [`BatchEnv::set_recordings`]): each is drawn when a game starts, from
//! the game's seed.
//!
//! A share of the games can begin in the middle, from a position of a recorded game
//! ([`BatchEnv::set_practice`]): seat 0 takes the human's place and every other seat, controlled
//! or not, plays a recording.
//!
//! Games run on `threads` worker threads; results do not depend on the number of threads.
//! [`BatchEnv::save`] and [`BatchEnv::load`] copy a game and its episode state exactly
//! (JSON, random generator included).

use serde::{Deserialize, Serialize};

use crate::actions::N_ACTIONS;
use crate::bot;
use crate::config::RulesConfig;
use crate::engine::{Game, StoppedReason};
use crate::env::placement_reward;
use crate::guard;
use crate::obs::{OBS_CARDS, OBS_FLOATS, observe};
use crate::recorded::{self, Recording};
use crate::replay::Snapshot;
use crate::rng::Rng;
use crate::types::PlayerId;

/// One game of a [`BatchEnv`] and where its episode stands.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Episode {
    pub game: Game,
    /// The number of earlier episodes of this game index.
    pub index: u64,
    /// Per controlled seat: its episode has ended (eliminated, or the game is over).
    pub finished: Vec<bool>,
    /// Per seat: the recording it plays (an index into the environment's), if any.
    #[serde(default)]
    pub recorded: Vec<Option<usize>>,
    /// The turn it began on, for a game that began in the middle; else 0.
    #[serde(default)]
    pub practice: u32,
}

/// Which games begin in the middle: each new game does with chance `share`, on a turn of
/// `from..=to`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Practice {
    pub share: f64,
    pub from: u32,
    pub to: u32,
}

/// Which seats play recordings: each seat the caller does not control does with chance
/// `share`, with a recording drawn from the part `from..to` (0 to 1) of the list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecordedMix {
    pub share: f64,
    pub from: f64,
    pub to: f64,
}

impl Default for RecordedMix {
    fn default() -> Self {
        RecordedMix {
            share: 0.0,
            from: 0.0,
            to: 1.0,
        }
    }
}

/// What [`BatchEnv::step`] reports for one slot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SlotResult {
    /// The placement reward when the seat's episode ends ([`placement_reward`]: 1st = 1,
    /// last = -1), plus [`BatchEnv::illegal_penalty`] when the action was rejected.
    pub reward: f32,
    /// The seat's episode ended in this step.
    pub done: bool,
    /// The final placement (1 = first) when `done`; 0 when a simulator guard stopped the
    /// game before it ended.
    pub placement: u8,
    /// The slot was ready and its action was illegal or out of range: it was ignored.
    pub rejected: bool,
    /// The turn the game began on when it began in the middle ([`Practice`]), else 0.
    pub practice: u32,
}

/// Many games stepped together; see the module documentation.
pub struct BatchEnv {
    cfg: RulesConfig,
    seed: u64,
    controlled: Vec<PlayerId>,
    /// Per controlled seat: a game goes on until these have finished.
    learners: Vec<bool>,
    recordings: Vec<Recording>,
    mix: RecordedMix,
    practice: Practice,
    episodes: Vec<Episode>,
    threads: usize,
    /// Reward for a rejected action (the action is ignored).
    pub illegal_penalty: f32,
}

/// One slot's observation outputs: features, card indices, legal mask, ready flag.
type ObsRow<'a> = (&'a mut [f32], &'a mut [i32], &'a mut [u8], &'a mut u8);

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn over(g: &Game) -> bool {
    g.is_over() || g.stopped_reason.is_some()
}

/// Let the bot and recorded seats act until a controlled seat must act, or the game is over. A
/// controlled seat that plays a recording counts as recorded.
pub(crate) fn advance(
    g: &mut Game,
    controlled: &[PlayerId],
    recorded: &[Option<usize>],
    recordings: &[Recording],
) {
    let plays =
        |p: PlayerId| controlled.contains(&p) && recorded.get(p).is_none_or(|r| r.is_none());
    let waits = |g: &Game| (0..g.players.len()).any(|p| plays(p) && g.needs_action(p));
    for _ in 0..10_000 {
        if over(g) {
            return;
        }
        // Bots act whenever they need to, so that their turns end before combat.
        let mut progressed = false;
        for p in 0..g.players.len() {
            if !plays(p) && g.needs_action(p) {
                let rec = recorded.get(p).copied().flatten();
                progressed |= match rec.and_then(|i| recordings.get(i)) {
                    Some(r) => recorded::play_turn(g, p, r),
                    None => bot::play_turn(g, p),
                };
            }
        }
        if waits(g) {
            return;
        }
        if !progressed {
            if !over(g) {
                g.stopped_reason = Some(StoppedReason::NoProgress);
            }
            return;
        }
    }
    if !over(g) && !waits(g) {
        g.stopped_reason = Some(StoppedReason::DriverGuard);
    }
}

/// Run `f` on consecutive chunks of `items` (and the matching chunks of `outs`, `per`
/// entries per item) on up to `threads` worker threads.
pub(crate) fn par_chunks<T: Send, O: Send>(
    threads: usize,
    items: &mut [T],
    outs: &mut [O],
    per: usize,
    f: impl Fn(usize, &mut [T], &mut [O]) + Sync,
) {
    let n = items.len();
    if n == 0 {
        return;
    }
    let chunk = n.div_ceil(threads.clamp(1, n));
    if chunk >= n {
        f(0, items, outs);
        return;
    }
    std::thread::scope(|s| {
        let jobs: Vec<_> = items
            .chunks_mut(chunk)
            .zip(outs.chunks_mut(chunk * per))
            .enumerate()
            .map(|(i, (it, out))| {
                let f = &f;
                crate::workers::spawn(s, move || f(i * chunk, it, out))
            })
            .collect();
        for j in jobs {
            j.join().expect("game worker panicked");
        }
    });
}

impl BatchEnv {
    /// `n_games` games of `cfg`, the seats in `controlled` played by the caller.
    pub fn new(
        n_games: usize,
        seed: u64,
        cfg: RulesConfig,
        controlled: Vec<PlayerId>,
        threads: usize,
    ) -> Result<BatchEnv, String> {
        cfg.validate()?;
        if n_games == 0 {
            return Err("n_games must be at least 1".into());
        }
        if controlled.is_empty() {
            return Err("at least one seat must be controlled".into());
        }
        let mut seen = vec![false; cfg.num_players];
        for &p in &controlled {
            if p >= cfg.num_players {
                return Err(format!("seat {p} out of range (0..{})", cfg.num_players));
            }
            if std::mem::replace(&mut seen[p], true) {
                return Err(format!("seat {p} is listed twice"));
            }
        }
        let mut env = BatchEnv {
            cfg,
            seed,
            learners: vec![true; controlled.len()],
            controlled,
            recordings: Vec::new(),
            mix: RecordedMix::default(),
            practice: Practice::default(),
            episodes: Vec::new(),
            threads: threads.max(1),
            illegal_penalty: -0.01,
        };
        env.episodes = (0..n_games).map(|i| env.fresh(i, 0)).collect();
        Ok(env)
    }

    fn game_seed(&self, game: usize, index: u64) -> u64 {
        splitmix64(splitmix64(self.seed ^ splitmix64(game as u64)) ^ index)
    }

    /// A new game; one whose first turns run away (`guard`) is passed over for the next.
    fn fresh(&self, game: usize, index: u64) -> Episode {
        (index..index + 8)
            .find_map(|i| guard::catch(|| self.start(game, i)))
            .expect("8 new games in a row ran away")
    }

    fn start(&self, game: usize, index: u64) -> Episode {
        let seed = self.game_seed(game, index);
        if let Some(e) = self.fresh_practice(seed, index) {
            return e;
        }
        let mut g = Game::new(seed, self.cfg.clone());
        let recorded = self.draw_recordings(seed);
        advance(&mut g, &self.controlled, &recorded, &self.recordings);
        Episode {
            game: g,
            index,
            finished: vec![false; self.controlled.len()],
            recorded,
            practice: 0,
        }
    }

    /// A game from the middle, when this one is to be one: the turn is drawn first, then one of
    /// the recordings that have a start on it.
    fn fresh_practice(&self, seed: u64, index: u64) -> Option<Episode> {
        let Practice { share, from, to } = self.practice;
        let mut rng = Rng::new(splitmix64(seed ^ 0x9_2AC7_1CE5));
        if rng.below(1 << 20) as f64 >= share * (1 << 20) as f64 {
            return None;
        }
        let at = |t: u32| -> Vec<(usize, usize)> {
            let starts = |r: &Recording| r.starts.iter().position(|s| s.turn == t);
            let recs = self.recordings.iter().enumerate();
            recs.filter_map(|(i, r)| Some((i, starts(r)?))).collect()
        };
        let turns: Vec<Vec<_>> = (from..=to).map(at).filter(|v| !v.is_empty()).collect();
        let of_turn = turns.get(rng.below(turns.len().max(1)))?;
        let (i, start) = of_turn[rng.below(of_turn.len())];
        let turn = self.recordings[i].starts[start].turn;
        // The opponents: games that lasted at least as long, no two the same while there are
        // enough.
        let lasted = |j: &usize| self.recordings[*j].last_turn() >= turn && *j != i;
        let all: Vec<usize> = (0..self.recordings.len()).filter(lasted).collect();
        let mut left = Vec::new();
        let mut recorded = vec![None; self.cfg.num_players];
        for slot in recorded.iter_mut().skip(1) {
            if left.is_empty() {
                left = if all.is_empty() { vec![i] } else { all.clone() };
            }
            *slot = Some(left.swap_remove(rng.below(left.len())));
        }
        let others: Vec<_> = recorded
            .iter()
            .map(|r| r.map(|j: usize| &self.recordings[j]))
            .collect();
        let rec = &self.recordings[i];
        let game = recorded::practice_game(seed, &self.cfg, rec, start, &others).ok()?;
        Some(Episode {
            game,
            index,
            finished: self.controlled.iter().map(|&p| p != 0).collect(),
            recorded,
            practice: turn,
        })
    }

    /// Which of the games that start from now on begin in the middle. The learner must be seat
    /// 0 alone; the other controlled seats sit those games out.
    pub fn set_practice(&mut self, practice: Practice) -> Result<(), String> {
        let Practice { share, from, to } = practice;
        if !(0.0..=1.0).contains(&share) || from > to {
            return Err(format!(
                "{practice:?}: expected 0 <= share <= 1, from <= to"
            ));
        }
        if share > 0.0 {
            let seats = self.controlled.iter().zip(&self.learners);
            if seats.filter(|(_, l)| **l).any(|(p, _)| *p != 0) {
                return Err("only seat 0 can learn from the middle of a game".into());
            }
            let has = |s: &Snapshot| (from..=to).contains(&s.turn);
            if !self.recordings.iter().any(|r| r.starts.iter().any(has)) {
                return Err(format!("no recording has a start on turns {from} to {to}"));
            }
        }
        self.practice = practice;
        Ok(())
    }

    /// The recording of each seat of a new game; no two seats share one while there are enough.
    fn draw_recordings(&self, seed: u64) -> Vec<Option<usize>> {
        let mut out = vec![None; self.cfg.num_players];
        let n = self.recordings.len();
        if n == 0 || self.mix.share <= 0.0 {
            return out;
        }
        let lo = ((self.mix.from * n as f64) as usize).min(n - 1);
        let hi = ((self.mix.to * n as f64).ceil() as usize).clamp(lo + 1, n);
        // Its own stream: the game itself is the one the seed gives without recordings.
        let mut rng = Rng::new(splitmix64(seed ^ 0x5EC0_4DED));
        let mut left: Vec<usize> = Vec::new();
        for (p, slot) in out.iter_mut().enumerate() {
            if self.controlled.contains(&p)
                || rng.below(1 << 20) as f64 >= self.mix.share * (1 << 20) as f64
            {
                continue;
            }
            if left.is_empty() {
                left = (lo..hi).collect();
            }
            *slot = Some(left.swap_remove(rng.below(left.len())));
        }
        out
    }

    /// The recordings that opponents can play, in the order [`RecordedMix`] draws from
    /// (weakest first, by convention). Games under way are started again.
    pub fn set_recordings(&mut self, recordings: Vec<Recording>) -> Result<(), String> {
        self.recordings = recordings
            .into_iter()
            .map(Recording::prepare)
            .collect::<Result<_, _>>()?;
        self.restart();
        Ok(())
    }

    /// Who the opponents of the games that start from now on are.
    pub fn set_recorded_mix(&mut self, mix: RecordedMix) -> Result<(), String> {
        let ok = |x: f64| (0.0..=1.0).contains(&x);
        if !ok(mix.share) || !ok(mix.from) || !ok(mix.to) || mix.from >= mix.to {
            return Err(format!(
                "{mix:?}: expected 0 <= share <= 1, 0 <= from < to <= 1"
            ));
        }
        if mix.share > 0.0 && self.recordings.is_empty() {
            return Err("no recordings to draw from (set_recordings)".into());
        }
        self.mix = mix;
        Ok(())
    }

    /// The controlled seats a game goes on for. The others (e.g. played by a frozen model) end
    /// with it: a game starts again when every learner has finished.
    pub fn set_learners(&mut self, seats: &[PlayerId]) -> Result<(), String> {
        if seats.is_empty() || seats.iter().any(|p| !self.controlled.contains(p)) {
            return Err("learners must be some of the controlled seats".into());
        }
        self.learners = self.controlled.iter().map(|p| seats.contains(p)).collect();
        Ok(())
    }

    /// Start every game again from its first episode.
    pub fn restart(&mut self) {
        self.episodes = (0..self.episodes.len()).map(|i| self.fresh(i, 0)).collect();
    }

    pub fn n_games(&self) -> usize {
        self.episodes.len()
    }

    /// The number of slots: games x controlled seats.
    pub fn n_slots(&self) -> usize {
        self.episodes.len() * self.controlled.len()
    }

    pub fn controlled(&self) -> &[PlayerId] {
        &self.controlled
    }

    pub fn config(&self) -> &RulesConfig {
        &self.cfg
    }

    /// Game `i` (for inspection: its state, `debug::view`, ...).
    pub fn game(&self, i: usize) -> &Game {
        &self.episodes[i].game
    }

    /// Episode `i`: the game and where its controlled seats stand.
    pub fn episode(&self, i: usize) -> &Episode {
        &self.episodes[i]
    }

    /// Write every slot's observation features (`n_slots x OBS_FLOATS`), card indices
    /// (`n_slots x OBS_CARDS`), legal mask (`n_slots x N_ACTIONS`, 1 = legal) and whether
    /// it must act now (`n_slots`, 1 = ready). A slot that is not ready has an all-zero
    /// mask; its observation is still that of its seat.
    pub fn observe(
        &self,
        floats: &mut [f32],
        cards: &mut [i32],
        masks: &mut [u8],
        ready: &mut [u8],
    ) -> Result<(), String> {
        let n = self.n_slots();
        for (name, len, want) in [
            ("floats", floats.len(), n * OBS_FLOATS),
            ("cards", cards.len(), n * OBS_CARDS),
            ("masks", masks.len(), n * N_ACTIONS),
            ("ready", ready.len(), n),
        ] {
            if len != want {
                return Err(format!("{name}: {len} entries, expected {want}"));
            }
        }
        let k = self.controlled.len();
        let controlled = &self.controlled;
        // One output row per slot, packed for the chunked workers.
        let mut rows: Vec<ObsRow> = floats
            .chunks_mut(OBS_FLOATS)
            .zip(cards.chunks_mut(OBS_CARDS))
            .zip(masks.chunks_mut(N_ACTIONS))
            .zip(ready.iter_mut())
            .map(|(((f, c), m), r)| (f, c, m, r))
            .collect();
        let mut eps: Vec<&Episode> = self.episodes.iter().collect();
        par_chunks(self.threads, &mut eps, &mut rows, k, |_, eps, rows| {
            for (e, rows) in eps.iter().zip(rows.chunks_mut(k)) {
                for (j, (f, c, m, r)) in rows.iter_mut().enumerate() {
                    let p = controlled[j];
                    let o = observe(&e.game, p);
                    f.copy_from_slice(&o.floats);
                    c.copy_from_slice(&o.cards);
                    let act = !e.finished[j] && !over(&e.game) && e.game.needs_action(p);
                    **r = act as u8;
                    if act {
                        for (dst, legal) in m.iter_mut().zip(e.game.legal_mask(p)) {
                            *dst = legal as u8;
                        }
                    } else {
                        m.fill(0);
                    }
                }
            }
        });
        Ok(())
    }

    /// The scripted bot's choice ([`bot::choose_action`]) for every slot that must act now,
    /// -1 for the others. The games' random streams are not moved, so asking changes
    /// nothing (teacher actions for imitation learning, or a baseline policy).
    pub fn bot_actions(&mut self, out: &mut [i64]) -> Result<(), String> {
        let n = self.n_slots();
        if out.len() != n {
            return Err(format!("{} entries, expected {n}", out.len()));
        }
        let k = self.controlled.len();
        let controlled = &self.controlled;
        par_chunks(self.threads, &mut self.episodes, out, k, |_, eps, out| {
            for (e, out) in eps.iter_mut().zip(out.chunks_mut(k)) {
                for (j, a) in out.iter_mut().enumerate() {
                    let p = controlled[j];
                    *a = -1;
                    if !e.finished[j] && !over(&e.game) && e.game.needs_action(p) {
                        let rng = e.game.rng.clone();
                        *a = bot::choose_action(&mut e.game, p).encode() as i64;
                        e.game.rng = rng;
                    }
                }
            }
        });
        Ok(())
    }

    /// Apply one action per slot (see the module documentation); `out` gets one result per
    /// slot.
    pub fn step(&mut self, actions: &[i64], out: &mut [SlotResult]) -> Result<(), String> {
        let n = self.n_slots();
        if actions.len() != n || out.len() != n {
            return Err(format!(
                "{} actions and {} results for {n} slots",
                actions.len(),
                out.len()
            ));
        }
        let k = self.controlled.len();
        let mut work: Vec<(&i64, &mut SlotResult)> = actions.iter().zip(out.iter_mut()).collect();
        let mut eps = std::mem::take(&mut self.episodes);
        {
            let this = &*self;
            par_chunks(self.threads, &mut eps, &mut work, k, |first, eps, work| {
                for (gi, (e, slots)) in eps.iter_mut().zip(work.chunks_mut(k)).enumerate() {
                    this.step_game(first + gi, e, slots);
                }
            });
        }
        self.episodes = eps;
        Ok(())
    }

    fn step_game(&self, gi: usize, e: &mut Episode, slots: &mut [(&i64, &mut SlotResult)]) {
        let n = e.game.players.len();
        // The seats that must act now, as the caller observed them. A seat that comes to
        // need an action while the others' actions are applied (a new turn's offer after
        // the last seat ended its turn) waits for the next `observe`.
        let ready: Vec<bool> = (0..self.controlled.len())
            .map(|j| !e.finished[j] && !over(&e.game) && e.game.needs_action(self.controlled[j]))
            .collect();
        for (_, r) in slots.iter_mut() {
            **r = SlotResult {
                practice: e.practice,
                ..SlotResult::default()
            };
        }
        // An effect that runs away costs this game alone.
        if guard::catch(|| self.play(e, &ready, slots)).is_none() {
            e.game.stopped_reason = Some(StoppedReason::Runaway);
        }
        for (j, (_, r)) in slots.iter_mut().enumerate() {
            let p = self.controlled[j];
            if !e.finished[j] && (over(&e.game) || !e.game.players[p].alive) {
                e.finished[j] = true;
                r.done = true;
                // A stopped game has no placements, also for a seat that died in this very step.
                if e.game.stopped_reason != Some(StoppedReason::Runaway) {
                    r.placement = e.game.players[p].placement;
                }
                r.reward += placement_reward(r.placement, n);
            }
        }
        if e.finished.iter().zip(&self.learners).all(|(f, l)| *f || !l) {
            *e = self.fresh(gi, e.index + 1);
        }
    }

    /// Apply the slots' actions and let the others act.
    fn play(&self, e: &mut Episode, ready: &[bool], slots: &mut [(&i64, &mut SlotResult)]) {
        for (j, (a, r)) in slots.iter_mut().enumerate() {
            let p = self.controlled[j];
            if !ready[j] || over(&e.game) || !e.game.needs_action(p) {
                continue;
            }
            let legal = e.game.legal_mask(p);
            let ok = usize::try_from(**a)
                .ok()
                .filter(|&a| a < legal.len() && legal[a]);
            match ok.map(|a| e.game.apply_index(p, a)) {
                Some(Ok(())) => {}
                _ => {
                    r.rejected = true;
                    r.reward += self.illegal_penalty;
                }
            }
        }
        advance(&mut e.game, &self.controlled, &e.recorded, &self.recordings);
    }

    /// Game `i` and its episode state as JSON.
    pub fn save(&self, i: usize) -> Result<String, String> {
        let e = self
            .episodes
            .get(i)
            .ok_or_else(|| format!("game {i} out of range"))?;
        serde_json::to_string(e).map_err(|e| e.to_string())
    }

    /// Replace game `i` by a saved one (`save`). The saved game must have this build's card
    /// table and as many controlled seats as this environment.
    pub fn load(&mut self, i: usize, json: &str) -> Result<(), String> {
        if i >= self.episodes.len() {
            return Err(format!("game {i} out of range"));
        }
        // As `Game::from_json`: a save in the old CardId layout has its ids moved.
        #[derive(Deserialize)]
        struct Head {
            game: GameHead,
        }
        #[derive(Deserialize)]
        struct GameHead {
            #[serde(default)]
            card_table: u64,
        }
        let head: Head = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let legacy = crate::cards::db().is_legacy_table(head.game.card_table);
        let mut e: Episode = crate::cards::with_legacy_ids(legacy, || serde_json::from_str(json))
            .map_err(|e| e.to_string())?;
        if legacy && head.game.card_table != 0 {
            e.game.card_table = crate::cards::db().fingerprint;
        }
        e.game.check_loaded()?;
        if e.finished.len() != self.controlled.len() {
            return Err(format!(
                "saved with {} controlled seats, this environment has {}",
                e.finished.len(),
                self.controlled.len()
            ));
        }
        if let Some(r) = e.recorded.iter().flatten().max()
            && *r >= self.recordings.len()
        {
            return Err(format!("saved with recording {r}, which is not loaded"));
        }
        self.episodes[i] = e;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_run(threads: usize, controlled: Vec<PlayerId>, steps: usize) -> Vec<SlotResult> {
        let mut env = BatchEnv::new(3, 11, RulesConfig::default(), controlled, threads).unwrap();
        let n = env.n_slots();
        let (mut f, mut c) = (vec![0.0; n * OBS_FLOATS], vec![0; n * OBS_CARDS]);
        let (mut m, mut r) = (vec![0u8; n * N_ACTIONS], vec![0u8; n]);
        let mut out = vec![SlotResult::default(); n];
        let mut all = vec![];
        let mut rng = crate::rng::Rng::new(5);
        for _ in 0..steps {
            env.observe(&mut f, &mut c, &mut m, &mut r).unwrap();
            let actions: Vec<i64> = (0..n)
                .map(|s| {
                    let legal: Vec<usize> = (0..N_ACTIONS)
                        .filter(|&a| m[s * N_ACTIONS + a] == 1)
                        .collect();
                    // Random legal actions, ending the turn now and then so that games end.
                    if legal.is_empty() {
                        0
                    } else if legal.contains(&crate::actions::A_END) && rng.below(10) < 3 {
                        crate::actions::A_END as i64
                    } else {
                        legal[rng.below(legal.len())] as i64
                    }
                })
                .collect();
            env.step(&actions, &mut out).unwrap();
            all.extend_from_slice(&out);
        }
        all
    }

    #[test]
    fn a_runaway_effect_stops_its_game_alone() {
        // One thread, so the whole batch runs on this one. Its limit is lowered until ordinary
        // late turns count as runaway effects; early ones do not.
        guard::TEST_ENTRIES.with(|t| t.set(250));
        let all = random_run(1, vec![0], 800);
        guard::TEST_ENTRIES.with(|t| t.set(guard::ENTRIES));
        let done: Vec<&SlotResult> = all.iter().filter(|r| r.done).collect();
        let stopped = done.iter().filter(|r| r.placement == 0);
        assert!(stopped.clone().all(|r| r.reward <= 0.0));
        let stopped = stopped.count();
        assert!(
            stopped > 0 && stopped < done.len(),
            "{stopped} of {}",
            done.len()
        );
        let normal = random_run(1, vec![0], 800);
        assert!(normal.iter().all(|r| !r.done || r.placement > 0));
    }

    #[test]
    #[should_panic(expected = "something else")]
    fn other_panics_are_not_swallowed() {
        guard::catch(|| panic!("something else"));
    }

    #[test]
    fn results_do_not_depend_on_the_number_of_threads() {
        assert_eq!(random_run(1, vec![0], 400), random_run(3, vec![0], 400));
    }

    #[test]
    fn episodes_end_with_a_placement_and_a_reward_in_range() {
        let all = random_run(2, vec![0, 3], 3_000);
        let done: Vec<&SlotResult> = all.iter().filter(|r| r.done).collect();
        assert!(!done.is_empty());
        for r in done {
            assert!((1..=8).contains(&r.placement), "{r:?}");
            assert!((-1.01..=1.0).contains(&r.reward), "{r:?}");
        }
        assert!(
            all.iter().all(|r| !r.rejected),
            "legal actions are never rejected"
        );
    }

    #[test]
    fn an_illegal_action_is_rejected_and_ignored() {
        let mut env = BatchEnv::new(1, 3, RulesConfig::default(), vec![0], 1).unwrap();
        let before = env.save(0).unwrap();
        let mut out = vec![SlotResult::default(); 1];
        env.step(&[N_ACTIONS as i64], &mut out).unwrap();
        assert!(out[0].rejected && out[0].reward < 0.0 && !out[0].done);
        assert_eq!(env.save(0).unwrap(), before);
    }

    #[test]
    fn a_saved_game_continues_exactly() {
        let mut a = BatchEnv::new(2, 9, RulesConfig::default(), vec![0], 1).unwrap();
        let mut out = vec![SlotResult::default(); 2];
        for _ in 0..30 {
            a.step(&[0, 0], &mut out).unwrap();
        }
        let mut b = BatchEnv::new(2, 1, RulesConfig::default(), vec![0], 1).unwrap();
        for i in 0..2 {
            b.load(i, &a.save(i).unwrap()).unwrap();
        }
        for _ in 0..50 {
            let mut oa = vec![SlotResult::default(); 2];
            let mut ob = vec![SlotResult::default(); 2];
            a.step(&[0, 0], &mut oa).unwrap();
            b.step(&[0, 0], &mut ob).unwrap();
            assert_eq!(oa, ob);
        }
        assert_eq!(a.save(1).unwrap(), b.save(1).unwrap());
    }

    /// Slot 0 ends its turn at once (after the choices the bot makes for it); the other slots
    /// play like the bot.
    fn passing(env: &mut BatchEnv) -> Vec<i64> {
        let mut a = vec![0; env.n_slots()];
        env.bot_actions(&mut a).unwrap();
        if env.game(0).players[0].pending.is_empty() {
            a[0] = crate::actions::A_END as i64;
        }
        a
    }

    fn recordings() -> Vec<Recording> {
        let id = crate::cards::db()
            .iter()
            .find(|c| {
                c.kind == crate::cards::CardKind::Minion && c.text.is_empty() && !c.is_golden()
            })
            .unwrap()
            .id
            .clone();
        let turns: Vec<_> = [(1, 5), (3, 40)]
            .iter()
            .map(|(t, a)| {
                serde_json::json!({"turn": t, "tier": 2, "health": 30, "gold": 0, "board": [
                    {"id": id, "atk": a, "hp": a, "entity": 9}, {"id": "no such card"}]})
            })
            .collect();
        let r = serde_json::json!({"placement": 1, "turns": turns});
        vec![serde_json::from_value(r).unwrap()]
    }

    #[test]
    fn recorded_seats_field_the_warband_of_the_turn() {
        let mut env = BatchEnv::new(1, 4, RulesConfig::default(), vec![0], 1).unwrap();
        let mix = RecordedMix {
            share: 1.0,
            ..RecordedMix::default()
        };
        assert!(env.set_recorded_mix(mix).is_err(), "no recordings yet");
        env.set_recordings(recordings()).unwrap();
        env.set_recorded_mix(mix).unwrap();
        env.restart();
        assert_eq!(env.episode(0).recorded, {
            let mut v = vec![Some(0); 8];
            v[0] = None;
            v
        });
        let mut out = vec![SlotResult::default(); 1];
        let mut seen = Vec::new();
        for _ in 0..200 {
            let a = passing(&mut env);
            env.step(&a, &mut out).unwrap();
            if out[0].done {
                break;
            }
            let g = env.game(0);
            if g.players[0].pending.is_empty() {
                seen.push((g.turn, g.players[1].last_board.iter().map(|m| m.atk).sum()));
            }
        }
        assert!(out[0].done && out[0].placement >= 7, "{:?}", out[0]);
        assert!(
            seen.contains(&(2, 5)) && seen.contains(&(4, 40)),
            "{seen:?}"
        );
        // The next episode draws again, and a save remembers who plays what.
        let save = env.save(0).unwrap();
        env.load(0, &save).unwrap();
        let mut plain = BatchEnv::new(1, 4, RulesConfig::default(), vec![0], 1).unwrap();
        assert!(plain.load(0, &save).is_err());
    }

    #[test]
    fn recorded_seats_fight_with_their_hand() {
        // Choral Mrrrglr gains the stats of the minions in hand at the start of combat.
        let r = serde_json::json!({"placement": 1, "turns": [
            {"turn": 1, "tier": 6, "health": 30, "gold": 0,
             "board": [{"id": "BG26_354", "atk": 6, "hp": 6}],
             "hand": [{"id": "BG26_137", "atk": 500, "hp": 500}, {"id": "no such card"}]}]});
        let mut env = BatchEnv::new(1, 4, RulesConfig::default(), vec![0], 1).unwrap();
        env.set_recordings(vec![serde_json::from_value(r).unwrap()])
            .unwrap();
        env.set_recorded_mix(RecordedMix {
            share: 1.0,
            ..RecordedMix::default()
        })
        .unwrap();
        env.restart();
        let mut out = vec![SlotResult::default(); 1];
        while env.game(0).turn < 2 {
            let a = passing(&mut env);
            env.step(&a, &mut out).unwrap();
        }
        let hand = &env.game(0).players[1].hand;
        assert_eq!(hand.len(), 1);
        assert_eq!(hand[0].item.as_minion().unwrap().atk, 500);
    }

    /// Three recordings, each with a start on turn 8: seat 0 has 30 Health and two opponents left.
    fn practice_recordings() -> Vec<Recording> {
        let id = crate::cards::db()
            .iter()
            .find(|c| c.kind == crate::cards::CardKind::Minion && c.text.is_empty())
            .unwrap()
            .id
            .clone();
        let card = |a: i32| serde_json::json!({"id": id, "atk": a, "hp": a, "entity": 5});
        let opponents: Vec<_> = (0..7)
            .map(|i| match i {
                0 | 1 => serde_json::json!({"health": 10 + i, "alive": true}),
                _ => serde_json::json!({"health": 0, "alive": false, "placement": i + 2}),
            })
            .collect();
        (0..3)
            .map(|i| {
                let start = serde_json::json!({"turn": 8, "tier": 4, "health": 30, "gold": 9,
                    "board": [card(20)], "hand": [card(3)], "shop": [card(2)],
                    "opponents": opponents});
                let mut unknown = start.clone();
                unknown["turn"] = 7.into();
                unknown["hand"][0]["id"] = "no such card".into();
                let r = serde_json::json!({"placement": 1, "starts": [unknown, start],
                    "lobby_types": ["MURLOC", "BEAST"],
                    "turns": [{"turn": 8, "tier": 4, "health": 30, "gold": 0,
                               "board": [card(50 + i)]}]});
                serde_json::from_value(r).unwrap()
            })
            .collect()
    }

    #[test]
    fn practice_games_begin_where_a_human_was() {
        let mut env = BatchEnv::new(2, 4, RulesConfig::default(), vec![0, 7], 1).unwrap();
        let practice = |share, from, to| Practice { share, from, to };
        assert!(env.set_practice(practice(1.0, 1, 9)).is_err(), "no starts");
        env.set_recordings(practice_recordings()).unwrap();
        assert!(
            env.set_practice(practice(1.0, 1, 9)).is_err(),
            "seat 7 learns"
        );
        env.set_learners(&[0]).unwrap();
        assert!(
            env.set_practice(practice(1.0, 1, 7)).is_err(),
            "unknown card"
        );
        env.set_practice(practice(1.0, 1, 9)).unwrap();
        env.restart();
        let e = env.episode(0);
        let (g, me) = (&e.game, &e.game.players[0]);
        assert_eq!(e.practice, 8);
        assert_eq!((g.turn, me.tier, me.health, me.gold), (8, 4, 30, 9));
        assert_eq!((me.board.len(), me.hand.len(), me.shop.len()), (1, 1, 1));
        assert!(g.lobby_races.intersects(crate::types::Races::MURLOC));
        assert_eq!(g.players.iter().filter(|p| p.alive).count(), 3);
        // The next opponent is a living one or the ghost of the last player out.
        assert!(me.next_opponent.is_none_or(|p| g.players[p].alive));
        assert_eq!(g.eliminated.last(), Some(&3));
        // The opponents field their recordings, seat 7 included.
        assert!(e.recorded[0].is_none() && e.recorded[1..].iter().all(|r| r.is_some()));
        assert!((50..53).contains(&g.players[1].last_board[0].atk));
        assert_eq!(e.finished, [false, true]);

        let mut out = vec![SlotResult::default(); 4];
        for _ in 0..200 {
            let a = passing(&mut env);
            env.step(&a, &mut out).unwrap();
            assert!(!out[1].done, "seat 7 sits the game out");
            assert_eq!(out[0].practice, 8);
            if out[0].done {
                break;
            }
        }
        assert!(
            out[0].done && (1..=3).contains(&out[0].placement),
            "{:?}",
            out[0]
        );
        assert_eq!((env.episode(0).index, env.episode(0).practice), (1, 8));
        let save = env.save(0).unwrap();
        env.load(0, &save).unwrap();
        assert_eq!(env.episode(0).practice, 8);
        env.set_practice(Practice::default()).unwrap();
        env.restart();
        assert_eq!(env.episode(0).practice, 0);
        assert!(env.game(0).turn <= 1, "a whole game");
    }

    #[test]
    fn a_game_starts_again_when_its_learners_have_finished() {
        let mut env = BatchEnv::new(1, 4, RulesConfig::default(), vec![0, 1], 1).unwrap();
        assert!(env.set_learners(&[2]).is_err());
        env.set_learners(&[0]).unwrap();
        let mut out = vec![SlotResult::default(); 2];
        // Seat 0 passes every turn; seat 1 plays like the bot and lasts longer.
        for _ in 0..5_000 {
            let a = passing(&mut env);
            env.step(&a, &mut out).unwrap();
            if out[0].done {
                break;
            }
        }
        assert!(out[0].done && !out[1].done);
        assert_eq!(env.episode(0).index, 1);
    }

    #[test]
    fn bad_arguments_are_errors() {
        let cfg = RulesConfig::default;
        assert!(BatchEnv::new(0, 1, cfg(), vec![0], 1).is_err());
        assert!(BatchEnv::new(1, 1, cfg(), vec![], 1).is_err());
        assert!(BatchEnv::new(1, 1, cfg(), vec![8], 1).is_err());
        assert!(BatchEnv::new(1, 1, cfg(), vec![2, 2], 1).is_err());
        let mut env = BatchEnv::new(1, 1, cfg(), vec![0], 1).unwrap();
        let mut out = vec![SlotResult::default(); 2];
        assert!(env.step(&[0, 0], &mut out).is_err());
        assert!(env.load(0, "{}").is_err());
    }
}
