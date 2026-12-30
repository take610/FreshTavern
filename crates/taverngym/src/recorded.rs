//! Opponents that field the warbands of a recorded game (a human replay), turn by turn.
//!
//! A [`Recording`] is one player's game: for every recruit turn, the position they ended the
//! turn in. A seat that plays one ([`play_turn`]) neither buys nor sells: it takes the recorded
//! warband, minions in hand, Tier and "this game" bonuses of the turn and ends it, so end-of-turn effects and
//! combats run as usual and its Health follows from its fights here. After its last recorded turn
//! it keeps the last warband.
//!
//! A recording can also hold positions to start from ([`Recording::starts`]): [`practice_game`]
//! begins a game at one of them, with seat 0 where the human was, so that a learner practises
//! turns it would not reach by itself.
//!
//! A seat that plays a recording does not react to anything. What a replay does not give (see [`crate::replay`]) is missing.

use serde::Deserialize;

use crate::actions::{A_END, Action, N_BOARD, N_HAND};
use crate::bot;
use crate::cards::db;
use crate::combat::CombatOutcome;
use crate::config::RulesConfig;
use crate::engine::Game;
use crate::replay::{SnapCard, Snapshot, apply_bonuses, game_from_snapshot, hand_card, minion};
use crate::rng::Rng;
use crate::state::{Item, Pending, Player};
use crate::types::PlayerId;

/// One player's recorded game.
#[derive(Clone, Debug, Deserialize)]
pub struct Recording {
    /// Where it comes from (a replay's name).
    #[serde(default)]
    pub name: String,
    /// The player's final place in the recorded game.
    pub placement: u8,
    #[serde(default)]
    pub hero: Option<String>,
    /// The position at the end of each recruit turn, by rising `turn`. Only the turn, Tier,
    /// warband, minions in hand and bonuses are used.
    pub turns: Vec<Snapshot>,
    /// Positions a game can start from: the player's first free decision of a turn, whole.
    #[serde(default)]
    pub starts: Vec<Snapshot>,
    /// The minion types of the lobby (`RulesConfig::lobby_types`), for games from `starts`.
    #[serde(default)]
    pub lobby_types: Vec<String>,
}

fn known(cards: &[SnapCard]) -> bool {
    cards.iter().all(|c| db().find(&c.id).is_some())
}

impl Recording {
    /// Check the recording and drop what must not reach a game: the replay's entity ids, which
    /// may be the same in two recordings, and the cards the table lacks.
    pub fn prepare(mut self) -> Result<Recording, String> {
        if self.turns.is_empty() {
            return Err(format!("recording {:?} has no turns", self.name));
        }
        if !self.turns.windows(2).all(|w| w[0].turn < w[1].turn) {
            return Err(format!("recording {:?}: turns must rise", self.name));
        }
        for t in &mut self.turns {
            t.board.retain(|c| db().find(&c.id).is_some());
            t.board.truncate(N_BOARD);
            t.hand.retain(|c| db().find(&c.id).is_some());
            t.hand.truncate(N_HAND);
            for c in t.board.iter_mut().chain(&mut t.hand) {
                c.entity = None;
            }
        }
        self.starts
            .retain(|s| s.pending.is_none() && known(&s.board) && known(&s.hand) && known(&s.shop));
        for s in &mut self.starts {
            let own = s.board.iter_mut().chain(&mut s.hand).chain(&mut s.shop);
            let seen = s.opponents.iter_mut().flat_map(|o| &mut o.board);
            own.chain(seen).for_each(|c| c.entity = None);
        }
        Ok(self)
    }

    /// The last turn it holds.
    pub fn last_turn(&self) -> u32 {
        self.turns.last().map_or(0, |t| t.turn)
    }

    /// The recorded position for recruit turn `turn`: that turn's, else the last one before it.
    fn at(&self, turn: u32) -> &Snapshot {
        let after = self.turns.partition_point(|t| t.turn <= turn);
        &self.turns[after.saturating_sub(1)]
    }
}

/// Put the warband, the minions in hand, the Tier and the bonuses `rec` had on turn `turn` on
/// seat `p`.
fn field(g: &mut Game, p: PlayerId, rec: &Recording, turn: u32) {
    let snap = rec.at(turn);
    // A card that is not a minion any more is left out, like in a scouted warband.
    let board = snap
        .board
        .iter()
        .filter_map(|c| minion(g, c).ok())
        .collect();
    // The minions in hand too: some warbands fight with them (Choral Mrrrglr).
    let hand = snap
        .hand
        .iter()
        .filter_map(|c| minion(g, c).ok())
        .map(|m| hand_card(m.eid, Item::Minion(m)))
        .collect();
    let pl = &mut g.players[p];
    pl.board = board;
    pl.hand = hand;
    pl.tier = snap.tier.clamp(1, 7);
    apply_bonuses(pl, snap);
}

/// How the warband of seat `p` would do against the one `rec` had on this turn: a combat on a
/// copy of the game, with the random stream `seed`. Run [`end_alone`] on the game first.
pub fn duel(g: &Game, p: PlayerId, rec: &Recording, seed: u64) -> CombatOutcome {
    let mut g = g.clone();
    g.rng = Rng::new(seed);
    let foe = (p + 1) % g.players.len();
    // A player without a past: the recording says nothing of trinkets or Quests.
    g.players[foe] = Player::new(foe);
    g.players[foe].hero = rec.hero.as_deref().and_then(|h| db().find(h));
    let turn = g.turn;
    field(&mut g, foe, rec, turn);
    g.simulate_combat(p, Some(foe), None)
}

/// Seat `p` ends its turn, with its end-of-turn effects, and nobody fights yet. Returns whether
/// it is still alive.
pub fn end_alone(g: &mut Game, p: PlayerId) -> bool {
    let foe = (p + 1) % g.players.len();
    let other = &mut g.players[foe];
    (other.alive, other.ended_turn) = (true, false);
    other.health = other.health.max(1);
    let turn = g.turn;
    g.end_turn(p).is_ok() && g.turn == turn && g.players[p].alive && g.players[p].health > 0
}

/// The warband `a` had at the end of turn `turn` against the one of `b`.
pub fn versus(a: &Recording, b: &Recording, turn: u32, seed: u64) -> CombatOutcome {
    let mut g = Game::new(seed, RulesConfig::default());
    g.turn = turn;
    g.players[0] = Player::new(0);
    field(&mut g, 0, a, turn);
    duel(&g, 0, b, seed)
}

/// Seat `p` plays its turn as recorded. Returns whether it took any action, like
/// [`bot::play_turn`].
pub fn play_turn(g: &mut Game, p: PlayerId, rec: &Recording) -> bool {
    let mut acted = false;
    for _ in 0..200 {
        if !g.needs_action(p) {
            break;
        }
        if !g.players[p].pending.is_empty() {
            let hero = rec.hero.as_deref().and_then(|h| db().find(h));
            let a = match (g.players[p].pending.last_mut(), hero) {
                (Some(Pending::HeroSelect { options }), Some(h)) => {
                    options[0] = h;
                    Action::Choose(0)
                }
                _ => bot::choose_action(g, p),
            };
            if g.apply(p, a).is_err() && g.apply(p, Action::Choose(0)).is_err() {
                break;
            }
            acted = true;
            continue;
        }
        field(g, p, rec, g.turn);
        // Ending the turn may start the combat and the next turn: that is for the next call.
        return g.apply_index(p, A_END).is_ok() || acted;
    }
    acted
}

/// A game that goes on from position `start` of `rec`, seat 0 in the human's place. The opponents
/// have the Health, Tier and places the replay shows; seat `p` plays `others[p]` (its warband is
/// also what is left of an opponent that is already out), so every living seat but 0 needs one.
///
/// The pool, the opponents' hands and seat 0's counters are not in a replay: they start afresh.
pub fn practice_game(
    seed: u64,
    cfg: &RulesConfig,
    rec: &Recording,
    start: usize,
    others: &[Option<&Recording>],
) -> Result<Game, String> {
    let snap = rec.starts.get(start).ok_or("no such start")?;
    let mut cfg = cfg.clone();
    if !rec.lobby_types.is_empty() {
        cfg.lobby_types = rec.lobby_types.clone();
    }
    cfg.validate()?;
    let mut g = game_from_snapshot(seed, cfg, snap)?;
    for p in 1..g.players.len() {
        if let Some(r) = others.get(p).copied().flatten() {
            let cards = &r.at(snap.turn).board;
            let board: Vec<_> = cards
                .iter()
                .filter_map(|c| minion(&mut g, c).ok())
                .collect();
            let pl = &mut g.players[p];
            pl.last_board = board.clone();
            pl.board = board;
        }
        let pl = &mut g.players[p];
        pl.ended_turn = false;
        if !pl.alive {
            pl.pending.clear();
            pl.hand.clear();
        }
    }
    let mut out: Vec<PlayerId> = (0..g.players.len())
        .filter(|&p| !g.players[p].alive)
        .collect();
    out.sort_by_key(|&p| std::cmp::Reverse(g.players[p].placement));
    g.eliminated = out;
    if g.players.iter().filter(|p| p.alive).count() < 2 {
        return Err("no opponent is left".into());
    }
    g.decide_pairs();
    Ok(g)
}
