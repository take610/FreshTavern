//! Opponents that field the warbands of a recorded game (a human replay), turn by turn.
//!
//! A [`Recording`] is one player's game: for every recruit turn, the position they ended the
//! turn in. A seat that plays one ([`play_turn`]) neither buys nor sells: it takes the recorded
//! warband, Tier and "this game" bonuses of the turn and ends it, so end-of-turn effects and
//! combats run as usual and its Health follows from its fights here. After its last recorded turn
//! it keeps the last warband.
//!
//! It does not react to anything. What a replay does not give (see [`crate::replay`]) is missing.

use serde::Deserialize;

use crate::actions::{A_END, Action, N_BOARD};
use crate::bot;
use crate::cards::db;
use crate::engine::Game;
use crate::replay::{Snapshot, apply_bonuses, minion};
use crate::state::Pending;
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
    /// warband and bonuses are used.
    pub turns: Vec<Snapshot>,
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
            for c in &mut t.board {
                c.entity = None;
            }
        }
        Ok(self)
    }

    /// The recorded position for recruit turn `turn`: that turn's, else the last one before it.
    fn at(&self, turn: u32) -> &Snapshot {
        let after = self.turns.partition_point(|t| t.turn <= turn);
        &self.turns[after.saturating_sub(1)]
    }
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
        let snap = rec.at(g.turn);
        // A card that is not a minion any more is left out, like in a scouted warband.
        let board = snap
            .board
            .iter()
            .filter_map(|c| minion(g, c).ok())
            .collect();
        let pl = &mut g.players[p];
        pl.board = board;
        pl.hand.clear();
        pl.tier = snap.tier.clamp(1, 7);
        apply_bonuses(pl, snap);
        // Ending the turn may start the combat and the next turn: that is for the next call.
        return g.apply_index(p, A_END).is_ok() || acted;
    }
    acted
}
