//! Many independent copies of positions, played on in parallel: the rollouts that compare the
//! candidate actions of a decision (`python/taverngym/rl/improve.py`).

use crate::actions::{A_END, N_ACTIONS};
use crate::batch::{advance, par_chunks};
use crate::engine::Game;
use crate::guard;
use crate::obs::{OBS_CARDS, OBS_FLOATS, observe};
use crate::recorded::{self, Recording};
use crate::rng::Rng;
use crate::types::PlayerId;

/// Games seen from one seat; a game that can't be played on is None.
pub struct Pool {
    games: Vec<Option<Game>>,
    seat: PlayerId,
    threads: usize,
}

/// One copy to make: of position `from`, with the random stream `seed`, after `action`
/// ([`N_ACTIONS`]: the position as it is).
#[derive(Clone, Copy, Debug)]
pub struct Fork {
    pub from: usize,
    pub seed: u64,
    pub action: usize,
}

fn apply(g: &mut Option<Game>, seat: PlayerId, action: usize) {
    let ok = g
        .as_mut()
        .is_some_and(|g| guard::catch(|| g.apply_index(seat, action)).is_some_and(|r| r.is_ok()));
    if !ok {
        *g = None;
    }
}

impl Pool {
    /// Copies of `starts`, all seen from `seat` (which must exist in each).
    pub fn new(
        starts: &[&Game],
        forks: &[Fork],
        seat: PlayerId,
        threads: usize,
    ) -> Result<Pool, String> {
        if let Some(f) = forks.iter().find(|f| f.from >= starts.len()) {
            return Err(format!("no position {}", f.from));
        }
        if starts.iter().any(|g| seat >= g.players.len()) {
            return Err(format!("no seat {seat}"));
        }
        let mut games: Vec<Option<Game>> = forks.iter().map(|_| None).collect();
        let mut forks = forks.to_vec();
        par_chunks(threads, &mut forks, &mut games, 1, |_, forks, games| {
            for (f, g) in forks.iter().zip(games) {
                let mut copy = starts[f.from].clone();
                copy.rng = Rng::new(f.seed);
                *g = Some(copy);
                if f.action != N_ACTIONS {
                    apply(g, seat, f.action);
                }
            }
        });
        Ok(Pool {
            games,
            seat,
            threads,
        })
    }

    pub fn len(&self) -> usize {
        self.games.len()
    }

    pub fn is_empty(&self) -> bool {
        self.games.is_empty()
    }

    fn picked(&mut self, idx: &[usize]) -> Result<Vec<&mut Option<Game>>, String> {
        if !idx.is_sorted_by(|a, b| a < b) || idx.last().is_some_and(|i| *i >= self.games.len()) {
            return Err("the games must be given in order, each once".into());
        }
        let mut want = idx.iter().peekable();
        let picked = self.games.iter_mut().enumerate();
        Ok(picked
            .filter_map(|(i, g)| want.next_if(|w| **w == i).map(|_| g))
            .collect())
    }

    /// The observations and legal masks of the games `idx`; no action is legal in one that
    /// can't be played on.
    pub fn observe(
        &mut self,
        idx: &[usize],
        floats: &mut [f32],
        cards: &mut [i32],
        masks: &mut [u8],
    ) -> Result<(), String> {
        let n = idx.len();
        if (floats.len(), cards.len(), masks.len())
            != (n * OBS_FLOATS, n * OBS_CARDS, n * N_ACTIONS)
        {
            return Err("buffer sizes".into());
        }
        let (seat, threads) = (self.seat, self.threads);
        let mut games = self.picked(idx)?;
        let mut rows: Vec<_> = floats
            .chunks_mut(OBS_FLOATS)
            .zip(cards.chunks_mut(OBS_CARDS))
            .zip(masks.chunks_mut(N_ACTIONS))
            .collect();
        par_chunks(threads, &mut games, &mut rows, 1, |_, games, rows| {
            for (g, ((f, c), m)) in games.iter().zip(rows) {
                let Some(g) = g else {
                    f.fill(0.0);
                    c.fill(0);
                    m.fill(0);
                    continue;
                };
                let o = observe(g, seat);
                f.copy_from_slice(&o.floats);
                c.copy_from_slice(&o.cards);
                for (dst, legal) in m.iter_mut().zip(g.legal_mask(seat)) {
                    *dst = legal as u8;
                }
            }
        });
        Ok(())
    }

    /// End the turn of the games `idx` and play on to the seat's next one. From here on the other
    /// seats play the recordings `picks`, one per seat and game (the entry of the seat itself is
    /// not used). Returns, per game, 0 or the seat's final placement if that came first; a game
    /// that can't be played on is last.
    pub fn next_turn(
        &mut self,
        idx: &[usize],
        recs: &[Recording],
        picks: &[usize],
    ) -> Result<Vec<u8>, String> {
        if let Some(r) = picks.iter().find(|r| **r >= recs.len()) {
            return Err(format!("no recording {r}"));
        }
        let (seat, threads) = (self.seat, self.threads);
        let mut games = self.picked(idx)?;
        if games.is_empty() {
            return Ok(vec![]);
        }
        let seats = picks.len() / games.len();
        if seats * games.len() != picks.len()
            || games
                .iter()
                .flat_map(|g| g.iter())
                .any(|g| g.players.len() != seats)
        {
            return Err("one recording per seat of each game".into());
        }
        let mut jobs: Vec<_> = games.iter_mut().zip(picks.chunks(seats)).collect();
        let mut out = vec![0; jobs.len()];
        par_chunks(threads, &mut jobs, &mut out, 1, |_, jobs, out| {
            for ((game, picks), place) in jobs.iter_mut().zip(out) {
                apply(game, seat, A_END);
                // The seat itself is played from outside.
                let foes = picks.iter().enumerate();
                let foes: Vec<_> = foes.map(|(p, r)| (p != seat).then_some(*r)).collect();
                let went_on = game.as_mut().and_then(|g| {
                    guard::catch(|| advance(g, &[seat], &foes, recs))?;
                    Some(g.players[seat].placement)
                });
                *place = went_on.unwrap_or(seats as u8);
                let waits = game.as_ref().is_some_and(|g| g.needs_action(seat));
                if *place == 0 && !waits {
                    *place = seats as u8;
                }
                if *place != 0 {
                    ***game = None;
                }
            }
        });
        Ok(out)
    }

    /// What happens if the games `idx`, each before its End Turn, end the turn and fight the
    /// warbands of the recordings `picks` (`k` per game) on their turn, with the random streams
    /// `seeds`: per fight, 1 for a win, 0 for a tie, -1 for a loss, and the damage dealt (taken:
    /// negative), under the damage cap. A game that can't be played on loses every fight. The
    /// games are left as they are.
    pub fn duels(
        &mut self,
        idx: &[usize],
        recs: &[Recording],
        picks: &[usize],
        seeds: &[u64],
    ) -> Result<Vec<[f32; 2]>, String> {
        if idx.is_empty() {
            return Ok(vec![]);
        }
        if picks.len() != seeds.len() || !picks.len().is_multiple_of(idx.len()) {
            return Err("the same number of picks per game, and a seed for each".into());
        }
        if let Some(r) = picks.iter().find(|r| **r >= recs.len()) {
            return Err(format!("no recording {r}"));
        }
        let k = picks.len() / idx.len();
        let mut out = vec![[-1.0, -30.0]; picks.len()];
        if k == 0 {
            return Ok(out);
        }
        let (seat, threads) = (self.seat, self.threads);
        let games = self.picked(idx)?;
        let mut jobs: Vec<_> = games
            .into_iter()
            .zip(picks.chunks(k).zip(seeds.chunks(k)))
            .collect();
        let mut rows: Vec<_> = out.chunks_mut(k).collect();
        par_chunks(threads, &mut jobs, &mut rows, 1, |_, jobs, rows| {
            for ((g, (picks, seeds)), row) in jobs.iter().zip(rows) {
                let Some(g) = g else { continue };
                let ended = guard::catch(|| {
                    let mut g = g.clone();
                    recorded::end_alone(&mut g, seat).then_some(g)
                });
                let Some(Some(g)) = ended else { continue };
                let cap = g
                    .cfg
                    .damage_cap(g.turn, g.alive_count())
                    .unwrap_or(i32::MAX);
                for ((r, seed), cell) in picks.iter().zip(*seeds).zip(row.iter_mut()) {
                    if let Some(o) = guard::catch(|| recorded::duel(&g, seat, &recs[*r], *seed)) {
                        let sign = [1.0, -1.0, 0.0][o.winner as usize];
                        *cell = [sign, sign * o.damage.min(cap) as f32];
                    }
                }
            }
        });
        Ok(out)
    }

    /// One action for each of the games `idx`. An illegal one, or one whose effect runs away,
    /// ends that game.
    pub fn step(&mut self, idx: &[usize], actions: &[usize]) -> Result<(), String> {
        if idx.len() != actions.len() {
            return Err("one action per game".into());
        }
        let (seat, threads) = (self.seat, self.threads);
        let mut games = self.picked(idx)?;
        let mut actions = actions.to_vec();
        par_chunks(threads, &mut games, &mut actions, 1, |_, games, actions| {
            for (g, a) in games.iter_mut().zip(actions) {
                apply(g, seat, *a);
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::Action;
    use crate::bot;
    use crate::config::RulesConfig;

    #[test]
    fn copies_play_like_the_game_itself_and_leave_it_alone() {
        let mut g = Game::new(5, RulesConfig::default());
        let a = crate::actions::A_REFRESH;
        while g.turn < 4 || !g.legal_mask(0)[a] {
            for p in 0..8 {
                if g.needs_action(p) {
                    bot::play_turn(&mut g, p);
                }
            }
        }
        let before = serde_json::to_string(&g).unwrap();
        let fork = |seed, action| Fork {
            from: 0,
            seed,
            action,
        };
        let forks = [fork(1, a), fork(2, a), fork(1, a), fork(1, N_ACTIONS - 1)];
        let mut pool = Pool::new(&[&g], &forks, 0, 2).unwrap();
        let read = |pool: &mut Pool, idx: &[usize]| {
            let n = idx.len();
            let (mut f, mut c) = (vec![0.0; n * OBS_FLOATS], vec![0; n * OBS_CARDS]);
            let mut m = vec![0; n * N_ACTIONS];
            pool.observe(idx, &mut f, &mut c, &mut m).unwrap();
            (f, c, m)
        };
        let (_, c, m) = read(&mut pool, &[0, 1, 2, 3]);
        let row = |i: usize| &c[i * OBS_CARDS..(i + 1) * OBS_CARDS];
        assert_eq!(row(0), row(2), "the same seed draws the same Tavern");
        assert_ne!(row(0), row(1));
        assert!(m[3 * N_ACTIONS..].iter().all(|x| *x == 0), "illegal: ended");
        let mut one = g.clone();
        one.rng = Rng::new(1);
        one.apply(0, Action::decode(a).unwrap()).unwrap();
        assert_eq!(row(0), observe(&one, 0).cards);
        assert_eq!(serde_json::to_string(&g).unwrap(), before);
        assert!(pool.step(&[1, 0], &[0, 0]).is_err());
        assert!(Pool::new(&[&g], &[], 9, 1).is_err());
    }
    #[test]
    fn duels_favour_the_stronger_warband_and_leave_the_games_alone() {
        let mut g = Game::new(5, RulesConfig::default());
        while g.turn < 5 {
            for p in 0..8 {
                if g.needs_action(p) {
                    bot::play_turn(&mut g, p);
                }
            }
        }
        while !g.players[0].pending.is_empty() {
            g.apply(0, Action::Choose(0)).unwrap();
        }
        let rec = |atk: i32, hp: i32| {
            let r = serde_json::json!({"placement": 1, "turns": [{"turn": 1, "tier": 1,
                "health": 30, "gold": 0, "board": [{"id": "BG36_098", "atk": atk, "hp": hp}]}]});
            serde_json::from_value::<Recording>(r)
                .unwrap()
                .prepare()
                .unwrap()
        };
        let recs = [rec(1, 1), rec(500, 9000)];
        let as_is = Fork {
            from: 0,
            seed: 1,
            action: N_ACTIONS,
        };
        let mut pool = Pool::new(&[&g], &[as_is, as_is], 0, 2).unwrap();
        let before = serde_json::to_string(&pool.games[1]).unwrap();
        let out = pool
            .duels(&[0, 1], &recs, &[0, 1, 1, 0], &[3, 4, 4, 3])
            .unwrap();
        assert_eq!((out[0][0], out[1][0]), (1.0, -1.0));
        assert!(out[0][1] > 0.0 && out[1][1] < 0.0);
        assert_eq!((out[0], out[1]), (out[3], out[2]), "same seed, same fight");
        assert_eq!(serde_json::to_string(&pool.games[1]).unwrap(), before);
        assert!(pool.duels(&[0], &recs, &[2], &[1]).is_err());
        assert!(pool.duels(&[0, 1], &recs, &[0], &[1]).is_err());
    }
    #[test]
    fn next_turn_plays_on_against_the_recordings() {
        let mut g = Game::new(5, RulesConfig::default());
        while !g.legal_mask(0)[A_END] {
            for p in 1..8 {
                if g.needs_action(p) {
                    bot::play_turn(&mut g, p);
                }
            }
            if !g.players[0].pending.is_empty() {
                g.apply(0, Action::Choose(0)).unwrap();
            }
        }
        let rec = |n: i32| {
            let board = vec![serde_json::json!({"id": "BG36_098", "atk": n, "hp": n}); 7];
            let turn = serde_json::json!({"turn": 1, "tier": 6, "health": 30, "gold": 0,
                "board": board});
            let r = serde_json::json!({"placement": 1, "turns": [turn]});
            serde_json::from_value::<Recording>(r)
                .unwrap()
                .prepare()
                .unwrap()
        };
        let recs = [rec(1), rec(900)];
        let as_is = Fork {
            from: 0,
            seed: 1,
            action: N_ACTIONS,
        };
        let mut pool = Pool::new(&[&g], &[as_is, as_is], 0, 2).unwrap();
        assert!(pool.next_turn(&[0, 1], &recs, &[1; 15]).is_err());
        assert_eq!(pool.next_turn(&[0, 1], &recs, &[1; 16]).unwrap(), [0, 0]);
        let now = pool.games[0].as_ref().unwrap();
        assert_eq!(now.turn, 2);
        assert!(now.needs_action(0));
        // Without a warband the seat is out before long, and its game is done.
        let mut place = vec![0];
        for _ in 0..40 {
            if place[0] != 0 {
                break;
            }
            let g = pool.games[1].as_mut().unwrap();
            while !g.players[0].pending.is_empty() {
                g.apply(0, Action::Choose(0)).unwrap();
            }
            place = pool.next_turn(&[1], &recs, &[1; 8]).unwrap();
        }
        assert!(place[0] > 1);
        assert!(pool.games[1].is_none());
    }
}
