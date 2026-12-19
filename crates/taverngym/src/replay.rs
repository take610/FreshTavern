//! Positions rebuilt from real game logs, for imitation learning on human replays.
//!
//! A replay (an HSReplay XML file) shows what the player saw at each decision: hero, Health,
//! Tavern Tier, Gold, warband, hand and Tavern. [`Snapshot`] holds that, with cards named by
//! their string id, and [`game_from_snapshot`] builds a [`Game`] in the recruit phase whose
//! seat 0 has exactly those: the observation ([`crate::obs::observe`]) and legal mask of seat 0
//! then follow the engine's own encoding, so a model trained on them plays the simulator.
//!
//! What a replay does not show comes from a template game (seeded bots played up to the first
//! recruit turn): the other lobbies' warbands, the pool, "this game" effects. The rebuilt game
//! is for observing, not for playing on: its pool is not conserved.

use serde::Deserialize;

use crate::bot;
use crate::cards::{CardId, CardKind, db};
use crate::config::RulesConfig;
use crate::engine::{Game, Phase};
use crate::state::{HandCard, Item, Minion, Pending, ShopSlot};
use crate::types::Kw;

/// One card of a snapshot. Stats and keywords default to the card's printed ones.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct SnapCard {
    pub id: String,
    #[serde(default)]
    pub atk: Option<i32>,
    #[serde(default)]
    pub hp: Option<i32>,
    #[serde(default)]
    pub golden: bool,
    /// Keyword names (`Kw::NAMES`); when given, they replace the printed keywords.
    #[serde(default)]
    pub keywords: Option<Vec<String>>,
}

/// What an opponent's portrait shows.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct SnapOpponent {
    #[serde(default)]
    pub hero: Option<String>,
    pub health: i32,
    #[serde(default)]
    pub armor: i32,
    #[serde(default)]
    pub tier: Option<u8>,
    #[serde(default = "yes")]
    pub alive: bool,
}

fn yes() -> bool {
    true
}

/// The player's position at one decision.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Snapshot {
    pub turn: u32,
    #[serde(default)]
    pub hero: Option<String>,
    pub health: i32,
    #[serde(default)]
    pub armor: i32,
    pub tier: u8,
    pub gold: i32,
    #[serde(default)]
    pub upgrade_cost: Option<i32>,
    /// The Tavern is frozen.
    #[serde(default)]
    pub frozen: bool,
    /// Warband, left to right.
    #[serde(default)]
    pub board: Vec<SnapCard>,
    /// Hand, left to right.
    #[serde(default)]
    pub hand: Vec<SnapCard>,
    /// Tavern offers: minions left to right, then spells.
    #[serde(default)]
    pub shop: Vec<SnapCard>,
    /// Up to seven opponents, in any fixed order.
    #[serde(default)]
    pub opponents: Vec<SnapOpponent>,
}

fn card(id: &str) -> Result<CardId, String> {
    db().find(id).ok_or_else(|| format!("unknown card {id}"))
}

/// The card of `c`: its golden version when it is golden and the table has one.
fn card_of(c: &SnapCard) -> Result<CardId, String> {
    let id = card(&c.id)?;
    if c.golden && !db().get(id).is_golden() {
        let g = db().get(id).golden;
        if let Some(g) = g {
            return Ok(g);
        }
    }
    Ok(id)
}

fn minion(g: &mut Game, c: &SnapCard) -> Result<Minion, String> {
    let id = card_of(c)?;
    if db().get(id).kind != CardKind::Minion {
        return Err(format!("{} is not a minion", c.id));
    }
    let mut m = Minion::new(g.alloc_eid(), id);
    if let Some(a) = c.atk {
        m.atk = a;
    }
    if let Some(h) = c.hp {
        m.hp = h;
        m.max_hp = m.max_hp.max(h);
    }
    m.golden |= c.golden;
    if let Some(kws) = &c.keywords {
        let mut kw = Kw::NONE;
        for k in kws {
            kw = kw.union(Kw::from_name(k));
        }
        m.kw = kw;
        m.shield_hits = u8::from(kw.has(Kw::DIVINE_SHIELD));
    }
    Ok(m)
}

fn item(g: &mut Game, c: &SnapCard) -> Result<Item, String> {
    let id = card_of(c)?;
    Ok(match db().get(id).kind {
        CardKind::Minion => Item::Minion(minion(g, c)?),
        _ => Item::spell(id),
    })
}

/// A game in the recruit phase whose seat 0 is in the position of `snap`; see the module
/// documentation. Errors name a card the table does not have.
pub fn game_from_snapshot(seed: u64, cfg: RulesConfig, snap: &Snapshot) -> Result<Game, String> {
    let hero = snap.hero.as_deref().map(card).transpose()?;
    let mut g = Game::new(seed, cfg);
    // Play the template up to seat 0's first free recruit decision, giving seat 0 the
    // snapshot's hero at the hero choice.
    for _ in 0..1000 {
        if g.phase == Phase::Recruit && g.needs_action(0) && g.players[0].pending.is_empty() {
            break;
        }
        if let (Some(h), Some(Pending::HeroSelect { options })) =
            (hero, g.players[0].pending.last_mut())
        {
            options[0] = h;
            g.apply_index(0, crate::actions::A_CHOOSE)
                .map_err(|e| e.to_string())?;
            continue;
        }
        let mut progressed = false;
        for p in 0..g.players.len() {
            if g.needs_action(p) {
                let a = bot::choose_action(&mut g, p).encode();
                progressed |= g.apply_index(p, a).is_ok();
            }
        }
        if !progressed {
            return Err("template game did not reach a recruit turn".into());
        }
    }
    let board = snap
        .board
        .iter()
        .map(|c| minion(&mut g, c))
        .collect::<Result<Vec<_>, _>>()?;
    let hand = snap
        .hand
        .iter()
        .map(|c| item(&mut g, c))
        .collect::<Result<Vec<_>, _>>()?;
    let shop = snap
        .shop
        .iter()
        .map(|c| item(&mut g, c))
        .collect::<Result<Vec<_>, _>>()?;
    let mut hands = Vec::with_capacity(hand.len());
    for it in hand {
        hands.push(HandCard {
            hid: g.alloc_eid(),
            item: it,
            locked: 0,
            link: 0,
            group: 0,
            group_left: 0,
            temporary: false,
            src: 0,
            combined: false,
            held: false,
            held_gold: 0,
        });
    }
    let mut slots = Vec::with_capacity(shop.len());
    for it in shop {
        let mut s = ShopSlot::new(g.alloc_eid(), it);
        s.frozen = snap.frozen;
        slots.push(s);
    }
    g.turn = snap.turn.max(1);
    let pl = &mut g.players[0];
    pl.health = snap.health;
    pl.armor = snap.armor;
    pl.tier = snap.tier.clamp(1, 7);
    pl.gold = snap.gold;
    if let Some(c) = snap.upgrade_cost {
        pl.upgrade_cost = c;
    }
    pl.board = board;
    pl.hand = hands;
    pl.shop = slots;
    for (i, o) in snap.opponents.iter().enumerate().take(g.players.len() - 1) {
        let op = &mut g.players[i + 1];
        op.health = o.health;
        op.armor = o.armor;
        if let Some(t) = o.tier {
            op.tier = t.clamp(1, 7);
        }
        if let Some(h) = o.hero.as_deref().and_then(|h| db().find(h)) {
            op.hero = Some(h);
        }
        op.alive = o.alive;
    }
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some_minion() -> &'static str {
        let c = db()
            .iter()
            .find(|c| c.kind == CardKind::Minion && c.tier == 1 && !c.is_golden())
            .unwrap();
        &c.id
    }

    #[test]
    fn snapshot_sets_seat_zero_and_is_observable() {
        let id = some_minion().to_string();
        let snap = Snapshot {
            turn: 3,
            health: 25,
            armor: 2,
            tier: 2,
            gold: 4,
            board: vec![SnapCard {
                id: id.clone(),
                atk: Some(7),
                hp: Some(9),
                keywords: Some(vec!["TAUNT".into()]),
                ..Default::default()
            }],
            hand: vec![SnapCard {
                id: id.clone(),
                ..Default::default()
            }],
            shop: vec![
                SnapCard {
                    id: id.clone(),
                    ..Default::default()
                };
                3
            ],
            ..Default::default()
        };
        let g = game_from_snapshot(1, RulesConfig::default(), &snap).unwrap();
        let pl = &g.players[0];
        assert_eq!((pl.health, pl.armor, pl.tier, pl.gold), (25, 2, 2, 4));
        assert_eq!((pl.board[0].atk, pl.board[0].hp), (7, 9));
        assert!(pl.board[0].kw.has(Kw::TAUNT));
        assert_eq!((pl.hand.len(), pl.shop.len()), (1, 3));
        let mask = g.legal_mask(0);
        assert!(mask[crate::actions::A_END]);
        assert!(mask[crate::actions::A_SELL]);
        assert!(!mask[crate::actions::A_SELL + 1]);
        let o = crate::obs::observe(&g, 0);
        assert_eq!(o.floats.len(), crate::obs::OBS_FLOATS);
    }

    #[test]
    fn unknown_cards_are_an_error() {
        let snap = Snapshot {
            turn: 1,
            health: 30,
            tier: 1,
            gold: 3,
            board: vec![SnapCard {
                id: "NOT_A_CARD".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let e = game_from_snapshot(1, RulesConfig::default(), &snap).unwrap_err();
        assert!(e.contains("NOT_A_CARD"));
    }
}
