//! Positions rebuilt from real game logs, for imitation learning on human replays.
//!
//! A replay (an HSReplay XML file) shows what the player saw at each decision: hero, Health,
//! Tavern Tier, Gold, warband, hand and Tavern. [`Snapshot`] holds that, with cards named by
//! their string id, and [`game_from_snapshot`] builds a [`Game`] in the recruit phase whose
//! seat 0 has exactly those: the observation ([`crate::obs::observe`]) and legal mask of seat 0
//! then follow the engine's own encoding, so a model trained on them plays the simulator.
//!
//! A snapshot can also hold a pending choice (a Discover, a hero, Hero Power or trinket offer),
//! and its cards can carry their replay entity ids: a card with `entity: e` gets the engine id
//! [`ENTITY_OFFSET`]` + e` (as minion, hand or Tavern id), so the targets a later pending
//! target choice offers can be matched with the replay's target.
//!
//! What a replay does not show comes from a template game (seeded bots played up to the first
//! recruit turn): the pool, other "this game" effects, and the opponents when the snapshot has none. The rebuilt game
//! is for observing, not for playing on: its pool is not conserved.

use std::sync::Arc;

use serde::Deserialize;

use crate::bot;
use crate::cards::{CardId, CardKind, cid, db};
use crate::config::RulesConfig;
use crate::content::new372_a::{GROWING_OOZE, TAINTED_TORMENTOR};
use crate::content::new372_c::pack_gain;
use crate::engine::{Game, Phase};
use crate::recruit::TRIPLE_REWARD;
use crate::state::{HandCard, Item, Minion, Pending, Player, Scouted, ShopSlot};

/// A card in hand that can be played now.
pub(crate) fn hand_card(hid: EntityId, item: Item) -> HandCard {
    HandCard {
        hid,
        item,
        locked: 0,
        link: 0,
        group: 0,
        group_left: 0,
        temporary: false,
        src: 0,
        combined: false,
        held: false,
        held_gold: 0,
        scroll: false,
    }
}

/// The engine id for a snapshot card: its replay entity id moved past [`ENTITY_OFFSET`], or a
/// fresh id.
fn eid_for(g: &mut Game, c: &SnapCard) -> EntityId {
    match c.entity {
        Some(e) => ENTITY_OFFSET.saturating_add(e),
        None => g.alloc_eid(),
    }
}
use crate::types::{EntityId, Kw};

/// One card of a snapshot. Stats and keywords default to the card's printed ones.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct SnapCard {
    pub id: String,
    /// The card's entity id in the replay (see [`ENTITY_OFFSET`]).
    #[serde(default)]
    pub entity: Option<EntityId>,
    #[serde(default)]
    pub atk: Option<i32>,
    #[serde(default)]
    pub hp: Option<i32>,
    #[serde(default)]
    pub golden: bool,
    /// Keyword names (`Kw::NAMES`); when given, they replace the printed keywords.
    #[serde(default)]
    pub keywords: Option<Vec<String>>,
    /// The first number the client fills into its text. Used for the Tier of a Triple Reward and
    /// for what is left of a minion's countdown ("(5 left!)", see [`countdown`]).
    #[serde(default)]
    pub value: Option<i32>,
    /// Spells that gave the minion an effect: "At the end of your turn, gain +X/+Y" with its
    /// amounts, or a Deathrattle (both 0).
    #[serde(default)]
    pub attached: Vec<SnapAttached>,
}

/// An effect a spell gave a minion.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct SnapAttached {
    /// The spell.
    pub id: String,
    #[serde(default)]
    pub atk: i32,
    #[serde(default)]
    pub hp: i32,
}

/// Engine ids of snapshot cards that carry a replay entity id `e` are `ENTITY_OFFSET + e`, far
/// above the ids the template game uses.
pub const ENTITY_OFFSET: EntityId = 1 << 30;

/// A choice the player faces in the snapshot.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct SnapPending {
    /// "discover" (cards to add to the hand), "hero" (the hero choice at the start),
    /// "hero_power" (a Hero Power offer), "trinket" (a trinket offer) or "timewarp" (a visit to
    /// the Timewarped Tavern).
    pub kind: String,
    pub options: Vec<SnapCard>,
    /// The card that offers the Discover, when known.
    #[serde(default)]
    pub source: Option<String>,
    /// Timewarp: the Chronum to spend, and what each option costs (empty: the table's costs).
    #[serde(default)]
    pub chronum: i32,
    #[serde(default)]
    pub costs: Vec<i32>,
}

/// What the leaderboard shows of an opponent, and the warband last fought.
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
    /// Final place of an eliminated opponent (0 while alive).
    #[serde(default)]
    pub placement: u8,
    /// The player's opponent in the next combat. When it is eliminated, its ghost fights.
    #[serde(default)]
    pub next: bool,
    /// The player's opponent in the last combat.
    #[serde(default)]
    pub last: bool,
    /// The warband it took into the last combat against the player, and the turn of that
    /// combat (0 = they have not met).
    #[serde(default)]
    pub board: Vec<SnapCard>,
    #[serde(default)]
    pub seen_turn: u32,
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
    /// The price the upgrade button shows, hero surcharges included (`Game::upgrade_price`);
    /// without it the template game's first-turn price stays.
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
    /// The player won / lost the last combat (neither: a tie, or no combat yet).
    #[serde(default)]
    pub won_last: bool,
    #[serde(default)]
    pub lost_last: bool,
    /// "This game" bonuses: the extra stats of the player's Blood Gems and Tavern spells, and
    /// of the minions (all / Elementals) in their Tavern.
    #[serde(default)]
    pub gem_atk: i32,
    #[serde(default)]
    pub gem_hp: i32,
    #[serde(default)]
    pub spell_atk: i32,
    #[serde(default)]
    pub spell_hp: i32,
    #[serde(default)]
    pub tavern_atk: i32,
    #[serde(default)]
    pub tavern_hp: i32,
    #[serde(default)]
    pub tavern_elemental_atk: i32,
    #[serde(default)]
    pub tavern_elemental_hp: i32,
    /// The Attack a Growing Ooze discarded now gives, and the Attack a Tainted Tormentor gives an
    /// Aberration (normal copies): they say how far their "this game" improvements are. A card
    /// in sight with a higher number wins (`discard_counts`).
    #[serde(default)]
    pub growing_ooze: i32,
    #[serde(default)]
    pub tormentor: i32,
    /// Fodders waiting for the next Refreshes, the next one first (`Player::fodder_queue`).
    #[serde(default)]
    pub fodder: Vec<u8>,
    /// Up to seven opponents, in any fixed order. Empty: the template game's.
    #[serde(default)]
    pub opponents: Vec<SnapOpponent>,
    /// A choice to make now.
    #[serde(default)]
    pub pending: Option<SnapPending>,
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

/// N of a text with a countdown from N ("After you spend 5 Gold, ... (5 left!)"). Only texts
/// whose every number is N: in the others the replay's first script value may be another one.
fn countdown(text: &str) -> Option<i32> {
    if !text.contains("left!)") {
        return None;
    }
    let mut ns = text
        .split(|c: char| !c.is_ascii_digit())
        .filter(|w| !w.is_empty())
        .map(|w| w.parse::<i32>().ok());
    let n = ns.next()??;
    ns.all(|m| m == Some(n)).then_some(n)
}

pub(crate) fn minion(g: &mut Game, c: &SnapCard) -> Result<Minion, String> {
    let id = card_of(c)?;
    if db().get(id).kind != CardKind::Minion {
        return Err(format!("{} is not a minion", c.id));
    }
    let eid = eid_for(g, c);
    let mut m = Minion::new(eid, id);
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
    if let (Some(left), Some(n)) = (c.value, countdown(&db().get(id).text))
        && (1..=n).contains(&left)
    {
        m.counter = n - left;
    }
    for a in &c.attached {
        m.attach(card(&a.id)?, pack_gain(a.atk, a.hp));
    }
    Ok(m)
}

fn item(g: &mut Game, c: &SnapCard) -> Result<Item, String> {
    let id = card_of(c)?;
    Ok(match db().get(id).kind {
        CardKind::Minion => Item::Minion(minion(g, c)?),
        _ if db().get(id).id == TRIPLE_REWARD => Item::Spell {
            card: id,
            data: c.value.unwrap_or(0),
        },
        _ => Item::spell(id),
    })
}

/// (Growing Oozes discarded this game, cards discarded this game), from the numbers their cards
/// show: a Growing Ooze gives 2 Attack more for each Ooze before it, a Tainted Tormentor 3 (6)
/// more for each card.
fn discard_counts(snap: &Snapshot) -> (i32, i32) {
    let (mut ooze, mut tormentor) = (snap.growing_ooze / 2, snap.tormentor / 3);
    for c in snap.board.iter().chain(&snap.hand) {
        let (Some(v), Ok(id)) = (c.value, card_of(c)) else {
            continue;
        };
        match db().get(db().normal_of(id)).id.as_str() {
            GROWING_OOZE => ooze = ooze.max(v / 2),
            TAINTED_TORMENTOR => {
                let step = if db().get(id).is_golden() { 6 } else { 3 };
                tormentor = tormentor.max(v / step);
            }
            _ => {}
        }
    }
    let oozes = (ooze - 1).max(0);
    // Every discarded Ooze is a discarded card.
    (oozes, (tormentor - 1).max(oozes))
}

/// Give `pl` the "this game" bonuses of `snap`.
pub(crate) fn apply_bonuses(pl: &mut Player, snap: &Snapshot) {
    let st = &mut pl.stats;
    st.gem_atk = snap.gem_atk;
    st.gem_hp = snap.gem_hp;
    st.spell_atk = snap.spell_atk;
    st.spell_hp = snap.spell_hp;
    st.tavern_atk = snap.tavern_atk;
    st.tavern_hp = snap.tavern_hp;
    st.tavern_elemental_atk = snap.tavern_elemental_atk;
    st.tavern_elemental_hp = snap.tavern_elemental_hp;
    let (oozes, cards) = discard_counts(snap);
    st.cards_discarded = cards;
    pl.fodder_queue = snap.fodder.clone();
    if oozes > 0 {
        pl.counters.retain(|x| x.0 != cid(GROWING_OOZE));
        pl.counters.push((cid(GROWING_OOZE), oozes));
    }
}

/// A game in the recruit phase whose seat 0 is in the position of `snap`; see the module
/// documentation. Errors name a card the table does not have.
pub fn game_from_snapshot(seed: u64, cfg: RulesConfig, snap: &Snapshot) -> Result<Game, String> {
    let hero = snap.hero.as_deref().map(card).transpose()?;
    let mut g = Game::new(seed, cfg);
    if let Some(p) = snap.pending.as_ref().filter(|p| p.kind == "hero") {
        // The hero choice: the game's own first decision, with the replay's offer.
        let options = p
            .options
            .iter()
            .map(|c| card(&c.id))
            .collect::<Result<Vec<_>, _>>()?;
        match g.players[0].pending.last_mut() {
            Some(Pending::HeroSelect { options: o }) => *o = options,
            _ => return Err("the template game has no hero choice".into()),
        }
        return Ok(g);
    }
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
    for (it, c) in hand.into_iter().zip(&snap.hand) {
        let hid = match &it {
            Item::Minion(m) => m.eid,
            _ => eid_for(&mut g, c),
        };
        hands.push(hand_card(hid, it));
    }
    let mut slots = Vec::with_capacity(shop.len());
    for (it, c) in shop.into_iter().zip(&snap.shop) {
        let sid = match &it {
            Item::Minion(m) => m.eid,
            _ => eid_for(&mut g, c),
        };
        let mut s = ShopSlot::new(sid, it);
        s.frozen = snap.frozen;
        slots.push(s);
    }
    g.turn = snap.turn.max(1);
    let surcharge = g.upgrade_price(0) - g.players[0].upgrade_cost;
    let pl = &mut g.players[0];
    if snap.turn > 1 {
        // Heroes that skip their first turn (A. F. Kay, Ambassador Faelin) left the template's
        // turn locked: only End Turn and Freeze would be legal.
        pl.skipping = false;
    }
    pl.health = snap.health;
    pl.armor = snap.armor;
    pl.tier = snap.tier.clamp(1, 7);
    pl.gold = snap.gold;
    if let Some(c) = snap.upgrade_cost {
        pl.upgrade_cost = c - surcharge;
    }
    pl.board = board;
    pl.hand = hands;
    pl.shop = slots;
    if let Some(p) = &snap.pending {
        let pending = match p.kind.as_str() {
            "discover" => {
                let options = p
                    .options
                    .iter()
                    .map(|c| item(&mut g, c))
                    .collect::<Result<Vec<_>, _>>()?;
                let source = match p.source.as_deref().map(card) {
                    Some(Ok(c)) => c,
                    _ => options.first().map(Item::card).ok_or("empty Discover")?,
                };
                Pending::Discover { source, options }
            }
            "timewarp" => {
                let mut options = Vec::with_capacity(p.options.len());
                for (i, c) in p.options.iter().enumerate() {
                    let it = item(&mut g, c)?;
                    let cost = p.costs.get(i).copied();
                    let cost = cost.unwrap_or_else(|| db().get(it.card()).cost);
                    options.push((it, cost));
                }
                let major = options.iter().any(|o| db().get(o.0.card()).tier == 5);
                Pending::Timewarp {
                    options,
                    chronum: p.chronum,
                    major,
                }
            }
            "hero_power" | "trinket" => {
                let options = p
                    .options
                    .iter()
                    .map(card_of)
                    .collect::<Result<Vec<_>, _>>()?;
                if p.kind == "trinket" {
                    Pending::Trinket {
                        options,
                        free: false,
                        replace: None,
                    }
                } else {
                    Pending::HeroPowerChoice { options, slot: 0 }
                }
            }
            k => return Err(format!("unknown pending choice {k}")),
        };
        g.players[0].pending.push(pending);
    }
    g.players[0].stats.won_last = snap.won_last;
    g.players[0].stats.lost_last = snap.lost_last;
    apply_bonuses(&mut g.players[0], snap);
    if !snap.opponents.is_empty() {
        let n = g.players.len();
        let pl = &mut g.players[0];
        pl.next_opponent = None;
        pl.last_opponent = None;
        pl.next_is_ghost = false;
        pl.scouted.clear();
        pl.scouted.resize_with(n, Scouted::default);
    }
    for (i, o) in snap.opponents.iter().enumerate().take(g.players.len() - 1) {
        let seat = i + 1;
        // A card the table lacks (a summoned token) is left out of the remembered warband.
        let board: Vec<Minion> = o
            .board
            .iter()
            .filter_map(|c| minion(&mut g, c).ok())
            .collect();
        let op = &mut g.players[seat];
        op.health = o.health;
        op.armor = o.armor;
        if let Some(t) = o.tier {
            op.tier = t.clamp(1, 7);
        }
        if let Some(h) = o.hero.as_deref().and_then(|h| db().find(h)) {
            op.hero = Some(h);
        }
        op.alive = o.alive;
        op.placement = if o.alive { 0 } else { o.placement };
        let pl = &mut g.players[0];
        if o.next {
            pl.next_opponent = o.alive.then_some(seat);
            pl.next_is_ghost = !o.alive;
        }
        if o.last && o.alive {
            pl.last_opponent = Some(seat);
        }
        if o.seen_turn > 0 {
            pl.scouted[seat] = Scouted {
                board: Arc::new(board),
                turn: o.seen_turn,
            };
        }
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
    fn the_upgrade_price_is_the_one_on_the_button() {
        let price = |hero: Option<&str>, upgrade_cost| {
            let snap = Snapshot {
                turn: 2,
                hero: hero.map(Into::into),
                health: 30,
                tier: 1,
                gold: 4,
                upgrade_cost,
                ..Default::default()
            };
            let g = game_from_snapshot(1, RulesConfig::default(), &snap).unwrap();
            let up = g.legal_mask(0)[crate::actions::A_UPGRADE];
            (g.upgrade_price(0), up)
        };
        assert_eq!(price(None, Some(4)), (4, true));
        assert_eq!(price(None, Some(5)), (5, false));
        // The hero whose power makes upgrades cost (1) more: the button includes it.
        let hero = db()
            .iter()
            .find(|c| {
                c.kind == CardKind::Hero && {
                    let snap = Snapshot {
                        turn: 1,
                        hero: Some(c.id.clone()),
                        health: 30,
                        tier: 1,
                        gold: 3,
                        ..Default::default()
                    };
                    game_from_snapshot(1, RulesConfig::default(), &snap)
                        .is_ok_and(|g| g.upgrade_price(0) > g.players[0].upgrade_cost)
                }
            })
            .expect("a hero with the upgrade surcharge");
        assert_eq!(price(Some(&hero.id), Some(4)), (4, true));
    }

    #[test]
    fn heroes_that_skip_their_first_turn_can_act_later() {
        for hero in ["BG22_HERO_201", "TB_BaconShop_HERO_16"] {
            let sells = |turn| {
                let snap = Snapshot {
                    turn,
                    hero: Some(hero.into()),
                    health: 30,
                    tier: 1,
                    gold: 6,
                    board: vec![SnapCard {
                        id: some_minion().into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                };
                let g = game_from_snapshot(1, RulesConfig::default(), &snap).unwrap();
                g.legal_mask(0)[crate::actions::A_SELL]
            };
            assert!(!sells(1) && sells(4), "{hero}");
        }
    }

    #[test]
    fn opponents_are_shown_as_the_player_knows_them() {
        let id = some_minion().to_string();
        let fought = SnapOpponent {
            health: 12,
            armor: 0,
            tier: Some(4),
            alive: true,
            last: true,
            board: vec![SnapCard {
                id,
                atk: Some(8),
                hp: Some(6),
                ..Default::default()
            }],
            seen_turn: 5,
            ..Default::default()
        };
        let dead = SnapOpponent {
            health: -3,
            alive: false,
            placement: 8,
            next: true,
            ..Default::default()
        };
        let snap = Snapshot {
            turn: 6,
            health: 20,
            tier: 3,
            gold: 8,
            won_last: true,
            opponents: vec![fought, dead],
            ..Default::default()
        };
        let g = game_from_snapshot(1, RulesConfig::default(), &snap).unwrap();
        let (board, turn) = g.known_board(0, 1);
        assert_eq!((board.len(), board[0].atk, turn), (1, 8, 5));
        assert!(g.known_board(0, 2).0.is_empty());
        let (me, a, b) = (&g.players[0], &g.players[1], &g.players[2]);
        assert_eq!((a.health, a.tier, a.placement), (12, 4, 0));
        assert_eq!((b.alive, b.placement), (false, 8));
        assert_eq!((me.last_opponent, me.next_opponent), (Some(1), None));
        assert!(me.next_is_ghost && me.stats.won_last && !me.stats.lost_last);
    }

    #[test]
    fn pending_choices_and_entity_ids() {
        let id = some_minion().to_string();
        let c = |e: Option<EntityId>| SnapCard {
            id: id.clone(),
            entity: e,
            ..Default::default()
        };
        let snap = Snapshot {
            turn: 2,
            health: 30,
            tier: 1,
            gold: 3,
            board: vec![c(Some(77))],
            pending: Some(SnapPending {
                kind: "discover".into(),
                options: vec![c(None), c(None), c(None)],
                source: None,
                ..Default::default()
            }),
            ..Default::default()
        };
        let g = game_from_snapshot(1, RulesConfig::default(), &snap).unwrap();
        assert_eq!(g.players[0].board[0].eid, ENTITY_OFFSET + 77);
        let mask = g.legal_mask(0);
        let a = crate::actions::A_CHOOSE;
        assert!(mask[a] && mask[a + 2] && !mask[a + 3] && !mask[crate::actions::A_END]);

        // A Timewarp visit: with 1 Chronum left, a card for 2 can't be taken; the choice after
        // the last option leaves.
        let tw = |cost: i32| {
            let d = db()
                .iter()
                .find(|d| d.pools.timewarp && d.normal.is_none() && d.tier == 3 && d.cost == cost);
            SnapCard {
                id: d.unwrap().id.clone(),
                ..Default::default()
            }
        };
        let snap = Snapshot {
            turn: 6,
            health: 30,
            tier: 3,
            pending: Some(SnapPending {
                kind: "timewarp".into(),
                options: vec![tw(2), tw(1)],
                chronum: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        let g = game_from_snapshot(1, RulesConfig::default(), &snap).unwrap();
        let mask = g.legal_mask(0);
        assert!(!mask[a] && mask[a + 1] && mask[a + 2] && !mask[a + 3]);

        let heroes: Vec<SnapCard> = db()
            .iter()
            .filter(|c| c.kind == CardKind::Hero && c.id.starts_with("TB_BaconShop_HERO"))
            .take(4)
            .map(|c| SnapCard {
                id: c.id.clone(),
                ..Default::default()
            })
            .collect();
        let snap = Snapshot {
            pending: Some(SnapPending {
                kind: "hero".into(),
                options: heroes.clone(),
                source: None,
                ..Default::default()
            }),
            ..Default::default()
        };
        let g = game_from_snapshot(1, RulesConfig::default(), &snap).unwrap();
        match g.players[0].pending.last() {
            Some(Pending::HeroSelect { options }) => {
                assert_eq!(options[3], db().find(&heroes[3].id).unwrap())
            }
            other => panic!("{other:?}"),
        }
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
