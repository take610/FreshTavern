//! The Timewarped Tavern (34.2 system; official 34.2 notes and the Developer Insight of
//! 2025-12-01, forum topic 154893).
//!
//! A visit is a `Pending::Timewarp`: five cards bought with Chronum instead of Gold. It is
//! opened at the start of a turn, before the normal recruit phase: by the global system on
//! turns 6 (Minor) and 9 (Major) when `RulesConfig::timewarp_enabled`, and by Morchie
//! (turn 5, Minor) and Murozond (turn 8, Major) through their hero powers.
//!
//! Offer rules (client tags of 37.2.2, checked against the 445 visits of 227 replays of 37.2;
//! `docs/TIMEWARP.md`): 3 minions + 2 non-minions, two costing 2 and three costing 1. One minion
//! is tied to the most common type of the warband and hand; the others are any the player can be
//! offered: cards open to everyone (`CardDef::tw_open`), and cards of a type the player is "in"
//! (2 minions for Minor, 3 for Major). At most one card of each other type. The Minor Timewarp
//! includes a second Hero Power while the player has only one, and its spell costs 1.
//! Unspent Chronum is lost; only Timewarped Investment (offered in the Minor Timewarp of the global
//! system) carries one Chronum over to the Major Timewarp.

use super::*;
use crate::cards::{CardDef, CardKind};
use crate::state::Pending;

/// Timewarped Investment ("gain 1 extra Chronum at your next Timewarp").
const INVESTMENT: &str = "BG34_Treasure_300";

/// Timewarped Scroll ("each turn this is in your hand, transform into a random 2-Cost card from
/// the Minor Timewarp").
const SCROLL: &str = "BG34_Treasure_610";

/// Timewarp "Power of X" spells (a second Hero Power; Minor Timewarp only).
pub fn is_power(d: &CardDef) -> bool {
    d.pools.timewarp && d.kind == CardKind::TavernSpell && d.text.contains("second Hero Power")
}

/// Heroes whose Hero Power bans Timewarped Clan Trainer and Skipper (37.2.2): Voone, Reno,
/// Zerek, Eternus, Morchie, Sylvanas.
const TRAINER_BANS: [&str; 6] = [
    "BG26_HERO_104",
    "TB_BaconShop_HERO_41",
    "BG31_HERO_005",
    "DBF_136236",
    "BG34_HERO_004",
    "BG23_HERO_306",
];
/// Heroes whose Hero Power bans Timewarped Future Fighter (37.2.2): Voone, Reno, Zerek,
/// Sylvanas, Gallywix, Millhouse, Flurgl, Kael'thas, Sindragosa.
const FIGHTER_BANS: [&str; 9] = [
    "BG26_HERO_104",
    "TB_BaconShop_HERO_41",
    "BG31_HERO_005",
    "BG23_HERO_306",
    "TB_BaconShop_HERO_10",
    "TB_BaconShop_HERO_49",
    "TB_BaconShop_HERO_55",
    "TB_BaconShop_HERO_60",
    "TB_BaconShop_HERO_27",
];

/// Whether one of the player's Hero Powers (their own or a second one) is the Hero Power of one
/// of these heroes.
fn power_from(pl: &crate::state::Player, heroes: &[&str]) -> bool {
    let d = db();
    heroes.iter().any(|h| {
        d.find(h)
            .and_then(|h| d.get(h).hero_power)
            .is_some_and(|hp| pl.power_cards().any(|x| x == hp))
    })
}

/// Card-specific offer conditions (Developer Insight; 37.2.2 bans).
/// Not implemented on purpose: "Jungle King / Tamuzo only if you summoned a minion in the previous
/// combat" -- they follow the Beast type rule alone.
fn card_ok(c: &Ctx, side: Side, d: &CardDef) -> bool {
    let Some(pl) = c.player_ref(side) else {
        return false;
    };
    let board = &c.boards[side];
    let hero = pl.hero.map(|h| db().get(h).id.as_str()).unwrap_or("");
    let has = |f: fn(&Minion) -> bool| board.iter().any(f);
    if d.tw_menagerie {
        let races: Vec<Races> = board
            .iter()
            .map(|m| m.races)
            .chain(c.hand_minions(side).into_iter().map(|x| x.2))
            .collect();
        if distinct_types_of(&races) < 3 {
            return false;
        }
    }
    match d.id.as_str() {
        // Timewarped Skipper: not for heroes whose minions sell or cost differently, nor (37.2.2)
        // with a Hero Power from the `TRAINER_BANS` heroes.
        "BG34_Giant_072" => {
            !power_from(pl, &TRAINER_BANS)
                && ![
                    "TB_BaconShop_HERO_10",
                    "TB_BaconShop_HERO_49",
                    "TB_BaconShop_HERO_27",
                    "TB_BaconShop_HERO_55",
                    "BG26_HERO_101",
                    "TB_BaconShop_HERO_60",
                ]
                .contains(&hero)
        }
        // Timewarped Lei: the hero needs a Buddy.
        "BG34_Giant_602" => c.owner[side]
            .and_then(|p| super::buddies_c::power_buddy(c, p))
            .is_some(),
        // Timewarped Clan Trainer (37.2.2).
        "DBF_135908" => !power_from(pl, &TRAINER_BANS),
        // Timewarped Future Fighter (37.2.2).
        "DBF_136409" => !power_from(pl, &FIGHTER_BANS),
        // Power of Sylvanas: banned in lobbies with Aberrations (37.2.1).
        "BG34_HeroPowerSpell_017" => !c.g.lobby_races.intersects(Races::ABERRATION),
        // Timewarped Saurolisk: not for N'Zoth.
        "BG34_Giant_202" => hero != "TB_BaconShop_HERO_93",
        // Timewarped Whirl-O-Tron: needs a Deathrattle minion.
        "BG34_Giant_599" => has(|m| crate::script::minion_has(m, crate::script::Hook::Deathrattle)),
        // Timewarped Murk-Eye: needs a Battlecry minion.
        "BG34_Giant_318" => has(|m| crate::script::minion_has(m, crate::script::Hook::Battlecry)),
        _ => true,
    }
}

/// The cards a visit could offer this player, and the player's most common minion type
/// (warband and hand; ties random; `Races::NONE` without typed minions). `gated`: cards that
/// are not `tw_open` need the player to be "in" their type, as in a visit. A Discover shows
/// every type of the lobby, and so does a visit without any typed minion (Eternus's on turn 1).
fn eligible(c: &mut Ctx, side: Side, major: bool, gated: bool) -> (Vec<&'static CardDef>, Races) {
    let Some(p) = c.owner[side] else {
        return (vec![], Races::NONE);
    };
    let tier = if major { 5 } else { 3 };
    let need = c.g.cfg.timewarp_type_min[usize::from(major)];
    let lobby = c.g.lobby_races;
    let all = c.g.cfg.content == crate::config::ContentMode::AllVanilla;
    // Minions of each type on board and in hand (all-type minions count for every type).
    let races: Vec<Races> = c.boards[side]
        .iter()
        .map(|m| m.races)
        .chain(c.hand_minions(side).into_iter().map(|x| x.2))
        .collect();
    let counts: Vec<(Races, usize)> = Races::ALL
        .iter()
        .map(|t| (t, races.iter().filter(|r| r.intersects(t)).count()))
        .collect();
    let mut in_types = counts
        .iter()
        .filter(|x| x.1 >= need)
        .fold(Races::NONE, |a, x| a.union(x.0));
    // Heroes tied to a type can always be offered its cards.
    if let Some(h) = c.g.players[p].hero {
        in_types = in_types.union(db().get(h).assoc);
    }
    // The most common type in the warband and hand (ties random), whatever its count: two of the
    // three minions are tied to it.
    // (Only types of this lobby: an all-type minion counts for every type.)
    let in_lobby = |x: &&(Races, usize)| x.0.intersects(lobby);
    let top = counts
        .iter()
        .filter(in_lobby)
        .map(|x| x.1)
        .filter(|n| *n > 0)
        .max();
    let tied: Vec<Races> = counts
        .iter()
        .filter(in_lobby)
        .filter(|x| Some(x.1) == top)
        .map(|x| x.0)
        .collect();
    let most = c.g.rng.pick(&tied).copied().unwrap_or(Races::NONE);
    in_types = in_types.union(most);
    let gated = gated && !most.is_none();
    let warband = c.boards[side].len();
    let powers = c.g.players[p].powers.len();
    let owned: Vec<CardId> = c.g.players[p].power_cards().collect();

    let cands: Vec<&CardDef> = db()
        .iter()
        .filter(|d| d.pools.timewarp && d.normal.is_none() && d.tier == tier)
        .filter(|d| all || script(d.cid).is_some())
        .filter(|d| d.tw_types.is_none() || d.tw_types.intersects(lobby))
        .filter(|d| {
            // One and the same type must be in the lobby and one the player is in.
            !gated || d.tw_open || d.tw_types.intersects(Races(lobby.0 & in_types.0))
        })
        .filter(|d| warband >= d.tw_min_minions as usize)
        .filter(|d| {
            if !is_power(d) {
                return true;
            }
            // A second Hero Power: only while the player has one, and not their own (by name
            // too: "Double Time can no longer be offered if you already have that Hero Power
            // equipped", 37.2.2).
            let name = d.text.split('\'').nth(1).unwrap_or_default();
            let in_lobby = hero_power_pool(c.g);
            let has_name = owned
                .iter()
                .any(|x| db().get(*x).name.eq_ignore_ascii_case(name));
            powers < 2
                && !has_name
                && hero_power_named(name)
                    .is_some_and(|hp| !owned.contains(&hp) && in_lobby.contains(&hp))
        })
        // Timewarped Investment saves a Chronum for the Major Timewarp: only with the global
        // system, in the Minor one.
        .filter(|d| d.id != INVESTMENT || (c.g.cfg.timewarp_enabled && !major))
        .filter(|d| card_ok(c, side, d))
        .collect();
    (cands, most)
}

/// Minions for a Discover from the Timewarp ("Discover a 2-Cost minion from the Minor Timewarp"):
/// `n` different minions costing `cost` Chronum. See `discover_cards`.
pub fn discover_minions(c: &mut Ctx, side: Side, major: bool, cost: i32, n: usize) -> Vec<CardId> {
    discover_cards(c, side, major, cost, n, true)
}

/// As `discover_minions`, for "Discover a 1-Cost card from the Major Timewarp" (Timewarped
/// Beanstalk): spells too unless `minions_only`. Second Hero Powers are never Discovered. Any
/// card of the lobby's types can come, whatever the player collects (replays of Timewarped
/// Morchie and Revelation).
pub fn discover_cards(
    c: &mut Ctx,
    side: Side,
    major: bool,
    cost: i32,
    n: usize,
    minions_only: bool,
) -> Vec<CardId> {
    let (cands, _) = eligible(c, side, major, false);
    let ws: Vec<(CardId, u64)> = cands
        .into_iter()
        .filter(|d| d.cost == cost && !is_power(d))
        .filter(|d| d.kind == CardKind::Minion || !minions_only)
        .map(|d| (d.cid, d.tw_weight as u64))
        .collect();
    c.weighted_distinct(ws, n)
}

/// The dearest card a visit offers. (Timewarped Murozond, Secrecy and Master Thief cost 3: no
/// visit of the replays has one.)
const MAX_COST: i32 = 2;

/// Build the offer: (card, Chronum cost), the two 2-Chronum cards first.
pub fn offer(c: &mut Ctx, side: Side, major: bool) -> Vec<(Item, i32)> {
    if c.owner[side].is_none() {
        return vec![];
    }
    let (cands, most) = eligible(c, side, major, true);
    let experimental = c.g.cfg.experimental_mode;
    let mut picked: Vec<&'static CardDef> = vec![];
    // Draw one more card among those that pass `f`, by offer weight.
    let take = |c: &mut Ctx, picked: &mut Vec<&'static CardDef>, f: &dyn Fn(&CardDef) -> bool| {
        let ws: Vec<(CardId, u64)> = cands
            .iter()
            .filter(|d| d.cost <= MAX_COST && f(d))
            .filter(|d| !picked.iter().any(|x| x.cid == d.cid))
            .filter(|d| {
                !experimental || !is_starcraft(d) || !picked.iter().any(|x| is_starcraft(x))
            })
            .map(|d| (d.cid, d.tw_weight as u64))
            .collect();
        let card = c.weighted_distinct(ws, 1).first().copied();
        picked.extend(card.map(|x| db().get(x)));
        card.is_some()
    };
    let minion = |d: &CardDef| d.kind == CardKind::Minion;
    let spell = |d: &CardDef| d.kind != CardKind::Minion && !is_power(d);
    let cheap = |d: &CardDef| d.cost <= 1;

    // 1. The two non-minions. Minor: a second Hero Power of any cost and a cheap spell (two of
    // them without a Hero Power). Major: a cheap spell and one of either cost, each cost as
    // often as the other.
    if major {
        let second_cheap = c.g.rng.below(2) == 0;
        take(c, &mut picked, &|d| spell(d) && cheap(d));
        let _ = take(c, &mut picked, &|d| spell(d) && cheap(d) == second_cheap)
            || take(c, &mut picked, &spell);
    } else {
        let _ = take(c, &mut picked, &is_power) || take(c, &mut picked, &|d| spell(d) && cheap(d));
        take(c, &mut picked, &|d| spell(d) && cheap(d));
    }
    // 2. Three minions, so that the offer has three cheap cards and two dear ones. The first is
    // tied to the most common type.
    for k in 0..3 {
        let cheaps = picked.iter().filter(|d| cheap(d)).count();
        let room = [picked.len() - cheaps < 2, cheaps < 3]; // [dear, cheap]
        let fits = |d: &CardDef| minion(d) && room[usize::from(cheap(d))];
        if k == 0 && take(c, &mut picked, &|d| fits(d) && d.tw_types.intersects(most)) {
            continue;
        }
        // At most one card of a type that isn't the most common one.
        let used = picked
            .iter()
            .filter(|d| !d.tw_types.intersects(most))
            .fold(Races::NONE, |a, d| a.union(d.tw_types));
        let _ = take(c, &mut picked, &|d| {
            fits(d) && (d.tw_types.intersects(most) || !d.tw_types.intersects(used))
        }) || take(c, &mut picked, &fits)
            || take(c, &mut picked, &minion);
    }
    c.g.rng.shuffle(&mut picked);
    picked.sort_by_key(|d| cheap(d));
    picked
        .into_iter()
        .map(|d| {
            let item = if d.kind == CardKind::Minion {
                Item::Minion(c.new_minion(side, d.cid))
            } else {
                Item::spell(d.cid)
            };
            (item, d.cost)
        })
        .collect()
}

/// Visit the Timewarped Tavern: the choice opens on top of the player's pending stack.
pub fn open(c: &mut Ctx, side: Side, major: bool) {
    let Some(p) = c.owner[side] else { return };
    let options = offer(c, side, major);
    if options.is_empty() {
        return;
    }
    let saved = std::mem::take(&mut c.g.players[p].chronum_saved);
    let chronum = if c.g.cfg.experimental_mode {
        let pl = &mut c.g.players[p];
        if pl.chronum_granted_turn != c.g.turn {
            pl.chronum_balance += c.g.cfg.timewarp_chronum;
            pl.chronum_granted_turn = c.g.turn;
        }
        pl.chronum_balance += saved;
        pl.chronum_balance
    } else {
        c.g.cfg.timewarp_chronum + saved
    };
    let kind = if major { "Major" } else { "Minor" };
    c.g.log(|| format!("p{p} visits the {kind} Timewarp with {chronum} Chronum"));
    c.g.players[p].pending.push(Pending::Timewarp {
        options,
        chronum,
        major,
    });
}

/// A card bought in the Timewarped Tavern. "Casts When Bought" spells are cast; anything
/// else goes to the hand, waiting for space if it is full (the real hand limit grows
/// temporarily). The hand, board and Hero Power "do not function" there: no buy triggers.
pub fn bought(c: &mut Ctx, side: Side, item: Item) {
    // The purchase itself stays inside the visit even if the final choice popped its menu.
    let old = std::mem::replace(&mut c.timewarp_purchase[side], true);
    bought_inner(c, side, item);
    // Also consume direct stat writes before the final purchase resumes reactions.
    c.mishmash_sync(side);
    c.timewarp_purchase[side] = old;
}

fn bought_inner(c: &mut Ctx, side: Side, item: Item) {
    let Some(p) = c.owner[side] else { return };
    let card = item.card();
    let name = &db().get(card).name;
    c.g.log(|| format!("p{p} takes {name} from the Timewarp"));
    if !matches!(item, Item::Minion(_))
        && script(card).is_some_and(|s| s.has_flag(flag::CAST_ON_BUY))
    {
        c.cast_spell(side, card, 0, 0, 0);
        return;
    }
    if c.g.cfg.experimental_mode {
        c.add_timewarp_purchase(side, item);
    } else if c.g.players[p].hand.len() >= c.g.cfg.hand_size {
        c.g.players[p].hand_queue.push(item);
    } else {
        c.add_to_hand(side, item);
    }
    turn_scrolls(c, side, false);
}

/// Timewarped Scrolls in hand turn into a random 2-Cost card from the Minor Timewarp; what they
/// became turns again (`all`: at the start of each turn in hand). A visit comes before the start
/// of the turn, so a Scroll bought there turns at once (`!all`). Never a second Hero Power.
pub fn turn_scrolls(c: &mut Ctx, side: Side, all: bool) {
    let Some(p) = c.owner[side] else { return };
    let scroll = cid(SCROLL);
    let turning: Vec<EntityId> = c.g.players[p]
        .hand
        .iter()
        .filter(|h| h.item.card() == scroll || (all && h.scroll))
        .map(|h| h.hid)
        .collect();
    for hid in turning {
        let cands = super::tw_quilboar_neutral::minor_timewarp(c, |d| d.cost == 2);
        let Some(&card) = c.g.rng.pick(&cands) else {
            return;
        };
        let item = if db().get(card).kind == CardKind::Minion {
            Item::Minion(c.new_minion(side, card))
        } else {
            Item::spell(card)
        };
        if let Some(h) = c.g.players[p].hand.iter_mut().find(|h| h.hid == hid) {
            // A minion in hand goes by its own id.
            if let Item::Minion(m) = &item {
                h.hid = m.eid;
            }
            h.item = item;
            h.scroll = true;
        }
    }
}

/// The StarCraft-themed assets; Ultralisk is currently outside the enabled offer pool.
fn is_starcraft(d: &CardDef) -> bool {
    matches!(
        d.id.as_str(),
        "BG34_Giant_597" | "BG34_Giant_598" | "BG34_Treasure_994"
    )
}
