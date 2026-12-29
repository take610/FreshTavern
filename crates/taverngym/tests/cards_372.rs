//! 37.2 cards: a sample of the new and returning shop cards, the spells and tokens they give,
//! and the Timewarped cards, each checked through the engine paths they use.

mod common;
use common::*;
use taverngym::state::ShopSlot;

/// Deserted Golem: a vanilla 5/5 token without a script.
const GOLEM: &str = "BG29_864t";
const ALLEYCAT: &str = "BG_CFM_315";

fn eid(g: &Game, p: PlayerId, i: usize) -> u32 {
    g.players[p].board[i].eid
}

/// Activate the minion at `idx`; answer a target choice with the board minion at `target`.
fn activate(g: &mut Game, p: PlayerId, idx: usize, target: Option<u32>) {
    g.players[p].gold = 10;
    g.apply(p, Action::Activate(idx)).unwrap();
    if let Some(t) = target {
        let Some(Pending::Target { options, .. }) = g.players[p].pending.last() else {
            panic!("expected a target choice")
        };
        let i = options.iter().position(|e| *e == t).unwrap();
        g.apply(p, Action::Choose(i)).unwrap();
    }
}

fn put_in_shop(g: &mut Game, p: PlayerId, id: &str) -> usize {
    let m = minion(g, p, id);
    let sid = g.alloc_eid();
    g.players[p].shop.push(ShopSlot::new(sid, Item::Minion(m)));
    g.players[p].shop.len() - 1
}

#[test]
fn echoing_roar_attaches_an_end_of_turn_buff() {
    let mut g = game(1);
    set_board(&mut g, 0, &[GOLEM]);
    give(&mut g, 0, "BG28_814");
    cast_on(&mut g, 0, 0);
    assert_eq!(stats(&g, 0), [(5, 5)]);
    assert!(g.players[0].board[0].attached.contains(&cid("BG28_814")));
    g.apply(0, Action::EndTurn).unwrap();
    assert_eq!(stats(&g, 0), [(8, 8)]);
}

#[test]
fn command_the_elements_gives_the_four_invocations() {
    let mut g = game(2);
    give(&mut g, 0, "DBF_135226");
    play_last(&mut g, 0);
    let hand: Vec<CardId> = g.players[0].hand.iter().map(|h| h.item.card()).collect();
    for id in ["DBF_135223", "DBF_135224", "DBF_135225", "DBF_135222"] {
        assert!(hand.contains(&cid(id)), "{id} missing");
    }
}

#[test]
fn an_invocation_gives_its_keyword_only_to_an_elemental() {
    let mut g = game(3);
    // Sellemental (an Elemental) and a Golem.
    set_board(&mut g, 0, &["BGS_115", GOLEM]);
    give(&mut g, 0, "DBF_135223");
    cast_on(&mut g, 0, 0);
    give(&mut g, 0, "DBF_135223");
    cast_on(&mut g, 0, 1);
    assert!(g.players[0].board[0].has(Kw::TAUNT));
    assert!(!g.players[0].board[1].has(Kw::TAUNT));
    assert_eq!(stats(&g, 0)[1], (8, 8));
}

#[test]
fn goldrinns_blessing_gives_beasts_stats_for_the_game() {
    let mut g = game(4);
    set_board(&mut g, 0, &[ALLEYCAT, GOLEM]);
    give(&mut g, 0, "DBF_136104");
    play_last(&mut g, 0);
    assert_eq!(g.players[0].stats.beast_atk, 2);
    assert_eq!(stats(&g, 0), [(3, 3), (5, 5)]);
}

#[test]
fn power_of_snake_eyes_makes_lucky_roll_the_second_hero_power() {
    let mut g = game(5);
    give(&mut g, 0, "DBF_136057");
    play_last(&mut g, 0);
    assert_eq!(g.players[0].powers.len(), 2);
    assert_eq!(db().get(g.players[0].powers[1].card).name, "Lucky Roll");
}

#[test]
fn cut_rate_crewman_costs_two() {
    let mut g = game(6);
    let i = put_in_shop(&mut g, 0, "DBF_136260");
    assert_eq!(g.slot_price(0, i).unwrap().0, 2);
    let j = put_in_shop(&mut g, 0, GOLEM);
    assert_eq!(g.slot_price(0, j).unwrap().0, g.cfg.buy_cost);
}

#[test]
fn ancestral_automaton_counts_the_others_summoned() {
    let mut g = game(7);
    for _ in 0..3 {
        give(&mut g, 0, "BG_TTN_401");
        play_last(&mut g, 0);
    }
    assert_eq!(g.players[0].stats.automatons_summoned, 3);
    let base = db().get(cid("BG_TTN_401"));
    // The last one has two others; the first one too.
    for m in &g.players[0].board {
        assert_eq!((m.atk, m.hp), (base.atk + 8, base.hp + 4));
    }
}

#[test]
fn timewarped_duke_grows_with_discarded_cards() {
    let mut g = game(8);
    set_board(&mut g, 0, &["DBF_136270"]);
    let base = (g.players[0].board[0].atk, g.players[0].board[0].hp);
    let h = give(&mut g, 0, GOLEM);
    g.with_recruit(0, |c| {
        taverngym::recruit::discard_card(c, 0, h);
    });
    assert_eq!(stats(&g, 0), [(base.0 + 3, base.1 + 3)]);
}

#[test]
fn timewarped_tumor_absorbs_a_discarded_minion() {
    let mut g = game(9);
    set_board(&mut g, 0, &["DBF_136274"]);
    let before = stats(&g, 0)[0];
    let h = give(&mut g, 0, GOLEM);
    g.with_recruit(0, |c| {
        taverngym::recruit::discard_card(c, 0, h);
    });
    assert_eq!(stats(&g, 0), [(before.0 + 5, before.1 + 5)]);
}

#[test]
fn timewarped_hardlight_gains_the_damage_a_shield_prevents() {
    let mut g = game(10);
    set_board(&mut g, 0, &["DBF_135019", GOLEM]);
    g.players[0].board[1].kw.set(Kw::DIVINE_SHIELD);
    g.players[0].board[1].shield_hits = 1;
    let before = g.players[0].board[0].atk;
    let (hl, golem) = (eid(&g, 0, 0), eid(&g, 0, 1));
    let mut c = combat_ctx(&mut g);
    c.damage(0, golem, 4);
    assert_eq!(c.minion(hl).unwrap().atk, before + 4);
    assert!(!c.minion(golem).unwrap().has(Kw::DIVINE_SHIELD));
}

#[test]
fn timewarped_clan_trainer_doubles_the_two_lowest_attack_minions() {
    let mut g = game(11);
    set_board(&mut g, 0, &["DBF_135908", GOLEM, ALLEYCAT]);
    g.players[0].board[0].atk = 9;
    activate(&mut g, 0, 0, None);
    assert_eq!(stats(&g, 0)[1..], [(10, 10), (2, 2)]);
}

#[test]
fn timewarped_kthir_discards_the_hand_for_stats() {
    let mut g = game(12);
    set_board(&mut g, 0, &["DBF_136280", GOLEM]);
    give(&mut g, 0, GOLEM);
    give(&mut g, 0, ALLEYCAT);
    activate(&mut g, 0, 0, None);
    assert!(g.players[0].hand.is_empty());
    assert_eq!(stats(&g, 0)[1], (11, 11));
}

#[test]
fn timewarped_nether_construct_doubles_tavern_minions() {
    let mut g = game(13);
    set_board(&mut g, 0, &["DBF_135898"]);
    g.players[0].shop.clear();
    put_in_shop(&mut g, 0, GOLEM);
    activate(&mut g, 0, 0, None);
    let m = g.players[0].shop[0].item.as_minion().unwrap();
    assert_eq!((m.atk, m.hp), (10, 10));
}

#[test]
fn squirky_makes_a_stat_spell_give_more() {
    let mut g = game(14);
    set_board(&mut g, 0, &["DBF_135479", GOLEM]);
    let h = give(&mut g, 0, "BG28_814");
    g.players[0].gold = 10;
    g.apply(0, Action::Activate(0)).unwrap();
    let Some(Pending::Target { options, .. }) = g.players[0].pending.last() else {
        panic!("expected a hand choice")
    };
    let i = options.iter().position(|e| *e == h).unwrap();
    g.apply(0, Action::Choose(i)).unwrap();
    // The tagged copy gives +3/+3 more when it buffs (`Ctx::spell_buff`).
    let Item::Spell { data, .. } = g.players[0].hand[0].item else {
        panic!("a spell")
    };
    assert_eq!(taverngym::content::new372_d::squirky_extra(data), 3);
}

#[test]
fn timewarped_concierge_discounts_stat_spells() {
    let mut g = game(15);
    let roar = cid("BG28_814");
    let cost = db().get(roar).cost;
    assert_eq!(g.spell_price(0, roar), cost);
    set_board(&mut g, 0, &["DBF_136300"]);
    assert_eq!(g.spell_price(0, roar), (cost - 1).max(0));
}

#[test]
fn every_pool_card_has_a_script() {
    let missing: Vec<String> = db()
        .iter()
        .filter(|d| d.normal.is_none())
        .filter(|d| d.pools.minion || d.pools.spell || d.pools.timewarp || d.pools.tier7)
        .filter(|d| !taverngym::script::implemented(d.cid))
        .map(|d| format!("{} {}", d.id, d.name))
        .collect();
    assert!(missing.is_empty(), "{missing:?}");
}

#[test]
fn timewarped_goldrinn_casts_two_blessings() {
    for (id, casts) in [("BG34_Giant_362", 2), ("BG34_Giant_362_G", 4)] {
        let mut g = game(60);
        set_board(&mut g, 0, &[id]);
        let e = eid(&g, 0, 0);
        g.with_recruit(0, |c| {
            c.destroy(e);
            c.resolve_deaths();
        });
        let st = &g.players[0].stats;
        assert_eq!((st.beast_atk, st.beast_hp), (2 * casts, 2 * casts), "{id}");
    }
}

#[test]
fn timewarped_vaelastrasz_gets_a_dragon() {
    let mut g = (61..)
        .map(game)
        .find(|g| g.lobby_races.intersects(Races::DRAGON))
        .unwrap();
    g.players[0].hand.clear();
    set_board(&mut g, 0, &["BG34_Giant_585"]);
    let mut wall = minion(&mut g, 1, GOLEM);
    wall.set_stats(0, 100);
    g.players[1].board = vec![wall];
    let mut c = combat_ctx(&mut g);
    let e = c.boards[0][0].eid;
    taverngym::combat::attack_now(&mut c, 0, e);
    drop(c);
    let hand = &g.players[0].hand;
    assert_eq!(hand.len(), 1);
    assert!(
        db().get(hand[0].item.card())
            .races
            .intersects(Races::DRAGON)
    );
}

#[test]
fn timewarped_summoner_turns_the_tavern_into_one_type() {
    let mut g = game(62);
    let race = Races::ALL
        .iter()
        .find(|r| g.lobby_races.intersects(*r))
        .unwrap();
    let typed = g
        .universe
        .iter()
        .copied()
        .find(|c| db().get(*c).races == race)
        .unwrap();
    let id = db().get(typed).id.clone();
    set_board(&mut g, 0, &[&id]);
    let tiers = |g: &Game| -> Vec<u8> {
        let minions = g.players[0].shop.iter().filter_map(|s| s.item.as_minion());
        minions.map(|m| m.tier).collect()
    };
    let before = tiers(&g);
    assert!(!before.is_empty());
    give(&mut g, 0, "BG34_Giant_324t");
    cast_on(&mut g, 0, 0);
    assert_eq!(tiers(&g), before);
    for s in g.players[0].shop.iter().filter_map(|s| s.item.as_minion()) {
        assert!(s.races.intersects(race));
    }
}

#[test]
fn timewarped_scroll_turns_at_once_and_every_turn() {
    use taverngym::content::timewarp;
    let mut g = game(63);
    g.players[0].hand.clear();
    g.with_recruit(0, |c| {
        timewarp::bought(c, 0, Item::spell(cid("BG34_Treasure_610")))
    });
    let two_cost = |g: &Game| {
        assert_eq!(g.players[0].hand.len(), 1);
        let h = &g.players[0].hand[0];
        let d = db().get(h.item.card());
        assert!(d.pools.timewarp && d.tier == 3 && d.cost == 2, "{}", d.name);
        assert!(!timewarp::is_power(d));
        if let Some(m) = h.item.as_minion() {
            assert_eq!(m.eid, h.hid);
        }
        d.cid
    };
    let mut seen = vec![two_cost(&g)];
    for _ in 0..6 {
        g.with_recruit(0, |c| taverngym::content::hand_start_of_turn(c, 0));
        seen.push(two_cost(&g));
    }
    seen.dedup();
    assert!(seen.len() > 3, "{seen:?}");
}

#[test]
fn the_second_timewarp_choice_shows_what_is_still_affordable() {
    let mut g = game(64);
    g.with_recruit(0, |c| taverngym::content::timewarp::open(c, 0, true));
    let cheap = |g: &Game| match g.players[0].pending.last() {
        Some(Pending::Timewarp {
            options, chronum, ..
        }) => Some((options.clone(), *chronum)),
        _ => None,
    };
    let (options, chronum) = cheap(&g).unwrap();
    assert_eq!((options.len(), chronum), (5, 2));
    // A minion costing 1: it opens no choice of its own.
    let i = options
        .iter()
        .position(|o| o.1 == 1 && o.0.as_minion().is_some())
        .unwrap();
    g.apply(0, Action::Choose(i)).unwrap();
    let (rest, chronum) = cheap(&g).unwrap();
    assert_eq!((rest.len(), chronum), (2, 1));
    assert!(rest.iter().all(|o| o.1 == 1));
}

#[test]
fn goldrinns_blessing_adds_the_tavern_spell_bonus() {
    let mut g = game(40);
    g.players[0].stats.spell_atk = 4;
    g.players[0].stats.spell_hp = 2;
    set_board(&mut g, 0, &[ALLEYCAT, GOLEM]);
    give(&mut g, 0, "DBF_136104");
    play_last(&mut g, 0);
    assert_eq!(stats(&g, 0), [(7, 5), (5, 5)]);
}

#[test]
fn drakkari_enchanter_doubles_the_end_of_turn_effects_the_engineers_trigger() {
    // Twilight Traverser: "At the end of your turn, get a random Chromadrake."
    for (engineer, target) in [("DBF_136407", false), ("BG31_301", true)] {
        for (enchanter, n) in [(None, 1), (Some("BG26_ICC_901"), 2)] {
            let mut g = game(41);
            let mut ids = vec![engineer, "DBF_134535"];
            ids.extend(enchanter);
            set_board(&mut g, 0, &ids);
            g.players[0].hand.clear();
            let t = target.then(|| eid(&g, 0, 1));
            activate(&mut g, 0, 0, t);
            assert_eq!(g.players[0].hand.len(), n, "{engineer} {enchanter:?}");
        }
    }
}

#[test]
fn echoing_roar_and_dragonstorm_keep_the_spell_bonus_of_their_cast() {
    // Twilight Traverser is a Dragon.
    for (spell, n) in [("BG28_814", 3), ("DBF_136015", 2)] {
        let mut g = game(42);
        set_board(&mut g, 0, &["DBF_134535"]);
        let (a, h) = stats(&g, 0)[0];
        g.players[0].stats.spell_atk = 4;
        g.players[0].stats.spell_hp = 1;
        give(&mut g, 0, spell);
        if n == 3 {
            cast_on(&mut g, 0, 0);
        } else {
            play_last(&mut g, 0);
        }
        // A later bonus does not change it.
        g.players[0].stats.spell_atk = 9;
        g.apply(0, Action::EndTurn).unwrap();
        assert_eq!(stats(&g, 0)[0], (a + n + 4, h + n + 1), "{spell}");
    }
}

#[test]
fn reflector_casts_the_spell_on_the_minion_left_of_the_target() {
    // Tavern Dish Banana: +2/+2. As in the replays, wherever the Reflector stands.
    let mut g = game(43);
    set_board(&mut g, 0, &[GOLEM, GOLEM, GOLEM, "DBF_135970"]);
    let before = stats(&g, 0);
    give(&mut g, 0, "BG28_897");
    cast_on(&mut g, 0, 2);
    let got: Vec<i32> = (0..4).map(|i| stats(&g, 0)[i].0 - before[i].0).collect();
    assert_eq!(got, [0, 2, 2, 0]);
    // The left-most minion has none on its left.
    give(&mut g, 0, "BG28_897");
    cast_on(&mut g, 0, 0);
    assert_eq!(stats(&g, 0)[0].0 - before[0].0, 2);
    assert_eq!(stats(&g, 0)[3], before[3]);
}

#[test]
fn reflectors_do_not_answer_each_other() {
    // Two Golden Reflectors and a Golden Balinda (your casts happen three times) once doubled
    // each other's casts without end.
    let mut g = game(44);
    set_board(
        &mut g,
        0,
        &["DBF_135971", "DBF_135971", GOLEM, "BG35_883_G"],
    );
    let before = stats(&g, 0);
    give(&mut g, 0, "BG28_897");
    cast_on(&mut g, 0, 2);
    let got: Vec<i32> = (0..4).map(|i| stats(&g, 0)[i].0 - before[i].0).collect();
    // Each of the three casts is reflected twice by each Reflector.
    assert_eq!(got, [0, 3 * 2 * 2 * 2, 3 * 2, 0]);
}
