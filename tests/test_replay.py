"""Decisions from HSReplay XML (`taverngym.replay`) and snapshots (`Game.from_snapshot`)."""

import json

import numpy as np
import pytest

import taverngym
from taverngym import replay


def ent(eid, card, **kv):
    body = "".join(f'<Tag tag="{t}" value="{v}" />' for t, v in kv.items())
    return f'<FullEntity id="{eid}" cardID="{card}">{body}</FullEntity>'


def change(e, tag, value):
    return f'<TagChange entity="{e}" tag="{tag}" value="{value}" />'


R = replay


def tiny_replay():
    """A recruit turn: buy the second Tavern minion, play it, end the turn."""
    player = lambda eid, pid, main, extra: (
        f'<Player id="{eid}" playerID="{pid}" isMainPlayer="{main}">'
        + "".join(f'<Tag tag="{k}" value="{v}" />' for k, v in extra.items()) + "</Player>")
    head = (player(2, 1, "true", {R.CONTROLLER: 1, R.HERO_ENTITY: 10, R.RESOURCES: 3,
                                  R.RESOURCES_USED: 0, R.TURN: 1})
            + player(3, 9, "false", {R.CONTROLLER: 9}))
    ents = (
        ent(10, "TB_BaconShop_HERO_01", **{str(R.CONTROLLER): 1, str(R.ZONE): 1,
                                           str(R.CARDTYPE): R.T_HERO, str(R.HEALTH): 30})
        + ent(20, "BG20_100", **{str(R.CONTROLLER): 9, str(R.ZONE): 1, str(R.CARDTYPE): R.T_MINION,
                                 str(R.ZONE_POSITION): 1, str(R.ATK): 2, str(R.HEALTH): 1})
        + ent(21, "BG25_001", **{str(R.CONTROLLER): 9, str(R.ZONE): 1, str(R.CARDTYPE): R.T_MINION,
                                 str(R.ZONE_POSITION): 2, str(R.ATK): 2, str(R.HEALTH): 1})
        + ent(25, "TB_BaconShopTechUp02_Button", **{str(R.CONTROLLER): 1, str(R.ZONE): 1,
                                                    str(R.CARDTYPE): 10, str(R.COST): 5})
        + ent(30, "TB_BaconShop_DragBuy", **{str(R.CONTROLLER): 1, str(R.ZONE): 6,
                                             str(R.CARDTYPE): 5})
    )
    opts = '<Options id="{}"><Option index="0" type="2" entity="0" error="-1" /></Options>'
    log = (
        opts.format(1)
        + '<Block entity="30" type="7" target="21">'
        + change(21, R.CONTROLLER, 1) + change(21, R.ZONE, R.Z_HAND)
        + change(21, R.ZONE_POSITION, 1) + change(2, R.RESOURCES_USED, 3) + "</Block>"
        + opts.format(2)
        + '<Block entity="21" type="7">' + change(21, R.ZONE, R.Z_PLAY)
        + change(21, R.ZONE_POSITION, 1) + "</Block>"
        + opts.format(3)
        + change(2, R.TURN, 2)
        + opts.format(4)
        + '<Block entity="21" type="5">'
        + ent(40, "BG20_100", **{str(R.CARDTYPE): R.T_MINION, str(R.ZONE): 6})
        + ent(41, "BG25_013", **{str(R.CARDTYPE): R.T_MINION, str(R.ZONE): 6})
        + '<Choices id="0" max="1" min="1" playerID="2" source="21" type="2">'
        + '<Choice entity="40" index="0" /><Choice entity="41" index="1" /></Choices>'
        + '<ChosenEntities entity="1" playerID="2" count="1"><Choice entity="41" index="0" />'
        + "</ChosenEntities></Block>"
        + change(10, R.LEADERBOARD_PLACE, 3)
    )
    xml = f'<HSReplay><Game buildNumber="258741">{head}{ents}{log}</Game></HSReplay>'
    return xml.encode()


def test_decisions_are_read_from_the_log():
    items = list(replay.decisions(tiny_replay()))
    assert items[-1] == {"placement": 3}
    got = [(a, why) for _, a, why, _ in items[:-1]]
    assert got == [(R.A_BUY + 1, "buy"), (R.A_PLAY + 0, "play_minion"), (R.A_END, "end_turn"),
                   (R.A_CHOOSE + 1, "choose_discover"), (None, "no_action")]
    discover = items[3][0]["pending"]
    assert discover["kind"] == "discover"
    assert [o["id"] for o in discover["options"]] == ["BG20_100", "BG25_013"]
    first = items[0][0]
    assert first["gold"] == 3 and first["health"] == 30 and first["tier"] == 1
    assert first["upgrade_cost"] == 5
    assert [c["id"] for c in first["shop"]] == ["BG20_100", "BG25_001"]
    assert items[1][0]["hand"][0]["id"] == "BG25_001" and items[1][0]["gold"] == 0


def test_extract_rebuilds_observations_with_legal_actions(tmp_path):
    p = tmp_path / "game.xml"
    p.write_bytes(tiny_replay())
    d = replay.extract([p], log=lambda *_: None)
    assert list(d["action"]) == [R.A_BUY + 1, R.A_PLAY + 0, R.A_END, R.A_CHOOSE + 1]
    assert d["features"].shape == (4, taverngym.OBS_FLOATS)
    assert d["cards"].shape == (4, taverngym.OBS_CARDS)
    # At the Discover only the options can be chosen.
    assert list(np.flatnonzero(d["mask"][3])) == [R.A_CHOOSE, R.A_CHOOSE + 1]
    assert all(d["mask"][i][a] for i, a in enumerate(d["action"]))
    assert set(d["placement"]) == {3}
    assert d["stats"]["skip_no_action"] == 1


def test_snapshot_game_shows_the_position():
    snap = {"turn": 4, "hero": "TB_BaconShop_HERO_01", "health": 21, "armor": 3, "tier": 3,
            "gold": 5, "board": [{"id": "BG25_013", "atk": 10, "hp": 12,
                                  "keywords": ["TAUNT"]}],
            "hand": [{"id": "BG20_100"}], "shop": [{"id": "BG25_001"}, {"id": "BG20_100"}]}
    g = taverngym.Game.from_snapshot(json.dumps(snap))
    mask = np.frombuffer(g.legal_mask(0), dtype=np.uint8).astype(bool)
    assert mask[R.A_SELL] and not mask[R.A_SELL + 1]
    assert mask[R.A_BUY] and mask[R.A_BUY + 1] and not mask[R.A_BUY + 2]
    assert mask[R.A_PLAY] and mask[R.A_PLAY + 1] and not mask[R.A_PLAY + 2]
    f, c = g.observe(0)
    assert len(f) == 4 * taverngym.OBS_FLOATS and len(c) == 4 * taverngym.OBS_CARDS


def test_snapshot_hero_choice_and_target_ids():
    heroes = ["TB_BaconShop_HERO_01", "TB_BaconShop_HERO_02"]
    g = taverngym.Game.from_snapshot(json.dumps(
        {"turn": 0, "health": 30, "tier": 1, "gold": 0,
         "pending": {"kind": "hero", "options": [{"id": h} for h in heroes]}}))
    me = json.loads(g.view(0))["me"]
    assert me["pending"]["kind"] == "hero"
    assert [o["id"] for o in me["pending"]["options"]] == heroes
    g = taverngym.Game.from_snapshot(json.dumps(
        {"turn": 2, "health": 30, "tier": 1, "gold": 3,
         "board": [{"id": "BG25_013", "entity": 55}]}))
    board = json.loads(g.view(0))["me"]["board"]
    assert board[0]["eid"] == replay.ENTITY_OFFSET + 55


def test_this_game_bonuses_are_read_from_the_log():
    st = replay._State()
    st.main_player = (2, 7)
    st.tags[2] = {R.GEM_ATK: 3, R.GEM_HP: 1, R.SPELL_ATK: 2, R.SPELL_HP: 5}
    # A buff enchantment on the player counts; one on another player does not.
    for e, owner in ((50, 2), (51, 3)):
        st.card[e] = "BG_ShopBuff"
        st.tags[e] = {R.ATTACHED: owner, R.ZONE: R.Z_PLAY, R.SCRIPT_DATA: 4,
                      R.SCRIPT_DATA_2: 6}
    st.card[52] = "BG35_150pe"
    st.tags[52] = {R.ATTACHED: 2, R.ZONE: R.Z_PLAY, 2: 3, 3: 1, 2889: 0}
    s = st.snapshot()
    assert s["fodder"] == [3, 1, 0]
    assert (s["gem_atk"], s["gem_hp"], s["spell_atk"], s["spell_hp"]) == (3, 1, 2, 5)
    assert (s["tavern_atk"], s["tavern_hp"]) == (4, 6)


def test_snapshot_bonuses_apply_to_the_next_action():
    def after(action, **extra):
        snap = {"turn": 8, "health": 30, "tier": 4, "gold": 5,
                "board": [{"id": "BG25_013", "atk": 10, "hp": 12, "entity": 55}],
                "hand": [{"id": "BG20_GEM"}], **extra}
        g = taverngym.Game.from_snapshot(json.dumps(snap), 1)
        g.step(0, action)
        if action != R.A_REFRESH:
            g.step(0, R.A_CHOOSE)
        return json.loads(g.view(0))["me"]

    m = after(R.A_PLAY, gem_atk=3, gem_hp=1)["board"][0]
    assert (m["atk"], m["hp"]) == (10 + 1 + 3, 12 + 1 + 1)

    def total(me):
        return sum(c["atk"] for c in me["shop"] if c.get("atk") is not None)

    plain, buffed = after(R.A_REFRESH), after(R.A_REFRESH, tavern_atk=4, tavern_hp=6)
    n = sum(bool(c.get("hp")) for c in plain["shop"])  # minions; a spell has no Health
    assert n and total(buffed) == total(plain) + 4 * n


def test_waiting_fodders_feed_a_demon_at_the_next_refresh():
    demon = next(c["id"] for c in json.loads(taverngym.catalog_json())
                 if c["kind"] == "minion" and c["races"] == ["DEMON"] and not c["text"])
    snap = {"turn": 8, "health": 30, "tier": 4, "gold": 5, "fodder": [2, 1],
            "tavern_atk": 4, "tavern_hp": 6, "board": [{"id": demon, "atk": 5, "hp": 5}]}
    g = taverngym.Game.from_snapshot(json.dumps(snap), 1)
    got = []
    for _ in range(3):
        g.step(0, R.A_REFRESH)
        m = json.loads(g.view(0))["me"]["board"][0]
        got.append((m["atk"], m["hp"]))
    # A Fodder is a 2/2 with the bonuses of the minions in the Tavern.
    assert got == [(5 + 2 * 6, 5 + 2 * 8), (5 + 3 * 6, 5 + 3 * 8), (5 + 3 * 6, 5 + 3 * 8)]


def test_snapshot_countdowns_go_on_where_the_replay_was():
    snap = {"turn": 8, "health": 30, "tier": 4, "gold": 5,
            "board": [{"id": "DBF_134587", "value": 2}, {"id": "BG25_013", "value": 2}]}
    board = json.loads(taverngym.Game.from_snapshot(json.dumps(snap)).view(0))["me"]["board"]
    # "After you spend 5 Gold, ... (5 left!)"; a card without a countdown ignores the value.
    assert [m["counter"] for m in board] == [3, 0]


def test_a_triple_reward_keeps_its_tier():
    tiers = {c["id"]: c["tier"] for c in json.loads(taverngym.catalog_json())}
    snap = {"turn": 9, "health": 30, "tier": 5, "gold": 0,
            "hand": [{"id": "TB_BaconShop_Triples_01", "value": 6}]}
    g = taverngym.Game.from_snapshot(json.dumps(snap))
    g.step(0, R.A_PLAY)
    offer = json.loads(g.view(0))["me"]["pending"]
    assert offer["kind"] == "discover"
    assert {tiers[o["id"]] for o in offer["options"]} == {6}


def test_unknown_cards_are_refused():
    with pytest.raises(ValueError, match="unknown card"):
        taverngym.Game.from_snapshot(json.dumps(
            {"turn": 1, "health": 30, "tier": 1, "gold": 3, "hand": [{"id": "NOPE_1"}]}))


def test_new_cards_are_aliased():
    aliased = replay.card_id("BG37_871")
    assert aliased != "BG37_871"
    assert replay.card_id("BG36_305") == "HSBG_GrowingOoze"  # a token the card API leaves out
    taverngym.Game.from_snapshot(json.dumps(
        {"turn": 1, "health": 30, "tier": 1, "gold": 3, "hand": [{"id": aliased}]}))


def test_snapshot_upgrade_price_decides_whether_upgrading_is_legal():
    snap = {"turn": 2, "health": 30, "tier": 1, "gold": 4}
    legal = [taverngym.Game.from_snapshot(json.dumps({**snap, "upgrade_cost": c})).legal_mask(0)
             for c in (4, 5)]
    assert [bool(m[R.A_UPGRADE]) for m in legal] == [True, False]


def test_extract_varies_the_lobby_the_replay_does_not_give(tmp_path):
    """The other heroes come from the template game: the same ones in every decision would be
    a constant input that a trained model stumbles over in real lobbies."""
    p = tmp_path / "game.xml"
    p.write_bytes(tiny_replay())
    d = replay.extract([p], log=lambda *_: None)
    n_opp, n_board = 7, 7
    heroes = d["cards"][:, -(n_opp + n_opp * n_board):-(n_opp * n_board)]
    assert (heroes > 0).all()
    assert len({tuple(h) for h in heroes}) == len(heroes)


def fight_replay():
    """Turn 1, a combat against player 2 (lost, 3 damage), and turn 2."""
    tags = lambda **kv: {str(getattr(R, k)): v for k, v in kv.items()}
    hero = lambda eid, card, pid, ctrl, zone, **kv: ent(eid, card, **tags(
        PLAYER_ID=pid, CONTROLLER=ctrl, ZONE=zone, CARDTYPE=R.T_HERO, HEALTH=30, **kv))
    opts = '<Options id="1"><Option index="0" type="2" entity="0" error="-1" /></Options>'
    log = (
        '<GameEntity id="1"></GameEntity>'
        f'<Player id="2" playerID="1" isMainPlayer="true"><Tag tag="{R.CONTROLLER}" value="1" />'
        f'<Tag tag="{R.HERO_ENTITY}" value="10" /><Tag tag="{R.TURN}" value="1" />'
        f'<Tag tag="{R.NEXT_OPPONENT}" value="2" /></Player>'
        '<Player id="3" playerID="9" isMainPlayer="false"></Player>'
        + hero(10, "TB_BaconShop_HERO_01", 1, 1, R.Z_PLAY, LEADERBOARD_PLACE=1)
        + hero(11, "TB_BaconShop_HERO_02_SKIN_A", 2, 9, R.Z_SETASIDE, LEADERBOARD_PLACE=2,
               ARMOR=5, TECH_LEVEL=2)
        + hero(12, "TB_BaconShop_HERO_08", 3, 9, R.Z_SETASIDE, LEADERBOARD_PLACE=8, DAMAGE=31)
        + opts
        + change(1, R.BOARD_VISUAL_STATE, 2)
        + hero(20, "TB_BaconShop_HERO_02_SKIN_A", 2, 9, R.Z_PLAY)
        + ent(21, "BG25_001", **tags(CONTROLLER=9, ZONE=R.Z_PLAY, CARDTYPE=R.T_MINION,
                                     ZONE_POSITION=1, ATK=4, HEALTH=6))
        + change(1, R.COMBAT_SETUP, 0)
        + change(21, R.ATK, 9)  # during the combat: not what it was brought with
        + change(10, R.DAMAGE, 3)
        + change(1, R.BOARD_VISUAL_STATE, 1)
        + change(21, R.ZONE, 5) + change(20, R.ZONE, 5)
        + change(2, R.TURN, 2) + change(2, R.NEXT_OPPONENT, 3)
        + opts
    )
    return f"<HSReplay><Game>{log}</Game></HSReplay>".encode()


def test_opponents_and_the_last_combat_are_read_from_the_log():
    before, after = [i[0] for i in list(replay.decisions(fight_replay()))[:-1]]
    a, b = before["opponents"]
    assert (a["hero"], a["health"], a["armor"], a["tier"]) == ("TB_BaconShop_HERO_02", 30, 5, 2)
    assert a["next"] and not a["last"] and a["board"] == [] and a["seen_turn"] == 0
    assert not b["alive"] and b["placement"] == 8 and a["placement"] == 0
    assert not before["won_last"] and not before["lost_last"]
    a, b = after["opponents"]
    assert a["last"] and not a["next"] and b["next"] and a["seen_turn"] == 1
    assert [(c["id"], c["atk"], c["hp"]) for c in a["board"]] == [("BG25_001", 4, 6)]
    assert after["lost_last"] and not after["won_last"]


def test_lobby_tribes_are_the_ones_the_tavern_offers():
    pool = {}
    for c in json.loads(taverngym.catalog_json()):
        if c["kind"] == "minion" and c["in_pool"] and len(c["races"]) == 1 and c["tier"] < 7:
            pool.setdefault(c["races"][0], c["id"])
    want = ["BEAST", "DEMON", "MURLOC", "PIRATE", "UNDEAD"]
    offers = [t for t in want for _ in range(3)] + ["DRAGON"]  # one from a rare effect
    snaps = [{"shop": [{"entity": i, "id": pool[t]}]} for i, t in enumerate(offers)]
    assert replay.lobby_tribes(snaps * 2) == want
    g = taverngym.Game(3, json.dumps({"lobby_types": want}))
    i = taverngym.OBS_FLOATS  # the lobby's tribes are visible in the observation
    f = np.frombuffer(g.observe(0)[0], dtype="<f4")
    assert len(f) == i and f[42:53].sum() == 5


def test_a_replay_becomes_a_recorded_opponent(tmp_path):
    rec = replay.recording(list(replay.decisions(tiny_replay())), "game1")
    assert (rec["name"], rec["placement"], rec["hero"]) == ("game1", 3, "TB_BaconShop_HERO_01")
    # Turn 1 ends with the minion that was bought and played.
    assert [t["turn"] for t in rec["turns"]] == [1, 2]
    assert [c["id"] for c in rec["turns"][0]["board"]] == ["BG25_001"]

    # Positions to start from: the first free decision of a turn, with its Tavern.
    assert rec["starts"] == []
    items = list(replay.decisions(tiny_replay()))
    starts = replay.recording(items, start_turns=[1])["starts"]
    assert [(s["turn"], len(s["board"]), len(s["shop"])) for s in starts] == [(1, 0, 2)]

    names = [f"g{i}" for i in range(20)]
    for n in names:
        (tmp_path / f"{n}.xml").write_bytes(tiny_replay())
    out = tmp_path / "boards.json"
    assert replay.main(["boards", str(tmp_path), str(out)]) == 0
    data = json.loads(out.read_text())
    assert {r["name"] for r in data["eval"]} == {n for n in names if replay.held_out(n)}
    assert len(data["eval"]) + len(data["train"]) == 20 and data["eval"] and data["train"]
    env = taverngym.BatchEnv(1, seed=0)
    assert env.set_recordings(data["train"]) == len(data["train"])


def test_recordings_are_sorted_weakest_first(tmp_path):
    paths = []
    for place in (1, 8, 3):
        xml = tiny_replay().decode().replace(f'tag="{R.LEADERBOARD_PLACE}" value="3"',
                                             f'tag="{R.LEADERBOARD_PLACE}" value="{place}"')
        paths.append(tmp_path / f"p{place}.xml")
        paths[-1].write_text(xml)
    (tmp_path / "bad.xml").write_text("<HSReplay>")
    recs = replay.recordings([*paths, tmp_path / "bad.xml"], log=lambda *_: None)
    assert [r["placement"] for r in recs] == [8, 3, 1]


def test_a_timewarp_visit_is_read_with_its_chronum():
    offer = [(40, "BG34_Giant_302", 2), (41, "BG34_Treasure_300", 1), (42, "BG34_Giant_009", 1)]

    def visit(entities, pick):
        return ('<Choices id="0" max="1" min="1" playerID="2" source="39" type="2">'
                + "".join(f'<Choice entity="{e}" index="0" />' for e in entities) + "</Choices>"
                + f'<ChosenEntities id="0" playerID="2"><Choice entity="{pick}" index="0" />'
                + "</ChosenEntities>")

    cards = ent(39, "BG34_BlackMarket", **{str(R.ZONE): 1, str(R.CONTROLLER): 1}) + "".join(
        ent(e, c, **{str(R.ZONE): 6, str(R.CONTROLLER): 1, str(R.COST): cost}) for e, c, cost in offer)
    log = (cards + change(2, R.TURN, 6) + visit([40, 41, 42], 41) + visit([42], 42)
           + change(2, R.TURN, 9) + visit([40, 41, 42], 40))
    xml = tiny_replay().decode().replace("</Game>", log + "</Game>").encode()
    got = [(s["pending"]["chronum"], s["pending"]["costs"], a) for s, a, why, _ in
           list(replay.decisions(xml))[:-1] if why == "choose_timewarp"]
    # Investment (1 Chronum) leaves 1 for the second card and gives 3 at the next visit.
    c = R.A_CHOOSE
    assert got == [(2, [2, 1, 1], c + 1), (1, [1], c), (3, [2, 1, 1], c)]

    snap = {"turn": 6, "health": 30, "tier": 3, "gold": 5, "pending": {
        "kind": "timewarp", "chronum": 1, "costs": [2, 1],
        "options": [{"id": "BG34_Giant_302"}, {"id": "BG34_Giant_009"}]}}
    g = taverngym.Game.from_snapshot(json.dumps(snap))
    assert json.loads(g.view(0))["me"]["pending"]["kind"] == "timewarp"
    mask = g.legal_mask(0)
    assert not mask[c] and mask[c + 1]


def test_discard_improvements_go_on_where_the_replay_was():
    def discarded(ooze, **extra):
        """What Abyssal Envoy's discard of a Growing Ooze gives a minion."""
        envoy = next(c["id"] for c in json.loads(taverngym.catalog_json())
                     if c["name"] == "Abyssal Envoy" and not c["normal_id"])
        snap = {"turn": 10, "health": 30, "tier": 5, "gold": 5, **extra,
                "board": [{"id": envoy, "atk": 1, "hp": 1}],
                "hand": [{"id": "HSBG_GrowingOoze", **ooze}]}
        g = taverngym.Game.from_snapshot(json.dumps(snap), 1)
        g.step(0, R.A_ACTIVATE)
        if json.loads(g.view(0))["me"].get("pending"):
            g.step(0, R.A_CHOOSE)
        m = json.loads(g.view(0))["me"]["board"][0]
        return m["atk"] - 1, m["hp"] - 1

    assert discarded({}) == (2, 1)
    assert discarded({"value": 24}) == (24, 12)
    assert discarded({}, growing_ooze=30) == (30, 15)


def test_discard_improvements_are_read_from_the_log():
    st = replay._State()
    st.main_player = (2, 7)
    st.tags[2] = {}
    # An Ooze gone to the graveyard counts, another player's does not; a Golden Tormentor
    # shows twice the number.
    for e, card, pid, v in ((50, "HSBG_GrowingOoze", 7, 24), (51, "HSBG_GrowingOoze", 8, 40),
                            (52, "DBF_134610", 7, 60)):
        st.card[e] = card
        st.tags[e] = {R.CONTROLLER: pid, R.SCRIPT_DATA: v}
    s = st.snapshot()
    assert (s["growing_ooze"], s["tormentor"]) == (24, 30)


def test_spell_effects_on_a_minion_are_read_and_loaded():
    st = replay._State()
    st.main_player = (2, 7)
    st.tags[2] = {}
    st.card[60], st.tags[60] = "BG28_814e", {R.ATTACHED: 55, R.ZONE: R.Z_PLAY, R.SCRIPT_DATA: 8,
                                             R.SCRIPT_DATA_2: 5}
    effects = st.spell_effects()
    assert effects == {55: [{"id": "BG28_814", "atk": 8, "hp": 5}]}
    snap = {"turn": 8, "health": 30, "tier": 4, "gold": 5, "board": [
        {"id": "BG31_301", "atk": 5, "hp": 6},
        {"id": "BG25_013", "atk": 10, "hp": 12, "attached": effects[55]}]}
    g = taverngym.Game.from_snapshot(json.dumps(snap), 1)
    g.step(0, R.A_ACTIVATE)  # Efficient Engineer triggers its end of turn effect
    if json.loads(g.view(0))["me"].get("pending"):
        g.step(0, R.A_CHOOSE)
    m = json.loads(g.view(0))["me"]["board"][1]
    assert (m["atk"], m["hp"]) == (18, 17)


def test_resilient_is_read_from_the_log():
    st = replay._State()
    st.card[70], st.tags[70] = "BG25_013", {R.CARDTYPE: R.T_MINION, 4983: 1, 190: 1}
    assert set(st.snap_card(70)["keywords"]) == {"TAUNT", "RESILIENT"}
