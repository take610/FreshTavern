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
