"""tools/blizzard_cards.py offline: the 37.2 overlay built from the committed card library snapshot."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bz = load("blizzard_cards")
gen = load("gen_carddb")


def built():
    snap = json.loads(bz.SNAPSHOT.read_text(encoding="utf-8"))
    table = json.loads(bz.TABLE.read_text(encoding="utf-8"))
    ov = bz.Overlay(snap, table)
    return ov, ov.build()


def test_the_committed_overlay_is_what_the_snapshot_builds():
    _, o = built()
    assert o == json.loads(bz.OVERLAY.read_text(encoding="utf-8"))


def test_texts_with_left_out_numbers_are_held_back():
    assert bz.has_holes("Give a minion + /+ . Improves after you buy 4 cards. ( left!)")
    assert bz.has_holes("Dig for a Golden minion! ( (Dig, Digs) left.)")
    assert bz.has_holes("Rally: This plays 4 permanent Blood (Gem,Gems) on itself.")
    assert bz.has_holes("After the first time this is sold, Pass it. After the first time this is sold, Pass it.")
    assert not bz.has_holes("Deathrattle: Your Beasts have +5/+5 this game (wherever they are).")
    # Same text but for the values the library leaves out: not a change.
    assert bz.skeleton("Gain 2 Gold. (3 turns left!)") == bz.skeleton("Gain Gold. ( (turn, turns) left!)")
    ov, o = built()
    hp = "TB_BaconShop_HP_001"
    assert "text" not in o["cards"].get(hp, {})
    for cid, text in ov.review.items():
        assert bz.has_holes(text)
        assert "text" not in o["cards"].get(cid, {})


def test_only_minion_pools_take_adds_of_known_cards():
    ov, o = built()
    for pool, ch in o["pools"].items():
        if pool not in bz.TRUSTED_ADDS:
            assert ch["add"] == []
    held = {ov.by_id[i]["name"] for i in ov.held_adds["hero"]}
    assert {"Queen Azshara", "Lady Vashj"} <= held


def test_the_overlay_applies_to_the_table(tmp_path):
    _, o = built()
    db = json.loads(gen.generate(["--base", str(bz.TABLE), "--overlay", str(bz.OVERLAY)]))
    cards = {c["id"]: c for c in db["cards"]}
    new = [c for c in o["new_cards"]]
    assert new and all(c["id"] == f"DBF_{c['dbf']}" for c in new)
    for c in new:
        assert cards[c["id"]]["dbf"] == c["dbf"]
    # The library's minion pool is the table's minion pool.
    snap = json.loads(bz.SNAPSHOT.read_text(encoding="utf-8"))
    ov = bz.Overlay(snap, json.loads(bz.TABLE.read_text(encoding="utf-8")))
    want = {ov.cid(d) for d in ov.pools()["minion"]}
    assert {i for i, c in cards.items() if "minion" in c["pools"]} == want
    assert db["meta"]["server_patch"] == "37.2"
