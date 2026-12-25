"""tools/hsbg_notes.py offline: the 37.2.2 overlay built from the committed patch-notes snapshot."""

import gzip
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hn = load("hsbg_notes")
gen = load("gen_carddb")
PATCH = "37.2.2"


def base_table():
    path = hn.SNAPS / f"cards_{hn.BASES[PATCH]}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def built():
    snap = json.loads((hn.SNAPS / f"hsbg_{PATCH}.json").read_text(encoding="utf-8"))
    b = hn.Build(base_table(), snap)
    b.patch = PATCH
    return b, b.build()


def test_the_committed_overlay_is_what_the_snapshot_builds():
    _, o = built()
    assert o == json.loads((hn.OVERLAYS / f"{PATCH}.json").read_text(encoding="utf-8"))


def test_the_overlays_turn_the_37_2_table_into_the_committed_one(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps(base_table(), ensure_ascii=False), encoding="utf-8")
    text = gen.generate(["--base", str(base),
                         "--overlay", str(hn.OVERLAYS / f"{PATCH}.json"),
                         "--overlay", str(hn.OVERLAYS / f"{PATCH}.manual.json"),
                         "--overlay", str(hn.OVERLAYS / f"{PATCH}.timewarp.json")])
    assert text == (ROOT / "crates" / "taverngym" / "data" / "cards.json").read_text(encoding="utf-8")
    cards = {c["id"]: c for c in json.loads(text)["cards"]}
    # Stats, Tier, Golden stats, a derived Golden text and a hand-written one.
    ooze, ooze_g = cards["DBF_136344"], cards["DBF_136345"]
    assert (ooze["tier"], ooze["atk"], ooze["hp"]) == (4, 4, 6)
    assert (ooze_g["tier"], ooze_g["atk"], ooze_g["hp"]) == (4, 8, 12)
    assert cards["BG36_109_G"]["text"].endswith("+10/+10.")
    assert "triple its stats" in cards["BG34_950_G"]["text"] and "+30/+30" in cards["BG34_950_G"]["text"]
    # Keywords follow the notes: Sea Glass loses Divine Shield, Dauntless Adventurer its
    # Battlecry (an Activate, which the table doesn't list).
    assert "DIVINE_SHIELD" not in cards["BG34_Giant_110"]["keywords"]
    assert "BATTLECRY" not in cards["DBF_134581"]["keywords"]
    assert "DIVINE_SHIELD" in cards["DBF_135013"]["keywords"]
    # Returning minions and hero Armor.
    assert "minion" in cards["BG35_881"]["pools"] and "minion" in cards["BG36_181"]["pools"]
    assert cards["TB_BaconShop_HERO_29"]["armor"] == 10


def test_every_golden_the_tool_cannot_derive_is_written_by_hand():
    b, _ = built()
    manual = json.loads((hn.OVERLAYS / f"{PATCH}.manual.json").read_text(encoding="utf-8"))
    assert set(b.review) == set(manual["cards"])


def test_golden_texts_keep_the_old_relation():
    assert hn.golden_text("Give your Pirates +4/+4.", "Give your Pirates +8/+8.",
                          "Give your Pirates +5/+5.") == "Give your Pirates +10/+10."
    # A number the Golden form keeps (an Avenge count) stays the normal one's.
    assert hn.golden_text("Avenge (4): Gain +1/+2.", "Avenge (4): Gain +2/+4.",
                          "Avenge (3): Gain +2/+1.") == "Avenge (3): Gain +4/+2."
    # Other words: not derived.
    assert hn.golden_text("Get a Bounty.", "Get two Bounties.", "Get 2 Bounties.") is None
    assert hn.renumber_zh("获得+4/+4", "gain +4/+4", "gain +5/+5") == "获得+5/+5"
    assert hn.renumber_zh("获得+4/+4", "gain +4/+4", "gain +5/+5 twice") is None


def test_the_page_shape():
    page = (
        "<h2>x</h2><section><h2>Returning Cards (1)</h2><ul>"
        "<li><strong><a>Air Baller</a></strong> — Tier 4 (Elemental) — 6/6<p>When you sell this, "
        "give your minions +2/+2.</p></li></ul></section>"
        "<section><h2>Changed Minions (1)</h2><ul><li><strong><a>Sickly Ooze</a></strong> — Tier 4 "
        "(Aberration) — 4/6<ul><li><em>Tier</em>: 3 → 4</li><li><em>Text</em>: a → b</li></ul></li>"
        "</ul></section>"
        "<section><h2>Bug Fixes (1)</h2><ul><li>Something now works.</li></ul></section>"
    )
    s = hn.parse(page)
    assert s["Returning Cards"] == [{"name": "Air Baller", "head": "Tier 4 (Elemental) — 6/6",
                                     "changes": [], "text": "When you sell this, give your minions +2/+2."}]
    assert s["Changed Minions"][0]["changes"] == [["Tier", "3", "4"], ["Text", "a", "b"]]
    assert s["Bug Fixes"] == [{"note": "Something now works."}]
