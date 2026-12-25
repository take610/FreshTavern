"""A patch overlay from the hsbg.cards patch notes, for balance patches the card library lags.

The official card library (tools/blizzard_cards.py) still listed the 37.2 values a week after
37.2.2 went live. hsbg.cards lists every change of a patch as "field: old -> new" (Tier,
Attack, Health, Cost, Text, Keywords, Armor), and the full text of returning cards. This tool
turns that page into an overlay for tools/gen_carddb.py:

    python tools/hsbg_notes.py fetch 37.2.2     # write tools/snapshots/hsbg_37.2.2.json
    python tools/hsbg_notes.py overlay 37.2.2   # write tools/overlays/37.2.2.json
    python tools/gen_carddb.py --base crates/taverngym/data/cards.json \\
        --overlay tools/overlays/37.2.2.json --overlay tools/overlays/37.2.2.manual.json \\
        --overlay tools/overlays/37.2.2.timewarp.json

`overlay` is offline. It matches cards by name against the previous patch's table
(`tools/snapshots/cards_<base>.json.gz`) and checks every "old" value against it: a mismatch
stops the build. The notes list normal forms only. A Golden form gets the change too:

- Attack and Health: double the new values when the Golden form had double the old ones.
- Text: each number of the new text keeps the old Golden-to-normal relation at its place
  (the same number, or double it). A text whose wording changed, or a number with another
  relation, is left alone and listed in the review file; tools/overlays/<patch>.manual.json
  holds the Golden texts written by hand.
- Chinese texts: the numbers are moved over when only numbers changed; otherwise the text is
  left empty rather than describing the old card.
"""

import argparse
import gzip
import html
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blizzard_cards import DIGITS_RE, OWN_KEYWORDS, own_keywords, skeleton  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SNAPS = ROOT / "tools" / "snapshots"
OVERLAYS = ROOT / "tools" / "overlays"
URL = "https://hsbg.cards/patch-notes/{}"
# Each patch: the patch whose committed table it is built against.
BASES = {"37.2.2": "37.2"}
TAG_RE = re.compile(r"<[^>]+>")
FIELDS = {"Tier": "tier", "Attack": "atk", "Health": "hp", "Cost": "cost", "Text": "text",
          "Keywords": "keywords", "Armor": "armor", "Duos Armor": "duos_armor"}
# Sections of the page, by heading without its count, to the table kinds they name.
SECTIONS = {
    "Returning Cards": ("minion", "tavern_spell"),
    "Changed Minions": ("minion",),
    "Changed Tavern Spells": ("tavern_spell",),
    "Hero Armor Changes": ("hero",),
    "Changed Minor Timewarp Cards": ("minion", "tavern_spell", "timewarp_spell"),
    "Changed Major Timewarp Cards": ("minion", "tavern_spell", "timewarp_spell"),
    "Bug Fixes": ("minion", "tavern_spell", "timewarp_spell"),
}
KEYWORD_NAMES = {"Taunt": "TAUNT", "Divine Shield": "DIVINE_SHIELD", "Windfury": "WINDFURY",
                 "Reborn": "REBORN", "Venomous": "VENOMOUS", "Stealth": "STEALTH",
                 "Resilient": "RESILIENT", "Magnetic": "MAGNETIC", "Battlecry": "BATTLECRY",
                 "Deathrattle": "DEATHRATTLE", "Avenge": "AVENGE", "Rally": "BACON_RALLY",
                 "Mission": "MISSION"}
# Keywords the table doesn't list (an Activate is the card's script).
UNLISTED = {"Activate"}


def plain(x):
    return re.sub(r"\s+", " ", html.unescape(TAG_RE.sub(" ", x))).strip()


# --------------------------------------------------------------------------------------- fetch

def parse(page):
    """The page's sections: heading -> list of items. A card item is {name, head, changes:
    [[field, old, new]], text}; an item without a card name is {note}."""
    page = page.replace("<!-- -->", "")
    page = page[page.find("<h2>"):]
    out = {}
    for head, body in re.findall(r"<section><h2>(.*?)</h2>(.*?)</section>", page, re.S):
        section = re.sub(r"\s*\(\d+\)$", "", plain(head))
        items = []
        # A card item: its name in <strong>, a header line, then its full text (<p>) or its
        # changes (<ul> of "<em>Field</em>: old → new"). Other <li>s are plain notes.
        card_re = re.compile(r"<li><strong>(.*?)</strong>((?:(?!<li>).)*?)"
                             r"(?:<ul>(.*?)</ul>)?</li>", re.S)
        for m in card_re.finditer(body):
            name, rest, ul = plain(m.group(1)), m.group(2), m.group(3) or ""
            changes = []
            for field, val in re.findall(r"<li><em>([^<]+)</em>\s*:(.*?)</li>", ul, re.S):
                val = plain(val)
                if " → " in val:
                    old, new = val.split(" → ", 1)
                    changes.append([plain(field), old.strip(), new.strip()])
            item = {"name": name, "head": plain(re.split(r"<p>", rest)[0]).lstrip("— ").strip(),
                    "changes": changes}
            p = re.search(r"<p>(.*?)</p>", rest, re.S)
            if p:
                item["text"] = plain(p.group(1))
            items.append(item)
        for note in re.findall(r"<li>((?:(?!<li>).)*?)</li>", card_re.sub("", body), re.S):
            if plain(note):
                items.append({"note": plain(note)})
        out[section] = items
    return out


def fetch(patch):
    url = URL.format(patch)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        sections = parse(r.read().decode("utf-8"))
    path = SNAPS / f"hsbg_{patch}.json"
    path.write_text(json.dumps({"meta": {"source": url, "fetched":
                                         datetime.now(timezone.utc).date().isoformat()},
                                "sections": sections}, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
    print(f"wrote {path}: " + ", ".join(f"{s} {len(v)}" for s, v in sections.items()))


# ------------------------------------------------------------------------------------- overlay

def golden_number(old_n, old_g, new_n):
    """A Golden form's number for the normal form's new one, from their old relation."""
    if old_g == old_n:
        return new_n
    if old_g == 2 * old_n:
        return 2 * new_n
    return None


def golden_text(old_text, old_golden, new_text):
    """The Golden text for the normal form's new text, or None when it can't be derived: the
    normal text kept its words and the Golden text has the normal one's words."""
    if skeleton(old_text) != skeleton(new_text) or skeleton(old_text) != skeleton(old_golden):
        return None
    on, og, nn = (list(map(int, DIGITS_RE.findall(t))) for t in (old_text, old_golden, new_text))
    if not (len(on) == len(og) == len(nn)):
        return None
    ng = [golden_number(a, b, c) for a, b, c in zip(on, og, nn)]
    if None in ng:
        return None
    it = iter(ng)
    return DIGITS_RE.sub(lambda _: str(next(it)), old_golden)


def renumber_zh(zh, old_en, new_en):
    """The Chinese text with the English text's new numbers (same words, numbers in the same
    order), or None."""
    on, nn = DIGITS_RE.findall(old_en), DIGITS_RE.findall(new_en)
    if not zh or skeleton(old_en) != skeleton(new_en) or len(on) != len(nn) \
            or DIGITS_RE.findall(zh) != on:
        return None
    it = iter(nn)
    return DIGITS_RE.sub(lambda _: next(it), zh)


def keyword_set(value):
    if value.lower() == "none":
        return set()
    return {KEYWORD_NAMES[k.strip()] for k in value.split(",") if k.strip() not in UNLISTED}


class Build:
    def __init__(self, table, snap):
        self.cards = table["cards"]
        self.by_id = {c["id"]: c for c in self.cards}
        self.snap = snap
        self.out = {}            # card id -> field changes
        self.pool_add = {}       # pool -> ids
        self.review = {}         # card id -> why it needs a hand-written value
        self.other_notes = {}    # section -> notes that are not card changes
        self.duos_armor = {}     # hero id -> new Duos armor (the table has no Duos armor)

    def find(self, name, kinds):
        cands = [c for c in self.cards if c["name"] == name and not c["normal"]
                 and c["kind"] in kinds]
        if len(cands) > 1:
            # Prefer a card in a pool, then one reachable in play.
            pooled = [c for c in cands if c["pools"]]
            cands = pooled or [c for c in cands if c.get("reachable")] or cands
        if len(cands) != 1:
            raise SystemExit(f"{name}: {len(cands)} table cards of kinds {kinds}")
        return cands[0]

    def put(self, cid, field, value):
        if self.by_id[cid].get(field) != value:
            self.out.setdefault(cid, {})[field] = value

    def change(self, card, field, old, new):
        f = FIELDS[field]
        gold = self.by_id.get(card["golden"]) if card["golden"] else None
        if f in ("tier", "atk", "hp", "cost", "armor", "duos_armor"):
            old, new = int(old), int(new)
            if f == "duos_armor":
                self.duos_armor[card["id"]] = new
                return
            if card[f] != old:
                raise SystemExit(f"{card['name']}: {field} is {card[f]} in the table, "
                                 f"{old} in the notes")
            self.put(card["id"], f, new)
            if gold:
                if f in ("atk", "hp"):
                    if gold[f] == 2 * old:
                        self.put(gold["id"], f, 2 * new)
                    else:
                        self.review.setdefault(gold["id"], []).append(f"Golden {f}")
                else:
                    self.put(gold["id"], f, new)
        elif f == "text":
            if norm(card["text"]) != norm(old):
                raise SystemExit(f"{card['name']}: text is {card['text']!r} in the table, "
                                 f"{old!r} in the notes")
            self.put(card["id"], "text", new)
            zh = renumber_zh(card["text_zh"], card["text"], new)
            self.put(card["id"], "text_zh", zh if zh is not None else "")
            self.own_keywords(card, new)
            if gold:
                g = golden_text(card["text"], gold["text"], new)
                if g is None:
                    self.review.setdefault(gold["id"], []).append("Golden text")
                else:
                    self.put(gold["id"], "text", g)
                    zh = renumber_zh(gold["text_zh"], gold["text"], g)
                    self.put(gold["id"], "text_zh", zh if zh is not None else "")
                self.own_keywords(gold, new)
        elif f == "keywords":
            add, remove = keyword_set(new) - keyword_set(old), keyword_set(old) - keyword_set(new)
            for c in (card, gold):
                if not c:
                    continue
                ch = self.out.setdefault(c["id"], {})
                if add - set(c["keywords"]):
                    ch["keywords_add"] = sorted(set(ch.get("keywords_add", [])) | add)
                if remove & set(c["keywords"]):
                    ch["keywords_remove"] = sorted(set(ch.get("keywords_remove", [])) | remove)

    def own_keywords(self, card, text):
        """A minion's own keywords follow its new text (Taunt, Divine Shield, Battlecry ...)."""
        if card["kind"] != "minion":
            return
        own, ours = own_keywords(text), set(card["keywords"])
        ch = self.out.setdefault(card["id"], {})
        if own - ours:
            ch["keywords_add"] = sorted(set(ch.get("keywords_add", [])) | (own - ours))
        gone = (ours & OWN_KEYWORDS) - own
        if gone:
            ch["keywords_remove"] = sorted(set(ch.get("keywords_remove", [])) | gone)

    def returning(self, card, item):
        if item.get("text") and norm(item["text"]) != norm(card["text"]):
            raise SystemExit(f"{card['name']}: returns with another text: {item['text']!r}")
        if card["kind"] == "minion":
            self.pool_add.setdefault("minion", []).append(card["id"])
        # A returning spell that no pool lists comes from a returning minion (Arcane
        # Absorption from Leyline Surfacer): nothing to add.

    def build(self):
        for section, items in self.snap["sections"].items():
            kinds = SECTIONS.get(section)
            for item in items:
                if "note" in item or kinds is None:
                    self.other_notes.setdefault(section, []).append(
                        item.get("note") or item.get("name"))
                    continue
                card = self.find(item["name"], kinds)
                if section == "Returning Cards":
                    self.returning(card, item)
                for field, old, new in item["changes"]:
                    self.change(card, field, old, new)
        self.out = {k: v for k, v in self.out.items() if v}
        return {
            "meta": {"server_patch": self.patch,
                     "overlay": f"tools/overlays/{self.patch}.json (tools/hsbg_notes.py, "
                                f"{self.snap['meta']['source']}, {self.snap['meta']['fetched']})"},
            "cards": self.out,
            "pools": {p: {"add": sorted(ids), "remove": []} for p, ids in self.pool_add.items()},
        }


def norm(text):
    return re.sub(r"[\s.,:;!()\-*@]+", "", text or "").lower()


def overlay(patch):
    snap = json.loads((SNAPS / f"hsbg_{patch}.json").read_text(encoding="utf-8"))
    base = SNAPS / f"cards_{BASES[patch]}.json.gz"
    b = Build(json.loads(gzip.decompress(base.read_bytes()).decode("utf-8")), snap)
    b.patch = patch
    o = b.build()
    path = OVERLAYS / f"{patch}.json"
    path.write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    review = {
        "golden_by_hand": {i: {"name": b.by_id[i]["name"], "fields": f, "text": b.by_id[i]["text"]}
                           for i, f in sorted(b.review.items())},
        "duos_armor": {i: {"name": b.by_id[i]["name"], "armor": a}
                       for i, a in sorted(b.duos_armor.items())},
        "notes": b.other_notes,
    }
    rpath = OVERLAYS / f"{patch}.review.json"
    rpath.write_text(json.dumps(review, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}: {len(o['cards'])} cards changed, "
          + ", ".join(f"{p} +{len(c['add'])}" for p, c in o["pools"].items())
          + f"; {len(b.review)} Golden forms to write by hand in {rpath.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["fetch", "overlay"])
    ap.add_argument("patch", choices=sorted(BASES))
    args = ap.parse_args()
    {"fetch": fetch, "overlay": overlay}[args.command](args.patch)


if __name__ == "__main__":
    main()
