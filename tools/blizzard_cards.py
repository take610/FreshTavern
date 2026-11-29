"""Battlegrounds card data from the official card library (hearthstone.blizzard.com).

The card library page (https://hearthstone.blizzard.com/<locale>/battlegrounds) loads its cards
from an unauthenticated JSON endpoint, `/<locale>/api/cards`. Before a patch reaches the client
data (HearthSim/hsdata), it already lists the new pool. This tool turns it into a patch overlay
for tools/gen_carddb.py:

    python tools/blizzard_cards.py fetch               # write tools/snapshots/blizzard.json
    python tools/blizzard_cards.py overlay             # write tools/overlays/37.2.json
    python tools/gen_carddb.py --base crates/taverngym/data/cards.json \\
        --overlay tools/overlays/37.2.json

`fetch` keeps only the fields the overlay uses, for every listed card and every card they point
to (Golden forms, Hero Powers, Buddies, tokens). `overlay` is offline: it compares the snapshot
with the committed table by database id (`dbf`) and writes stat, tier, cost and text changes,
pool membership, and `new_cards` for ids the table does not have.

The library has no card id strings ("BG34_123"). New cards get the provisional id `DBF_<dbf>`
until the client data with their real ids is available.
"""

import argparse
import collections
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "crates" / "taverngym" / "data" / "cards.json"
SNAPSHOT = ROOT / "tools" / "snapshots" / "blizzard.json"
OVERLAY = ROOT / "tools" / "overlays" / "37.2.json"
# Pools whose library list applies the rotation and bans: their adds are taken as they are.
TRUSTED_ADDS = {"minion", "tier7"}
REVIEW = ROOT / "tools" / "overlays" / "37.2.review.json"
HOST = "https://hearthstone.blizzard.com"
# Locale of the table's `name` / `text`, and of `name_zh` / `text_zh`.
LOCALES = {"en": ("en-us", "en_US"), "zh": ("zh-cn", "zh_CN")}
# Library card types listed for Battlegrounds (`bgCardType`).
LISTS = ["minion", "spell", "hero", "timewarp", "trinket"]
KEEP = ("id", "cardTypeId", "minionTypeId", "multiTypeIds", "spellSchoolId", "attack", "health",
        "armor", "manaCost", "name", "text", "keywordIds", "childIds", "parentId")
KEEP_BG = ("tier", "hero", "duosOnly", "solosOnly", "upgradeId", "heroPowerId", "companionId")

# Library minion type ids (page metadata `minionTypes`).
TYPES = {11: "UNDEAD", 14: "MURLOC", 15: "DEMON", 17: "MECHANICAL", 18: "ELEMENTAL", 20: "BEAST",
         23: "PIRATE", 24: "DRAGON", 26: "ALL", 43: "QUILBOAR", 92: "NAGA", 126: "ABERRATION"}
# Library keyword ids (page metadata `keywords`) to the table's keyword names. 442 and 443
# (Resilient, Mission) are on the 37.2 cards but not yet in the page metadata.
KEYWORDS = {1: "TAUNT", 3: "DIVINE_SHIELD", 6: "STEALTH", 8: "BATTLECRY", 11: "WINDFURY",
            12: "DEATHRATTLE", 17: "IMMUNE", 21: "DISCOVER", 66: "MAGNETIC", 78: "REBORN",
            198: "AVENGE", 261: "VENOMOUS", 360: "BACON_RALLY", 442: "RESILIENT", 443: "MISSION"}
NEW_KEYWORDS = {"RESILIENT", "MISSION"}
TAG_RE = re.compile(r"<[^>]+>")


# ------------------------------------------------------------------------------------ fetch

def get(locale, params):
    path, loc = LOCALES[locale]
    query = urllib.parse.urlencode({"locale": loc, "gameMode": "battlegrounds", **params})
    req = urllib.request.Request(f"{HOST}/{path}/api/cards?{query}",
                                 headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def trim(card):
    out = {k: card[k] for k in KEEP if k in card}
    bg = card.get("battlegrounds") or {}
    out["bg"] = {k: bg[k] for k in KEEP_BG if k in bg}
    return out


def refs(card):
    bg = card["bg"]
    ids = [bg.get(k) for k in ("upgradeId", "heroPowerId", "companionId")]
    return [i for i in ids + card.get("childIds", []) if i]


def fetch():
    cards = {loc: {} for loc in LOCALES}
    lists = {}
    for kind in LISTS:
        for loc in LOCALES:
            d = get(loc, {"bgCardType": kind, "pageSize": 1000})
            if d["pageCount"] != 1:
                sys.exit(f"{kind}: {d['cardCount']} cards on {d['pageCount']} pages")
            for c in d["cards"]:
                cards[loc][c["id"]] = trim(c)
            if loc == "en":
                lists[kind] = sorted(c["id"] for c in d["cards"])
    # Follow Golden forms, Hero Powers, Buddies and tokens.
    for _ in range(4):
        missing = sorted({i for c in cards["en"].values() for i in refs(c)} - set(cards["en"]))
        if not missing:
            break
        for loc in LOCALES:
            for k in range(0, len(missing), 50):
                d = get(loc, {"ids": ",".join(map(str, missing[k:k + 50])), "pageSize": 100})
                for c in d["cards"]:
                    cards[loc][c["id"]] = trim(c)
    snap = {
        "meta": {"source": f"{HOST}/<locale>/api/cards?gameMode=battlegrounds",
                 "fetched": datetime.now(timezone.utc).date().isoformat(), "locales": list(LOCALES)},
        "lists": lists,
        "cards": {str(i): {loc: cards[loc].get(i) for loc in LOCALES}
                  for i in sorted(cards["en"])},
    }
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snap, ensure_ascii=False, separators=(",", ":")) + "\n",
                        encoding="utf-8")
    print(f"wrote {SNAPSHOT}: {len(snap['cards'])} cards, "
          + ", ".join(f"{k} {len(v)}" for k, v in lists.items()))


# ---------------------------------------------------------------------------------- overlay

def clean(text):
    t = TAG_RE.sub("", text or "").replace("[x]", "").replace("\xa0", " ")
    t = t.replace("-\n", "- ").replace("\n", " ")
    return re.sub(r" {2,}", " ", t).strip()


def keywords_of(c, kind, text):
    kws = {KEYWORDS[k] for k in c.get("keywordIds", []) if k in KEYWORDS}
    if kind == "minion" and "Start of Combat:" in text:
        kws.add("START_OF_COMBAT")
    if kind == "minion" and ("At the end of your turn" in text or "End of Turn" in text):
        kws.add("END_OF_TURN_TRIGGER")
    return sorted(kws)


def races_of(c):
    ids = [c.get("minionTypeId")] + list(c.get("multiTypeIds") or [])
    return sorted({TYPES[i] for i in ids if i in TYPES})


class Overlay:
    def __init__(self, snap, table):
        self.snap = snap
        self.cards = table["cards"]
        self.by_dbf = {c["dbf"]: c for c in self.cards}
        self.by_id = {c["id"]: c for c in self.cards}
        self.lib = {int(k): v for k, v in snap["cards"].items()}
        self.kind_of_type = self.learn_kinds()
        # Texts with numbers left out, by card id: not applied (see changes()).
        self.review = {}
        # Pool adds of known cards not applied, by pool (see build()).
        self.held_adds = {}

    def learn_kinds(self):
        """The table kind each library card type has for known cards (timewarp cards and
        trinkets share a type: told apart by stats and spell school)."""
        votes = collections.defaultdict(collections.Counter)
        for dbf, c in self.lib.items():
            if dbf in self.by_dbf:
                votes[self.key(c["en"])][self.by_dbf[dbf]["kind"]] += 1
        return {k: v.most_common(1)[0][0] for k, v in votes.items()}

    @staticmethod
    def key(c):
        return (c["cardTypeId"], "attack" in c, c.get("spellSchoolId"))

    def cid(self, dbf):
        known = self.by_dbf.get(dbf)
        return known["id"] if known else f"DBF_{dbf}"

    def golden_pairs(self):
        """normal dbf -> golden dbf, from `upgradeId`."""
        return {dbf: c["en"]["bg"]["upgradeId"] for dbf, c in self.lib.items()
                if c["en"]["bg"].get("upgradeId") in self.lib}

    def pools(self):
        lists = self.snap["lists"]
        gold = self.golden_pairs()
        solo = lambda dbf: not self.lib[dbf]["en"]["bg"].get("duosOnly")
        tier = lambda dbf: self.lib[dbf]["en"]["bg"].get("tier", 0)
        minions = [d for d in lists["minion"] if solo(d)]
        timewarp = [d for d in lists["timewarp"] if solo(d)]
        return {
            "minion": {d for d in minions if 1 <= tier(d) <= 6},
            "tier7": {d for d in minions if tier(d) == 7},
            "hero": {d for d in lists["hero"] if solo(d)},
            "spell": {d for d in lists["spell"] if solo(d)},
            "trinket": {d for d in lists["trinket"] if solo(d)},
            # The table's timewarp pool also holds the Golden forms.
            "timewarp": set(timewarp) | {gold[d] for d in timewarp if d in gold},
        }

    def entry(self, dbf, gold, normal_of, pools):
        c, zh = self.lib[dbf]["en"], self.lib[dbf]["zh"] or {}
        kind = self.kind_of_type.get(self.key(c))
        if kind is None:
            raise SystemExit(f"{dbf} {c['name']}: no table kind for library type {self.key(c)}")
        text = clean(c.get("text"))
        e = {
            "id": self.cid(dbf), "dbf": dbf, "kind": kind, "name": c["name"],
            "name_zh": zh.get("name", ""), "tier": c["bg"].get("tier", 0),
            "atk": c.get("attack", 0), "hp": c.get("health", 0), "armor": c.get("armor", 0),
            "cost": c.get("manaCost", 0) if kind != "minion" else 3,
            "races": races_of(c), "keywords": keywords_of(c, kind, text),
            "golden": self.cid(gold[dbf]) if dbf in gold else "",
            "normal": self.cid(normal_of[dbf]) if dbf in normal_of else "",
            "pools": [p for p, ids in pools.items() if dbf in ids],
            "text": text, "text_zh": clean(zh.get("text")), "reachable": True,
        }
        if kind == "hero":
            hp = c["bg"].get("heroPowerId")
            e["hero_power"] = self.cid(hp) if hp else ""
            buddy = c["bg"].get("companionId")
            e["buddy"] = self.cid(buddy) if buddy else ""
        return e

    def changes(self, known, dbf):
        """Field changes of a card the table already has."""
        c, zh = self.lib[dbf]["en"], self.lib[dbf]["zh"] or {}
        out = {}
        if "attack" in c and known["kind"] == "minion":
            for field, v in (("atk", c["attack"]), ("hp", c["health"])):
                if known[field] != v:
                    out[field] = v
        tier = c["bg"].get("tier")
        if tier and known["tier"] != tier and known["kind"] in ("minion", "tavern_spell"):
            out["tier"] = tier
        if known["kind"] in ("tavern_spell", "trinket_lesser", "trinket_greater") \
                and "manaCost" in c and known["cost"] != c["manaCost"]:
            out["cost"] = c["manaCost"]
        text, text_zh = clean(c.get("text")), clean(zh.get("text"))
        if text and skeleton(text) != skeleton(known["text"]):
            if has_holes(text):
                # The library leaves out the numbers it fills in at runtime ("Give a minion
                # + /+ ."): such a text would overwrite the table's complete one, so it is only
                # listed for review.
                self.review[known["id"]] = text
            else:
                out["text"] = text
                if text_zh and skeleton(text_zh) != skeleton(known["text_zh"]):
                    out["text_zh"] = text_zh
        new_kw = sorted(set(keywords_of(c, known["kind"], text)) & NEW_KEYWORDS
                        - set(known["keywords"]))
        if new_kw:
            out["keywords_add"] = new_kw
        return out

    def build(self):
        gold = self.golden_pairs()
        normal_of = {g: n for n, g in gold.items()}
        pools = self.pools()
        new = [self.entry(d, gold, normal_of, pools) for d in sorted(self.lib)
               if d not in self.by_dbf]
        changed = {}
        for dbf in sorted(self.lib):
            known = self.by_dbf.get(dbf)
            if known:
                ch = self.changes(known, dbf)
                if ch:
                    changed[known["id"]] = ch
        pool_changes = {}
        for pool, ids in pools.items():
            ours = {c["dbf"] for c in self.cards if pool in c["pools"]}
            add = sorted(self.cid(d) for d in ids - ours if d in self.by_dbf)
            remove = sorted(self.cid(d) for d in ours - ids)
            if pool not in TRUSTED_ADDS:
                # The library lists these pools without the rotation and ban exclusions (it
                # shows Naga heroes, spells and trinkets while no Naga minion is in the pool):
                # a known card it lists that the table leaves out stays out, for review.
                self.held_adds[pool] = add
                add = []
            pool_changes[pool] = {"add": add, "remove": remove}
        return {
            "meta": {
                "server_patch": "37.2",
                "overlay": "tools/overlays/37.2.json (tools/blizzard_cards.py, card library "
                           f"snapshot {self.snap['meta']['fetched']})",
            },
            "new_cards": new,
            "cards": changed,
            "pools": pool_changes,
        }


# A number the library fills in at runtime and leaves out of its text: "+ /+", "( left!)",
# "(turn, turns)", or a word run of two spaces.
HOLE_RE = re.compile(r"\+(?![\d])|/\+(?!\d)|/ |\( |\(\w+, ?\w+\)|\s[.,)]|\b(?:of|gain|Gain|get|Get) Gold")


def has_holes(text):
    """Numbers left out, or a text the library repeats ("Pass it. After the first time ...")."""
    return bool(HOLE_RE.search(text) or re.match(r"^(.{20,}?)\s*\1", text))


def skeleton(text):
    """A text without its numbers, plural forms, spacing and punctuation: two texts with the same
    skeleton differ only in values the library leaves out or fills in."""
    # "(turn, turns)": the plural, the usual form for the numbers in the table's texts.
    t = re.sub(r"\(\w+, ?(\w+)\)", r"\1", text or "")
    return re.sub(r"[\s.,:;!()\-*@+/0-9]+", "", t).lower()


def overlay():
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    ov = Overlay(snap, table)
    o = ov.build()
    OVERLAY.write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    review = {
        "texts": {i: {"table": ov.by_id[i]["text"], "library": t}
                  for i, t in sorted(ov.review.items())},
        "held_pool_adds": {p: [{"id": i, "name": ov.by_id[i]["name"]} for i in ids]
                           for p, ids in ov.held_adds.items() if ids},
    }
    REVIEW.write_text(json.dumps(review, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    pools = ", ".join(f"{p} +{len(c['add'])}/-{len(c['remove'])}" for p, c in o["pools"].items())
    print(f"wrote {OVERLAY}: {len(o['new_cards'])} new cards, {len(o['cards'])} changed, {pools}; "
          f"{len(review['texts'])} texts with left-out numbers listed in {REVIEW.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["fetch", "overlay"])
    args = ap.parse_args()
    fetch() if args.command == "fetch" else overlay()


if __name__ == "__main__":
    main()
