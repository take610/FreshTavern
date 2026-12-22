"""Card id aliases for replays: map the client's card ids ("BG37_871") to the ids of the
committed card table, whose 37.2 cards carry provisional ids ("DBF_<dbf>", see
tools/blizzard_cards.py).

    python tools/hsbg_ids.py            # writes python/taverngym/card_aliases.json

The dbf id to card id pairs come from the public hsbg.cards API (`/api/v1/cards`, current and
legacy pools; golden versions are the card id with "_G"). Only ids the table lacks are aliased.
"""

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Tokens the API does not list, by the table's own id (Growing Ooze, a 2/1 Aberration).
TOKENS = {"BG36_305": "HSBG_GrowingOoze"}
API = "https://hsbg.cards/api/v1/cards"


def fetch(pool):
    out, offset = [], 0
    while offset is not None:
        url = f"{API}?pool={pool}&limit=100&offset={offset}"
        req = urllib.request.Request(url, headers={"User-Agent": "taverngym-tools"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.load(r)
        out += d["data"]
        offset = d["pagination"].get("nextOffset")
    return out


def main():
    table = json.loads((ROOT / "crates/taverngym/data/cards.json").read_text(encoding="utf-8"))
    ids = {c["id"] for c in table["cards"]}
    by_dbf = {c["dbf"]: c["id"] for c in table["cards"]}
    pairs = {}
    for pool in ("current", "legacy"):
        for c in fetch(pool):
            ext = c.get("externalId")
            if not ext:
                continue
            pairs.setdefault(c["id"], ext)
            if c.get("dbfIdGold"):
                pairs.setdefault(c["dbfIdGold"], ext + "_G")
    aliases = {ext: by_dbf[dbf] for dbf, ext in pairs.items()
               if ext not in ids and dbf in by_dbf}
    aliases.update({ext: cid for ext, cid in TOKENS.items() if ext not in ids and cid in ids})
    out = ROOT / "python/taverngym/card_aliases.json"
    out.write_text(json.dumps(dict(sorted(aliases.items())), indent=0) + "\n", encoding="utf-8")
    print(f"{len(aliases)} aliases ({len(pairs)} cards listed) -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
