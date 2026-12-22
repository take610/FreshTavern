"""How stable are the nearest cards when the replays change?

The games are split in two random halves; an encoder is pretrained on each half and the five
nearest pool cards of every pool card are compared between the two (overlap@k: shared
neighbours / k). Neighbours that the data really supports should come back from either half;
neighbours that change are noise. Cards are grouped by how often they were bought in all the
replays, so the overlap can be read against the amount of data per card.

Two encoders are run: `attr_id` (the experiment's, e = f(attributes) + r(id)) and `id` (r(id)
only). Attributes are the same in both halves, so `attr_id` neighbours are stable partly for
free; `id` shows what the co-picks alone support. `same_type` is the share of neighbours that
share a type with the card: high values mean the embedding mostly sorts by type.
"""

import json
from pathlib import Path

import numpy as np
import torch

from taverngym.pick import data as D
from taverngym.pick.cards import ALL_RACES, CardTable
from taverngym.pick.metric import neighbours, pretrain
from taverngym.pick.model import CardEncoder

BUCKETS = ((0, 0), (1, 9), (10, 29), (30, 99), (100, 10**9))


def _bucket_name(lo, hi):
    return f"{lo}" if lo == hi else (f"{lo}+" if hi >= 10**9 else f"{lo}-{hi}")


def _same_type(table, i, j):
    ri, rj = table.races[i], table.races[j]
    if ri == 0 or rj == 0:
        return ri == rj
    return ri == ALL_RACES or rj == ALL_RACES or (ri & rj) != 0


def run(data, negatives=("lobby_tier", "in_batch", "in_batch+lobby_tier"),
        encoders=("attr_id", "id"), seeds=(0, 1, 2), k=5, steps=2000, dim=32,
        positives=("board", "buy_context"), threads=4, log=print):
    torch.set_num_threads(threads)
    table = CardTable()
    d = D.load(data)
    buys = D.extract_buys(d, table)
    bought = np.bincount(buys.chosen, minlength=table.n)
    pool = np.flatnonzero(table.pool)
    games = np.unique(buys.game)
    rows = []
    for neg in negatives:
        for enc_name in encoders:
            for seed in seeds:
                half = np.random.default_rng(100 + seed).permutation(games)
                halves = (half[:len(half) // 2], half[len(half) // 2:])
                nbrs = []
                for h in halves:
                    torch.manual_seed(seed)
                    enc = CardEncoder(table, dim, use_attr=enc_name != "id", use_id=True)
                    pairs = D.positive_pairs(d, table, buys, positives, games=h)
                    pretrain(enc, table, pairs, neg, steps=steps, seed=seed)
                    nbrs.append(neighbours(enc, table, pool, k))
                for i in pool:
                    n0 = [j for j, _ in nbrs[0][i]]
                    n1 = [j for j, _ in nbrs[1][i]]
                    rows.append({
                        "negatives": neg, "encoder": enc_name, "seed": seed, "card": int(i),
                        "bought": int(bought[i]), "overlap": len(set(n0) & set(n1)) / k,
                        "same_type": float(np.mean([_same_type(table, i, j) for j in n0 + n1])),
                    })
                last = [r for r in rows if r["negatives"] == neg and r["encoder"] == enc_name
                        and r["seed"] == seed]
                log(f"{neg:22s} {enc_name:8s} seed {seed}: overlap@{k} "
                    f"{np.mean([r['overlap'] for r in last]):.3f}")
    return rows


def summarize(rows, k=5, n_pool=None):
    negs = list(dict.fromkeys(r["negatives"] for r in rows))
    encs = list(dict.fromkeys(r["encoder"] for r in rows))
    lines = [(f"overlap@{k} of the nearest cards between two halves of the games "
             f"(mean over cards and seeds; chance ~ {k / max(1, (n_pool or 300) - 1):.3f})\n")]
    hdr = "| negatives | encoder | all | " + " | ".join(
        f"bought {_bucket_name(lo, hi)}" for lo, hi in BUCKETS) + " | same type |"
    lines += [hdr, "| :--- | :--- |" + " ---: |" * (len(BUCKETS) + 2)]
    for n in negs:
        for e in encs:
            rs = [r for r in rows if r["negatives"] == n and r["encoder"] == e]
            cells = [f"{np.mean([r['overlap'] for r in rs]):.3f}"]
            for lo, hi in BUCKETS:
                b = [r["overlap"] for r in rs if lo <= r["bought"] <= hi]
                cells.append(f"{np.mean(b):.3f}" if b else "")
            cells.append(f"{np.mean([r['same_type'] for r in rs]):.2f}")
            lines.append(f"| {n} | {e} | " + " | ".join(cells) + " |")
    counts = {}
    seen = set()
    for r in rows:
        if r["card"] in seen:
            continue
        seen.add(r["card"])
        for lo, hi in BUCKETS:
            if lo <= r["bought"] <= hi:
                counts[_bucket_name(lo, hi)] = counts.get(_bucket_name(lo, hi), 0) + 1
    lines.append("\nCards per bucket: " + ", ".join(f"bought {b}: {c}" for b, c in counts.items()))
    return "\n".join(lines) + "\n"


def main(data, out, **kw):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = run(data, **kw)
    (out / "stability.json").write_text(json.dumps(rows))
    md = summarize(rows, kw.get("k", 5), n_pool=len({r["card"] for r in rows}))
    (out / "stability.md").write_text(md)
    print(md)
    return rows
