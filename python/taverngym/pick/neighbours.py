"""Nearest cards of every Tavern pool card in an embedding (cosine similarity)."""

import csv
import json
from pathlib import Path

import numpy as np

from taverngym.pick.cards import RACE_NAMES, CardTable


def nearest(emb, table, k=5):
    """{query index: [(index, cosine)]} over the pool cards."""
    pool = [i for i in np.flatnonzero(table.pool) if table.ids[i] in emb]
    z = np.array([emb[table.ids[i]] for i in pool], np.float64)
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(1e-9)
    sim = z @ z.T
    np.fill_diagonal(sim, -np.inf)
    out = {}
    for r, i in enumerate(pool):
        order = np.argsort(-sim[r])[:k]
        out[i] = [(pool[j], float(sim[r, j])) for j in order]
    return out


def _races(table, i):
    r = table.races[i]
    if r == (1 << len(RACE_NAMES)) - 1:
        return "ALL"
    return "/".join(n.lower() for b, n in enumerate(RACE_NAMES) if r >> b & 1) or "-"


def write_neighbours(paths, k=5, out=None, csv_path=None, data=None):
    """Markdown (and CSV) of the nearest cards in each embedding. With `data` (a replay
    extract), each card shows how often it was bought there: an embedding of a card bought
    rarely comes mostly from its attributes."""
    table = CardTable()
    bought = None
    if data is not None:
        from taverngym.pick import data as D

        b = D.extract_buys(D.load(data), table)
        bought = np.bincount(b.chosen, minlength=table.n)
    groups = []
    for p in paths:
        emb = json.loads(Path(p).read_text())["embeddings"]
        groups.append((Path(p).stem, nearest(emb, table, k)))
    queries = sorted(set.intersection(*(set(g) for _, g in groups)),
                     key=lambda i: (table.tier[i], _races(table, i), table.names[i]))
    def label(i, count=False):
        n = f", bought {bought[i]}" if count and bought is not None else ""
        return f"{table.names[i]} (★{table.tier[i]} {_races(table, i)}{n})"

    lines = [f"# Nearest cards ({', '.join(n for n, _ in groups)}; cosine)\n",
             "| card | " + " | ".join(n for n, _ in groups) + " |",
             "| :--- |" + " :--- |" * len(groups)]
    rows = []
    for i in queries:
        cells = []
        for name, g in groups:
            cells.append("<br>".join(f"{label(j)} {s:.2f}" for j, s in g[i]))
            for rank, (j, s) in enumerate(g[i], 1):
                rows.append([table.ids[i], table.names[i], table.tier[i], _races(table, i),
                             "" if bought is None else int(bought[i]), name, rank, table.ids[j], table.names[j], table.tier[j],
                             _races(table, j), round(s, 4)])
        lines.append(f"| {label(i, True)} | " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(md)
    else:
        print(md)
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "name", "tier", "types", "bought", "embedding", "rank", "neighbour_id",
                        "neighbour", "neighbour_tier", "neighbour_types", "cosine"])
            w.writerows(rows)
    return md
