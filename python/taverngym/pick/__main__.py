"""python -m taverngym.pick {experiment,pretrain,export,neighbours,stability} ..."""

import argparse
import json

from taverngym.pick import experiment as X


def _tuple(t):
    return lambda s: tuple(t(x) for x in s.split(","))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m taverngym.pick")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("experiment", help="compare pick models (learning curves)")
    d = X.ExperimentConfig()
    ex.add_argument("--data", default=d.data, help="output of `taverngym.replay extract`")
    ex.add_argument("--out", default=d.out)
    ex.add_argument("--variants", type=_tuple(str), default=d.variants,
                    help="comma-separated: " + ",".join(X.VARIANTS))
    ex.add_argument("--fracs", type=_tuple(float), default=d.fracs)
    ex.add_argument("--seeds", type=_tuple(int), default=d.seeds)
    ex.add_argument("--no-archetypes", action="store_true")
    ex.add_argument("--positives", type=_tuple(str), default=d.positives,
                    help="positive pair sources (taverngym.pick.data.POSITIVE_SOURCES)")
    ex.add_argument("--negatives", default=d.negatives,
                    help="negative sampler (taverngym.pick.metric.NEGATIVE_SOURCES)")
    ex.add_argument("--pretrain-steps", type=int, default=d.pretrain_steps)
    ex.add_argument("--epochs", type=int, default=d.epochs)
    ex.add_argument("--dim", type=int, default=d.dim)
    ex.add_argument("--torch-threads", type=int, default=d.torch_threads)

    pt = sub.add_parser("pretrain", help="pretrain the card encoder on all games and save it")
    pt.add_argument("--data", required=True)
    pt.add_argument("--out", required=True, help="encoder .pt")
    pt.add_argument("--positives", type=_tuple(str), default=d.positives)
    pt.add_argument("--negatives", default=d.negatives)
    pt.add_argument("--steps", type=int, default=d.pretrain_steps)
    pt.add_argument("--dim", type=int, default=d.dim)
    pt.add_argument("--json", help="also write the embeddings as JSON ({card id: vector})")
    pt.add_argument("--show", type=int, default=12,
                    help="print the nearest cards of this many most-bought cards")

    xp = sub.add_parser("export", help="train one pick model on every game, write JSON")
    xp.add_argument("--data", required=True)
    xp.add_argument("--out", required=True, help="model .json (e.g. for tavern-workbench)")
    xp.add_argument("--variant", default="pre_ft", help="any variant but pop")
    xp.add_argument("--seed", type=int, default=0)
    xp.add_argument("--pretrain-steps", type=int, default=d.pretrain_steps)

    nb = sub.add_parser("neighbours", help="nearest cards of every pool card (cosine)")
    nb.add_argument("embeddings", nargs="+",
                    help="JSON files with an `embeddings` map (export or pretrain --json); "
                         "several give one column group each")
    nb.add_argument("--k", type=int, default=5)
    nb.add_argument("--out", help="write Markdown here (default: print)")
    nb.add_argument("--csv", help="also write CSV here")
    nb.add_argument("--data", help="replay extract: show how often each card was bought")

    sb = sub.add_parser("stability", help="nearest-card overlap between two halves of the games")
    sb.add_argument("--data", required=True)
    sb.add_argument("--out", required=True)
    sb.add_argument("--negatives", type=_tuple(str),
                    default=("lobby_tier", "in_batch", "in_batch+lobby_tier"))
    sb.add_argument("--encoders", type=_tuple(str), default=("attr_id", "id"))
    sb.add_argument("--seeds", type=_tuple(int), default=(0, 1, 2))
    sb.add_argument("--steps", type=int, default=d.pretrain_steps)
    sb.add_argument("--torch-threads", type=int, default=d.torch_threads)

    a = ap.parse_args(argv)
    if a.cmd == "stability":
        from taverngym.pick.stability import main as stability

        stability(a.data, a.out, negatives=a.negatives, encoders=a.encoders, seeds=a.seeds,
                  steps=a.steps, threads=a.torch_threads)
        return
    if a.cmd == "neighbours":
        from taverngym.pick.neighbours import write_neighbours

        write_neighbours(a.embeddings, a.k, a.out, a.csv, a.data)
        return
    if a.cmd == "export":
        from taverngym.pick.export import train_and_export

        cfg = X.ExperimentConfig(pretrain_steps=a.pretrain_steps)
        train_and_export(a.data, a.out, a.variant, a.seed, cfg)
        return
    if a.cmd == "experiment":
        cfg = X.ExperimentConfig(
            data=a.data, out=a.out, variants=a.variants, fracs=a.fracs, seeds=a.seeds,
            archetypes=not a.no_archetypes, positives=a.positives, negatives=a.negatives,
            pretrain_steps=a.pretrain_steps, epochs=a.epochs, dim=a.dim,
            torch_threads=a.torch_threads)
        X.main(cfg)
    else:
        import numpy as np
        import torch

        from taverngym.pick import data as D
        from taverngym.pick.cards import CardTable
        from taverngym.pick.metric import neighbours, pretrain
        from taverngym.pick.model import CardEncoder

        table = CardTable()
        dd = D.load(a.data)
        buys = D.extract_buys(dd, table)
        pairs = D.positive_pairs(dd, table, buys, a.positives)
        print(f"{len(pairs[0])} positive pairs from {len(np.unique(buys.game))} games")
        enc = CardEncoder(table, a.dim)
        pretrain(enc, table, pairs, a.negatives, steps=a.steps, log=print)
        torch.save({"state": enc.state_dict(), "dim": a.dim, "positives": a.positives,
                    "negatives": a.negatives, "card_ids": table.ids}, a.out)
        top = np.argsort(-np.bincount(buys.chosen, minlength=table.n))[:a.show]
        for i, nn in neighbours(enc, table, top).items():
            print(f"{table.names[i]:28s} -> " + ", ".join(
                f"{table.names[j]} ({s:.2f})" for j, s in nn))
        if a.json:
            with torch.no_grad():
                emb = enc(torch.arange(table.n)).numpy()
            with open(a.json, "w") as f:
                json.dump({"embeddings": {table.ids[i]: np.round(emb[i], 6).tolist()
                                          for i in range(1, table.n)}}, f)
        print(json.dumps({"saved": a.out}))


if __name__ == "__main__":
    main()
