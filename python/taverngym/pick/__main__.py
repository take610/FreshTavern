"""python -m taverngym.pick {experiment,pretrain} ..."""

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
    pt.add_argument("--show", type=int, default=12,
                    help="print the nearest cards of this many most-bought cards")

    a = ap.parse_args(argv)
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
        print(json.dumps({"saved": a.out}))


if __name__ == "__main__":
    main()
