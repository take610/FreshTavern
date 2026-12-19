"""python -m taverngym.rl {bc,bc-replay,ppo,eval} ..."""

import argparse
import dataclasses
import json
import sys


def _add_config_args(p, cfg_cls):
    for f in dataclasses.fields(cfg_cls):
        name = "--" + f.name.replace("_", "-")
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        if f.name == "controlled":
            p.add_argument(name, type=int, nargs="+", default=default)
        elif f.name == "rules":
            p.add_argument(name, type=json.loads, default=default,
                           help="RulesConfig fields as a JSON object")
        elif isinstance(default, bool):
            p.add_argument(name, action=argparse.BooleanOptionalAction, default=default)
        elif isinstance(default, int):
            p.add_argument(name, type=int, default=default)
        elif isinstance(default, float) or f.name == "target_kl":
            p.add_argument(name, type=float, default=default)
        else:
            p.add_argument(name, type=str, default=default)


def main(argv=None):
    from taverngym.rl.bc import BCConfig
    from taverngym.rl.bc_replay import ReplayBCConfig
    from taverngym.rl.ppo import PPOConfig

    ap = argparse.ArgumentParser(prog="python -m taverngym.rl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add_config_args(sub.add_parser("bc", help="behaviour cloning from the scripted bot"),
                     BCConfig)
    _add_config_args(sub.add_parser("bc-replay", help="behaviour cloning from replay decisions"
                                    " (taverngym.replay extract)"), ReplayBCConfig)
    _add_config_args(sub.add_parser("ppo", help="PPO training"), PPOConfig)
    ev = sub.add_parser("eval", help="mean placement against the scripted bots")
    ev.add_argument("policy", help="checkpoint path, 'bot' or 'random'")
    ev.add_argument("--episodes", type=int, default=500)
    ev.add_argument("--games", type=int, default=64)
    ev.add_argument("--seed", type=int, default=12345)
    ev.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    ev.add_argument("--rules", type=json.loads, default=None)
    ev.add_argument("--env-threads", type=int, default=4)
    ev.add_argument("--torch-threads", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        from taverngym.rl.evaluate import evaluate

        res = evaluate(a.policy, a.episodes, a.games, a.seed, a.rules, a.greedy,
                       a.env_threads, a.torch_threads)
        print(json.dumps(res, indent=2))
        return 0
    kw = {k: v for k, v in vars(a).items() if k != "cmd"}
    if a.cmd == "bc":
        from taverngym.rl.bc import train

        train(BCConfig(**kw))
    elif a.cmd == "bc-replay":
        from taverngym.rl.bc_replay import train

        train(ReplayBCConfig(**kw))
    else:
        from taverngym.rl.ppo import train

        train(PPOConfig(**kw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
