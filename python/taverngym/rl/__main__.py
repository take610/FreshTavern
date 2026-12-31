"""python -m taverngym.rl {bc,bc-replay,ppo,improve,critic,eval,trace,bench,device,plot,actions,opening,growth,targets,turns,buys} ..."""

import argparse
import dataclasses
import json
import sys

RULES_HELP = ("RulesConfig fields as a JSON object (default: the rules the checkpoint was "
              "trained with; '{}' for the default rules)")


def _add_config_args(p, cfg_cls):
    for f in dataclasses.fields(cfg_cls):
        name = "--" + f.name.replace("_", "-")
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        if f.name == "controlled":
            p.add_argument(name, type=int, nargs="+", default=default)
        elif f.name == "turn_action_caps":
            p.add_argument(name, type=int, nargs="*", default=default,
                           help="most actions in turn 1, 2, ... (the last holds for later "
                           "turns); no value: no cap")
        elif f.name == "shaping_weights":
            p.add_argument(name, type=float, nargs=4, default=default,
                           metavar=("LIFE", "TIER", "STATS", "HAND"),
                           help="weights of the potential of --shaping")
        elif f.name == "practice_turns":
            p.add_argument(name, type=int, nargs=2, default=default, metavar=("FIRST", "LAST"),
                           help="turns the games of --practice-share begin on")
        elif f.name == "past_policies":
            p.add_argument(name, type=str, nargs="*", default=default,
                           help="checkpoints that play --past-seats seats")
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


def _device_report():
    """Print what `--device auto` resolves to; exit status 1 when no CUDA GPU is usable."""
    import os

    import torch

    from taverngym.rl.model import device_info, resolve_device

    print(f"torch {torch.__version__}, CUDA build: {torch.version.cuda or 'none (CPU-only)'}")
    print(f"logical CPUs: {os.cpu_count()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {device_info(torch.device('cuda', i))}")
        x = torch.randn(1024, 1024, device="cuda")
        torch.cuda.synchronize()
        print(f"CUDA check: matmul ok ({float((x @ x).sum()):.3g})")
    elif torch.version.cuda is None:
        print("This PyTorch is CPU-only: install a CUDA build (docs/RL.md, 'Long runs on a GPU').")
    else:
        print("This PyTorch has CUDA but sees no GPU: check the NVIDIA driver (nvidia-smi).")
    print(f"--device auto -> {resolve_device('auto')}")
    return 0 if torch.cuda.is_available() else 1


def main(argv=None):
    from taverngym.rl.bc import BCConfig
    from taverngym.rl.bc_replay import ReplayBCConfig
    from taverngym.rl.critic import CriticConfig
    from taverngym.rl.improve import ImproveConfig
    from taverngym.rl.ppo import PPOConfig

    ap = argparse.ArgumentParser(prog="python -m taverngym.rl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add_config_args(sub.add_parser("bc", help="behaviour cloning from the scripted bot"),
                     BCConfig)
    _add_config_args(sub.add_parser("bc-replay", help="behaviour cloning from replay decisions"
                                    " (taverngym.replay extract)"), ReplayBCConfig)
    _add_config_args(sub.add_parser("ppo", help="PPO training"), PPOConfig)
    _add_config_args(sub.add_parser("improve", help="learn from comparing the candidate actions of "
                                    "late decisions"), ImproveConfig)
    _add_config_args(sub.add_parser("critic", help="teach the critic of `improve` how the games "
                                    "of a policy end"), CriticConfig)
    ev = sub.add_parser("eval", help="mean placement against the scripted bots")
    ev.add_argument("policy", help="checkpoint path, 'bot' or 'random'")
    ev.add_argument("--episodes", type=int, default=500)
    ev.add_argument("--games", type=int, default=64)
    ev.add_argument("--seed", type=int, default=12345)
    ev.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    ev.add_argument("--temperature", type=float, default=1.0,
                    help="below 1: favour the likelier actions (0.25 plays near its best)")
    ev.add_argument("--rules", type=json.loads, default=None, help=RULES_HELP)
    ev.add_argument("--boards", default=None, help="human games as opponents: the .json of "
                    "taverngym.replay boards")
    ev.add_argument("--boards-split", default="eval", choices=["eval", "train"])
    ev.add_argument("--boards-share", type=float, default=1.0,
                    help="chance that an opponent seat fields a human game, else the bot")
    ev.add_argument("--practice", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                    help="begin the games on one of these turns, in a human's place (--boards)")
    ev.add_argument("--env-threads", type=int, default=4)
    ev.add_argument("--torch-threads", type=int, default=4)
    ev.add_argument("--device", default="auto", help="auto (a CUDA GPU if any), cpu, cuda...")
    bn = sub.add_parser("bench", help="rollout and update throughput, to choose --games and "
                        "--env-threads")
    bn.add_argument("--games", type=int, nargs="+", default=[64, 128, 256])
    bn.add_argument("--env-threads", type=int, nargs="+", default=None,
                    help="default: half and all of the logical CPUs")
    bn.add_argument("--arch", default="mlp", choices=["mlp", "tokens"])
    bn.add_argument("--amp", action="store_true",
                    help="tokens: the attention layers in bfloat16")
    bn.add_argument("--steps", type=int, default=128)
    bn.add_argument("--rollouts", type=int, default=3)
    bn.add_argument("--device", default="auto")
    bn.add_argument("--torch-threads", type=int, default=4)
    sub.add_parser("device", help="which device training would use, and why")
    pl = sub.add_parser("plot", help="plot the log.jsonl of one or more runs")
    pl.add_argument("runs", nargs="+", help="run directories (or log.jsonl files)")
    pl.add_argument("--out", default=None, help="the PNG to write (default: <run>/plot.png)")
    pl.add_argument("--smooth", type=int, default=20,
                    help="rolling mean over this many iterations for the noisy measures")
    pl.add_argument("--watch", type=float, default=0,
                    help="show a window redrawn every this many seconds")
    tr = sub.add_parser("trace", help="record one game of a policy for Tavern Workbench")
    tr.add_argument("policy", help="checkpoint path, 'bot' or 'random'")
    tr.add_argument("--out", required=True, help="the trace file to write (.json)")
    tr.add_argument("--seed", type=int, default=1, help="the game's seed")
    tr.add_argument("--seat", type=int, default=0, help="the seat the policy plays")
    tr.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    tr.add_argument("--policy-seed", type=int, default=None,
                    help="seed of the policy's sampling (default: --seed)")
    tr.add_argument("--top", type=int, default=0,
                    help="keep only this many of the most probable actions (0: all legal ones)")
    tr.add_argument("--rules", type=json.loads, default=None, help=RULES_HELP)
    ac = sub.add_parser("actions", help="actions per turn and share of each action kind in a "
                        "replay extraction (the human reference for moves and freezes)")
    ac.add_argument("data", help="the .npz of taverngym.replay extract")
    tg = sub.add_parser("targets", help="median warband stats of humans at the end of each turn "
                        "(TARGET_STATS of --shaping)")
    tg.add_argument("data", help="the .npz of taverngym.replay extract")
    tu = sub.add_parser("turns", help="summaries of a human's turns, for --gail-human")
    tu.add_argument("data", help="the .npz of taverngym.replay extract")
    tu.add_argument("--out", required=True)
    bu = sub.add_parser("buys", help="how purchases follow the warband on held-out replays")
    bu.add_argument("checkpoint")
    bu.add_argument("--data", required=True)
    bu.add_argument("--seed", type=int, default=0)
    bu.add_argument("--val-frac", type=float, default=0.2)
    bu.add_argument("--first-turn", type=int, default=7)
    op = sub.add_parser("opening", help="upgrades, buys and Tier in the first turns, for human "
                        "replays or a policy")
    op.add_argument("source", help="replay directory, checkpoint path or 'bot'")
    op.add_argument("--index", default=None, help="replays: CSV with reviewId and mode columns")
    op.add_argument("--modes", nargs="+", default=["battlegrounds"])
    op.add_argument("--turns", type=int, default=6)
    op.add_argument("--episodes", type=int, default=256)
    op.add_argument("--seed", type=int, default=12345)
    op.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    op.add_argument("--rules", type=json.loads, default=None, help=RULES_HELP)
    op.add_argument("--device", default="auto")
    op.add_argument("--json", action="store_true", help="print JSON instead of a table")
    gr = sub.add_parser("growth", help="stats added in one turn from human positions, by the "
                        "human and by a policy")
    gr.add_argument("policy", help="checkpoint path or 'bot'")
    gr.add_argument("--boards", required=True, help="the .json of taverngym.replay boards")
    gr.add_argument("--boards-split", default="eval", choices=["eval", "train"])
    gr.add_argument("--turns", type=int, nargs=2, default=[6, 12], metavar=("FIRST", "LAST"))
    gr.add_argument("--samples", type=int, default=8, help="times each position is played")
    gr.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    gr.add_argument("--rules", type=json.loads, default=None, help=RULES_HELP)
    gr.add_argument("--device", default="auto")
    gr.add_argument("--json", action="store_true", help="print JSON instead of a table")
    a = ap.parse_args(argv)
    if a.cmd == "growth":
        from taverngym.rl.growth import growth, table
        from taverngym.rl.opponents import load_boards

        rows = growth(a.policy, load_boards(a.boards, a.boards_split),
                      range(a.turns[0], a.turns[1] + 1), a.samples, a.rules, a.greedy,
                      device=a.device)
        print(json.dumps(rows, indent=2) if a.json else table(rows))
        return 0
    if a.cmd == "buys":
        from taverngym.rl.buy_eval import evaluate

        print(json.dumps(evaluate(a.checkpoint, a.data, a.seed, a.val_frac, a.first_turn)))
        return
    if a.cmd == "opening":
        from taverngym.rl.opening import opening, table

        res = opening(a.source, a.index, a.modes, episodes=a.episodes, turns=a.turns,
                      seed=a.seed, rules=a.rules, greedy=a.greedy, device=a.device)
        print(json.dumps(res, indent=2) if a.json else table(res))
        return 0
    if a.cmd == "targets":
        from taverngym.rl.shaping import human_targets

        print(json.dumps(human_targets(a.data)))
        return 0
    if a.cmd == "turns":
        from taverngym.rl.gail import write_turns

        print(f"{write_turns(a.data, a.out)} turns to {a.out}")
        return 0
    if a.cmd == "actions":
        from taverngym.rl.actions import report

        print(json.dumps(report(a.data), indent=2))
        return 0
    if a.cmd == "trace":
        from taverngym.rl.trace import main as trace

        trace(a.policy, a.out, a.seed, a.seat, a.rules, a.greedy, a.top, a.policy_seed)
        return 0
    if a.cmd == "eval":
        if a.practice and not a.boards:
            ap.error("--practice needs --boards")
        from taverngym.rl.evaluate import evaluate
        from taverngym.rl.opponents import load_boards

        res = evaluate(a.policy, a.episodes, a.games, a.seed, a.rules, a.greedy,
                       a.env_threads, a.torch_threads, a.device,
                       load_boards(a.boards, a.boards_split) if a.boards else None,
                       a.boards_share, a.practice, a.temperature)
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "bench":
        from taverngym.rl.bench import bench

        bench(a.games, a.env_threads, a.steps, a.rollouts, a.device, a.torch_threads,
              arch=a.arch, amp=a.amp)
        return 0
    if a.cmd == "device":
        return _device_report()
    if a.cmd == "plot":
        from taverngym.rl.plot import plot

        plot(a.runs, a.out, a.smooth, a.watch)
        return 0
    kw = {k: v for k, v in vars(a).items() if k != "cmd"}
    if a.cmd == "bc":
        from taverngym.rl.bc import train

        train(BCConfig(**kw))
    elif a.cmd == "bc-replay":
        from taverngym.rl.bc_replay import train

        train(ReplayBCConfig(**kw))
    elif a.cmd == "improve":
        from taverngym.rl.improve import train

        train(ImproveConfig(**kw))
    elif a.cmd == "critic":
        from taverngym.rl.critic import train

        train(CriticConfig(**kw))
    else:
        from taverngym.rl.ppo import train

        train(PPOConfig(**kw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
