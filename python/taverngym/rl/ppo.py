"""PPO for TavernGym with action masking.

    python -m taverngym.rl ppo --run runs/ppo1 --games 64 --iters 1000
    python -m taverngym.rl ppo --run runs/ppo2 --init runs/bc1/final.pt --critic-warmup 20

One learner plays seat 0 against seven scripted bots by default (`--controlled 0`); give
several seats (`--controlled 0 1 2 3 4 5 6 7`) for self-play, where one network plays every
controlled seat. The reward is the placement reward at the end of the game (1st = 1,
8th = -1). Each iteration collects `--steps` environment steps from every game, then runs
`--epochs` passes of clipped PPO over the closed transitions.

For long runs (see docs/RL.md, "Long runs on a GPU"):

    python -m taverngym.rl ppo --run runs/ppo-long --init runs/bc/final.pt --critic-warmup 20 \
        --iters 20000 --games 256 --env-threads 12 --eval-every 50 --anneal-lr
    python -m taverngym.rl ppo --run runs/ppo-long --resume auto   # after a stop or a crash

`--eval-every N` plays `--eval-episodes` games against the scripted bots on fixed lobbies every
N iterations, logs the result and keeps the best checkpoint as `best.pt`. `latest.pt` is
rewritten at every save, and `--resume auto` continues from it (or starts fresh when the run
has none), with the settings given on the command line.

`--bc-kl COEF` keeps the policy near the one it started from (kickstarting): the loss gains
COEF x KL(reference || policy), averaged over the decisions, where the reference is `--bc-ref`
(default: `--init`), frozen. Without it PPO soon unlearns what imitation taught and early
rewards do not show, such as the Tavern upgrades of the first turns. `--bc-kl-turns N` applies
it to turns 1 to N only (0: the whole game), and `--bc-kl-decay N` brings COEF linearly to 0
at iteration N (0: constant). The log carries `bc_kl`, the mean divergence before the update
over the decisions it applies to, and `bc_kl_coef`.

`--boards FILE` lets opponent seats field the warbands of human games, more and stronger ones as
the learner's mean placement passes `--boards-target`, and `--past-policies CKPT...` gives
`--past-seats` seats to frozen checkpoints (see `taverngym.rl.opponents`). With `--boards`, the
periodic evaluation also plays the held-out human games (`eval_boards_mean_placement`...), and
`best.pt` is chosen on them. The log carries `boards_level`.

`--practice-share P` begins that share of the games in the middle, in the place of a human of the
`--boards` file at the start of a turn of `--practice-turns FIRST LAST`: the policy practises
late turns from warbands it does not reach by itself. The log counts these games apart
(`practice_mean_placement`...), and the evaluation adds held-out ones
(`eval_practice_mean_placement`...).

`--growth-reward C` adds C x the change of the logarithm of the warband's total stats to the
reward (`taverngym.rl.rollout`), so that growing pays at once and not only through the placement;
`--growth-from T` pays it only for the decisions of turn T and later.

`--shaping C` pays the change of a potential over positions (Health, Tier, stats against the human
median of the turn, minions in hand; `taverngym.rl.shaping`), and `--gold-penalty G` charges for
each Gold left at End Turn.

`--gail C --gail-human FILE` pays for turns that look like a human's, by a discriminator trained
along the way (`taverngym.rl.gail`). The log carries `gail_acc`, the share of turns it tells right
(0.5: it cannot tell the policy from the human), and `gail_score`.

`--amp` runs the attention layers of `--arch tokens` in bfloat16, which is faster on a GPU.

Wasted actions are limited (see `taverngym.rl.actions`): `--turn-action-caps` (actions per
turn; `--turn-action-caps` with no value removes the cap), `--freeze-presses` (Freeze presses
per turn; 0 keeps the game's 10), `--step-penalty` (reward per action other than End Turn
and choices) and `--move-penalty` (charged on top for a warband move). The log carries
`moves_per_turn`, `freezes_per_turn`, `actions_per_turn` and the share of every action kind
(`act_move`, `act_buy`...), for the rollout and, with `--eval-every`, for the evaluation
(`eval_moves_per_turn`...).
"""

import faulthandler
import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from taverngym.rl.actions import (
    DEFAULT_FREEZE_PRESSES,
    DEFAULT_MOVE_PENALTY,
    DEFAULT_STEP_PENALTY,
    DEFAULT_TURN_ACTION_CAPS,
    ActionStats,
    training_rules,
)
from taverngym.rl.model import (
    device_info,
    load_checkpoint,
    new_model,
    resolve_device,
    save_checkpoint,
    setup_torch,
)
from taverngym.rl.rollout import EpisodeStats, RolloutCollector
from taverngym.rl.shaping import DEFAULT_WEIGHTS


@dataclass
class PPOConfig:
    run: str = "runs/ppo"
    games: int = 64
    controlled: list = field(default_factory=lambda: [0])
    seed: int = 0
    env_threads: int = 4
    torch_threads: int = 4
    rules: dict | None = None
    turn_action_caps: list = field(default_factory=lambda: list(DEFAULT_TURN_ACTION_CAPS))
    freeze_presses: int = DEFAULT_FREEZE_PRESSES
    step_penalty: float = DEFAULT_STEP_PENALTY
    move_penalty: float = DEFAULT_MOVE_PENALTY
    growth_reward: float = 0.0
    growth_from: int = 1
    shaping: float = 0.0
    shaping_weights: list = field(default_factory=lambda: list(DEFAULT_WEIGHTS))
    gold_penalty: float = 0.0
    gail: float = 0.0
    gail_human: str | None = None
    iters: int = 1000
    steps: int = 128
    epochs: int = 4
    minibatch: int = 2048
    lr: float = 3e-4
    gamma: float = 0.999
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    critic_warmup: int = 0
    init: str | None = None
    bc_kl: float = 0.0
    bc_kl_turns: int = 0
    bc_kl_decay: int = 0
    bc_ref: str | None = None
    resume: str | None = None
    arch: str = "mlp"
    hidden: int = 0
    card_dim: int = 32
    layers: int = 0
    stall_exit: float = 1800.0
    save_every: int = 50
    keep_every: int = 500
    anneal_lr: bool = False
    eval_every: int = 0
    eval_episodes: int = 256
    eval_games: int = 64
    eval_seed: int = 12345
    boards: str | None = None
    boards_share: float = 0.0
    boards_target: float = 4.5
    practice_share: float = 0.0
    practice_turns: list = field(default_factory=lambda: [7, 11])
    past_policies: list = field(default_factory=list)
    past_seats: int = 2
    device: str = "auto"
    amp: bool = False


@torch.no_grad()
def policy_logp(model, t, chunk=8192):
    """The log-probabilities [N, n_actions] of a policy on the batch `t`."""
    return torch.cat([
        torch.log_softmax(model(f, c, m)[0], -1)
        for f, c, m in zip(*(t[k].split(chunk) for k in ("features", "cards", "mask")))])


def kl_from_reference(ref_logp, logp, mask):
    """KL(reference || policy) of each decision, over its legal actions. In this direction an
    action the reference takes cannot be dropped cheaply."""
    diff = (ref_logp - logp).masked_fill(~mask, 0.0)
    return (ref_logp.exp() * diff).sum(-1)


def ppo_update(model, opt, batch, cfg, critic_only=False, ref=None, bc_coef=0.0):
    """Clipped PPO epochs over `batch`; returns mean statistics. With a reference policy `ref`,
    `bc_coef` x KL(ref || policy) is added to the loss (see the module's text)."""
    model.train()
    dev = next(model.parameters()).device
    t = {k: torch.as_tensor(v, device=dev) for k, v in batch.items()}
    t["cards"] = t["cards"].long()
    n = t["action"].shape[0]
    adv = t["advantage"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    log = {"pi_loss": [], "v_loss": [], "entropy": [], "kl": [], "clipfrac": []}
    out = {}
    if ref is not None:
        ref_logp = policy_logp(ref, t)
        near = torch.ones(n, device=dev)
        if cfg.bc_kl_turns:
            # The first feature is turn / 20 (crates/taverngym/src/obs.rs).
            near = (torch.round(t["features"][:, 0] * 20) <= cfg.bc_kl_turns).float()
        # Before the update, so that it is measured on the policy that played the batch.
        div = kl_from_reference(ref_logp, policy_logp(model, t), t["mask"])
        out["bc_kl"] = ((div * near).sum() / near.sum().clamp(min=1)).item()
        out["bc_kl_coef"] = 0.0 if critic_only else bc_coef
    stop = False
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, cfg.minibatch):
            idx = perm[i:i + cfg.minibatch]
            if critic_only:
                # Warm-up: fit the value head on the frozen trunk, so the policy (e.g. from
                # behaviour cloning) is not changed by value gradients before it has a critic.
                with torch.no_grad():
                    h = model.value_input(t["features"][idx], t["cards"][idx])
                v = model.v(h).squeeze(-1)
                logp, ent = t["logp"][idx], torch.zeros(())
            else:
                logits, v = model(t["features"][idx], t["cards"][idx], t["mask"][idx])
                dist = Categorical(logits=logits)
                logp, ent = dist.log_prob(t["action"][idx]), dist.entropy()
            ratio = torch.exp(logp - t["logp"][idx])
            a = adv[idx]
            pi_loss = -torch.min(ratio * a,
                                 torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
            v_loss = 0.5 * ((v - t["ret"][idx]) ** 2).mean()
            ent_m = ent.mean()
            if critic_only:
                loss = cfg.vf_coef * v_loss
            else:
                loss = pi_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent_m
                if ref is not None and bc_coef:
                    div = kl_from_reference(ref_logp[idx], dist.logits, t["mask"][idx])
                    # Over the whole minibatch, so that a decision weighs the same whatever the
                    # share of the opening turns in it.
                    loss = loss + bc_coef * (div * near[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                lr = logp - t["logp"][idx]
                kl = ((torch.exp(lr) - 1) - lr).mean().item()
            log["pi_loss"].append(pi_loss.item())
            log["v_loss"].append(v_loss.item())
            log["entropy"].append(ent_m.item())
            log["kl"].append(kl)
            log["clipfrac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
            if not critic_only and cfg.target_kl is not None and kl > 1.5 * cfg.target_kl:
                stop = True
                break
        if stop:
            break
    out.update({k: float(np.mean(v)) for k, v in log.items()})
    ret, val = batch["ret"], batch["value"]
    out["explained_var"] = float(1 - np.var(ret - val) / (np.var(ret) + 1e-8))
    return out


@contextmanager
def stall_exit(run, seconds):
    """End the process (exit code 1) when `seconds` pass between two calls of the function this
    yields. Works while a thread is stuck in the engine: faulthandler's timer is a C thread that
    does not wait for the interpreter. The Python stacks go to `stall.txt` in the run directory."""
    if not seconds:
        yield lambda: None
        return
    with open(Path(run) / "stall.txt", "a") as f:
        def alive():
            faulthandler.dump_traceback_later(seconds, exit=True, file=f)

        alive()
        try:
            yield alive
        finally:
            faulthandler.cancel_dump_traceback_later()


def _resume_path(cfg, run):
    if cfg.resume != "auto":
        return cfg.resume
    latest = run / "latest.pt"
    return str(latest) if latest.exists() else None


def train(cfg: PPOConfig):
    from taverngym import BatchEnv
    from taverngym.rl.evaluate import evaluate
    from taverngym.rl.opponents import BoardSchedule, PastPolicies, load_boards

    dev = resolve_device(cfg.device)
    setup_torch(dev, cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    run = Path(cfg.run)
    run.mkdir(parents=True, exist_ok=True)
    rules = training_rules(cfg.rules, cfg.turn_action_caps, cfg.freeze_presses)
    (run / "config.json").write_text(json.dumps({**asdict(cfg), "effective_rules": rules},
                                                indent=2))

    start_iter, best, ckpt = 0, None, {}
    resume = _resume_path(cfg, run)
    if resume:
        model, ckpt = load_checkpoint(resume)
        start_iter = ckpt.get("iter", 0)
        best = ckpt.get("best_eval")
        print(f"resuming from {resume} at iteration {start_iter}", flush=True)
    elif cfg.init:
        model, _ = load_checkpoint(cfg.init)
    else:
        model = new_model(cfg)
    model.to(dev)
    model.set_amp(cfg.amp)
    ref = None
    if cfg.bc_kl:
        # Read again on a resume, which starts from the run's own checkpoint and not --init.
        path = cfg.bc_ref or cfg.init
        if not path:
            raise ValueError("--bc-kl needs the policy to stay near: --bc-ref or --init")
        ref = load_checkpoint(path)[0].to(dev).eval().requires_grad_(False)
        ref.set_amp(cfg.amp)
        print(f"kept near {path} (bc_kl {cfg.bc_kl})", flush=True)
    print(f"device {device_info(dev)}; {sum(p.numel() for p in model.parameters())} "
          f"parameters", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    if ckpt.get("optimizer"):
        opt.load_state_dict(ckpt["optimizer"])

    def lr_at(it):
        return cfg.lr * (1 - it / cfg.iters) if cfg.anneal_lr else cfg.lr

    def bc_coef_at(it):
        return cfg.bc_kl * max(0.0, 1 - it / cfg.bc_kl_decay) if cfg.bc_kl_decay else cfg.bc_kl

    def save(path, it):
        save_checkpoint(path, model, opt, iter=it, best_eval=best, config=asdict(cfg),
                        rules=rules,
                        **({"boards_level": schedule.level} if schedule else {}),
                        **({"gail": gail.state()} if gail else {}))

    # The last seats the learner does not play go to the past policies.
    free = [p for p in range(7, -1, -1) if p not in cfg.controlled]
    past_seats = free[:cfg.past_seats] if cfg.past_policies else []
    if len(past_seats) < cfg.past_seats and cfg.past_policies:
        raise ValueError(f"--past-seats {cfg.past_seats}: only {len(free)} seats are left")
    env = BatchEnv(cfg.games, seed=cfg.seed + start_iter * 7919,
                   controlled=[*cfg.controlled, *past_seats], config=rules,
                   threads=cfg.env_threads)
    env.set_learners(cfg.controlled)
    schedule, exam = None, None
    if cfg.boards:
        exam = load_boards(cfg.boards, "eval")
        env.set_recordings(load_boards(cfg.boards, "train"))
        schedule = BoardSchedule(ckpt.get("boards_level", cfg.boards_share), cfg.boards_target)
        schedule.apply(env)
        if cfg.practice_share:
            env.set_practice(cfg.practice_share, *cfg.practice_turns)
        env.restart()
    elif cfg.practice_share:
        raise ValueError("--practice-share needs the human games of --boards")
    past = None
    if past_seats:
        k = len(env.controlled)
        slots = [i for i in range(env.n_slots) if i % k >= len(cfg.controlled)]
        past = PastPolicies(cfg.past_policies, env, slots, dev, cfg.seed + start_iter)
    gail = None
    if cfg.gail:
        from taverngym.rl.gail import Gail

        if not cfg.gail_human:
            raise ValueError("--gail needs the human turns: --gail-human")
        gail = Gail.load(cfg.gail_human, seed=cfg.seed)
        if resume and ckpt.get("gail"):
            gail.restore(ckpt["gail"])
    collector = RolloutCollector(env, model, cfg.gamma, cfg.lam, dev, cfg.step_penalty,
                                 cfg.move_penalty, past, cfg.growth_reward,
                                 cfg.growth_from, cfg.shaping, cfg.shaping_weights,
                                 cfg.gold_penalty, gail, cfg.gail)
    with open(run / "log.jsonl", "a") as logf, stall_exit(run, cfg.stall_exit) as alive:
        t0 = time.time()
        for it in range(start_iter, cfg.iters):
            alive()
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            stats, practice, acts = EpisodeStats(), EpisodeStats(), ActionStats()
            t_roll = time.time()
            batch = collector.collect(cfg.steps, stats, acts, practice)
            t_roll = time.time() - t_roll
            if batch is None:
                continue
            warm = it < cfg.critic_warmup  # counted from the run's start, not a resume
            t_upd = time.time()
            upd = ppo_update(model, opt, batch, cfg, critic_only=warm, ref=ref,
                             bc_coef=bc_coef_at(it))
            t_upd = time.time() - t_upd
            rec = {"iter": it + 1, "transitions": int(batch["action"].shape[0]),
                   "env_steps": collector.env_steps * cfg.games * len(cfg.controlled),
                   "rollout_s": round(t_roll, 2),
                   "update_s": round(t_upd, 2), "elapsed_s": round(time.time() - t0, 1),
                   "lr": lr_at(it), "critic_only": warm, **stats.summary(), **acts.summary(), **upd}
            if gail is not None:
                rec.update(gail.update(collector.turns))
                collector.turns.clear()
            if cfg.practice_share:
                rec.update({f"practice_{k}": v for k, v in practice.summary().items()})
            if schedule is not None:
                rec["boards_level"] = round(schedule.level, 4)
                if schedule.update(stats.placements):
                    schedule.apply(env)
            if cfg.eval_every and (it + 1) % cfg.eval_every == 0:
                t_ev = time.time()
                ev = evaluate(model, cfg.eval_episodes, cfg.eval_games, cfg.eval_seed, rules,
                              env_threads=cfg.env_threads)
                rec.update({f"eval_{k}": v for k, v in ev.items()})
                score = ev.get("mean_placement")
                if exam is not None:
                    ev = evaluate(model, cfg.eval_episodes, cfg.eval_games, cfg.eval_seed, rules,
                                  env_threads=cfg.env_threads, recordings=exam)
                    rec.update({f"eval_boards_{k}": v for k, v in ev.items()})
                    score = ev.get("mean_placement")
                    if cfg.practice_share:
                        ev = evaluate(model, cfg.eval_episodes, cfg.eval_games, cfg.eval_seed,
                                      rules, env_threads=cfg.env_threads, recordings=exam,
                                      practice=cfg.practice_turns)
                        rec.update({f"eval_practice_{k}": v for k, v in ev.items()})
                rec["eval_s"] = round(time.time() - t_ev, 1)
                if score is not None and (best is None or score < best):
                    best = score
                    save(run / "best.pt", it + 1)
                rec["eval_best"] = best
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            if (it + 1) % cfg.save_every == 0:
                save(run / "latest.pt", it + 1)
            if cfg.keep_every and (it + 1) % cfg.keep_every == 0:
                save(run / f"iter{it + 1:05d}.pt", it + 1)
        save(run / "final.pt", cfg.iters)
        save(run / "latest.pt", cfg.iters)
    return model
