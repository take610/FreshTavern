"""Policy improvement by comparing candidate actions (`python -m taverngym.rl improve`).

    python -m taverngym.rl improve --run runs/cmp --init runs/ppo/final.pt --boards boards.json \\
        --hours 3

PPO learns from the end of a game, hundreds of decisions after the action. Here a decision is
judged on the spot. For a position of the late game, each of the policy's likeliest `candidates`
actions is tried, and the policy plays the rest of the turn from there `rollouts` times. The score
of an action is what the warband came to at the end of the turn:

    log(total stats + 20) / stats_scale + the critic's value / value_scale

averaged over the rollouts. From turn `duel_turn` on, `--duels N` takes the place of the stats: the
warband ends the turn and fights the warbands that N human games of the `train` boards had on that
turn, and the score has the mean result (1 for a win, 0 for a tie, -1 for a loss) / duel_scale. For
human warbands of turn 9 and later that says more about the final placement than the stats do
(FINDINGS F34).

`--horizon H` plays H more turns before it scores, against the warbands of human games of the
`train` boards, where a Tavern upgrade is legal: a score at the end of the same turn never sees
what the upgrade is good for, and the policy stops upgrading (FINDINGS F35). Luck in the later
turns hides most differences (F37), so these positions get `far_rollouts` rollouts, and their
scores are divided by `far_scale`.

The critic (`--critic`, or else `--init`) never changes. Take it from PPO: a run does not learn how
games end, and the one run judged by the network of an earlier run got worse (FINDINGS F33). To go
on from a run in a new directory, pass its network as `--init` and the critic it had as `--critic`.
The critic sees the position without its unspent Gold (`turn_end_value`). With the critic of the
network in training and the Gold left in, the policy learns to end its turns early (FINDINGS F27).
All candidates meet the same luck in rollout `r` and another luck in the next one, so an action does
not look good because of a Tavern that only this position had.

A round collects `labels` such decisions, half of the games beginning from human positions
(`BatchEnv.set_practice`), and then trains on those of the last `keep_rounds` rounds:

    loss = - beta * E[score of the action the network picks] + KL(policy before the round || network)

The value head is held to its old output: nothing here tells it how a game ends. Decisions before
`from_turn` have no labels (stats are the wrong measure of an early turn); some go into the KL
term, so that the opening stays as it was.

The log has, per round, `headroom` (how much better the best candidate by half of the rollouts does
on the other half than the policy's likeliest action: what is left to learn from this teacher) and
`gain` / `gain_ref` (the expected score on held-out decisions after and before training).
"""

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from taverngym.rl.growth import warband_stats
from taverngym.rl.model import (
    device_info,
    load_checkpoint,
    resolve_device,
    rules_for_checkpoint,
    save_checkpoint,
    setup_torch,
)

A_END, A_UPGRADE = 0, 3
F_GOLD = 7  # the player's Gold among the observation's global features (`obs.rs`)


@dataclass
class ImproveConfig:
    run: str = "runs/improve"
    init: str | None = None
    critic: str | None = None
    resume: str | None = None
    boards: str | None = None
    seed: int = 0
    rounds: int = 1000
    hours: float = 0.0
    labels: int = 20000
    keep_rounds: int = 3
    candidates: int = 6
    min_prob: float = 0.01
    rollouts: int = 4
    temperature: float = 0.5
    from_turn: int = 6
    label_batch: int = 64
    games: int = 64
    practice_share: float = 0.5
    practice_turns: list = field(default_factory=lambda: [6, 12])
    boards_share: float = 0.5
    stats_scale: float = 0.06
    value_scale: float = 0.02
    horizon: int = 0
    far_rollouts: int = 16
    far_scale: float = 3.0
    duels: int = 0
    duel_turn: int = 9
    duel_scale: float = 0.06
    beta: float = 1.0
    epochs: int = 4
    minibatch: int = 512
    lr: float = 1e-4
    eval_every: int = 1
    eval_episodes: int = 512
    eval_temperature: float = 0.25
    eval_seed: int = 12345
    env_threads: int = 4
    torch_threads: int = 4
    stall_exit: float = 1800.0
    device: str = "auto"


def _obs(raw):
    from taverngym import N_ACTIONS, OBS_CARDS, OBS_FLOATS

    f, c, m = raw
    return (np.frombuffer(f, dtype="<f4").reshape(-1, OBS_FLOATS),
            np.frombuffer(c, dtype="<i4").reshape(-1, OBS_CARDS),
            np.frombuffer(m, dtype=np.uint8).reshape(-1, N_ACTIONS).astype(bool))


def _forward(model, f, c, m):
    dev = next(model.parameters()).device
    with torch.no_grad():
        return model(torch.tensor(f, device=dev), torch.tensor(c, dtype=torch.long, device=dev),
                     torch.tensor(m, device=dev))


def turn_end_value(critic, f, c, m):
    """What `critic` thinks of ending the turn in these positions. It learned what a position in the
    middle of a turn is worth, where Gold is still to be spent; at End Turn it is lost."""
    f = f.copy()
    f[:, F_GOLD] = 0.0
    return _forward(critic, f, c, m)[1].float().cpu().numpy()


def play_out(model, critic, pool, temperature, max_actions=100, idx=None):
    """Play the games `idx` (all of them) of a `Pool` to the end of their turn: (total stats,
    `turn_end_value`) of the position before End Turn, NaN where the first action already ended
    the game."""
    n = len(pool)
    stats, values = np.full(n, np.nan), np.full(n, np.nan)
    seen = np.zeros(n, bool)
    live = np.arange(n) if idx is None else np.asarray(idx)
    last = None
    for _ in range(max_actions):
        if not len(live):
            break
        f, c, m = _obs(pool.observe(live.tolist()))
        if last is None:
            last = [np.zeros((n, x.shape[1]), x.dtype) for x in (f, c, m)]
        ok = m.any(1)
        live, f, c, m = live[ok], f[ok], c[ok], m[ok]
        if not len(live):
            break
        logits, _ = _forward(model, f, c, m)
        a = torch.distributions.Categorical(logits=logits / temperature).sample().cpu().numpy()
        for x, now in zip(last, (f, c, m)):
            x[live] = now
        seen[live] = True
        on = a != A_END
        live = live[on]
        pool.step(live.tolist(), a[on].tolist())
    end = np.flatnonzero(seen)
    if len(end):
        values[end] = turn_end_value(critic, *(x[end] for x in last))
    for i in end:
        stats[i] = warband_stats(last[0][i], last[1][i])
    return stats, values


class Duels:
    """The human warbands of a list of recordings, to fight at the end of a turn."""

    def __init__(self, recordings, n):
        from taverngym._core import Recordings

        self.recs, self.n = Recordings(json.dumps(recordings)), n
        self.last = np.array(self.recs.last_turns())

    def draw(self, turn, rng):
        """`n` recordings that got to `turn` (any, when none did)."""
        alive = np.flatnonzero(self.last >= min(turn, self.last.max()))
        return rng.choice(alive, self.n, replace=len(alive) < self.n)

    def fight(self, pool, idx, picks, seeds):
        """The mean result of each game `idx` of `pool` against its row of `picks`."""
        out = pool.duels(list(map(int, idx)), self.recs, picks.ravel().tolist(),
                         seeds.ravel().tolist())
        return np.frombuffer(out, dtype="<f4").reshape(len(idx), self.n, 2)[..., 0].mean(1)


def compare(model, critic, games, obs, cfg, rng, duels=None, foe=None):
    """The scores of the candidate actions of each position in `games` (seat 0 to act), whose
    observations are `obs`: a list of (actions, scores [actions, rollouts], probabilities), None
    where the policy sees fewer than two candidates."""
    from taverngym import N_ACTIONS
    from taverngym._core import Pool

    f, c, m = obs
    logits, _ = _forward(model, f, c, m)
    probs, value = torch.softmax(logits, -1).float().cpu().numpy(), turn_end_value(critic, f, c, m)
    cands = []
    for p, legal in zip(probs, m):
        top = np.argsort(-p)[:cfg.candidates]
        top = top[p[top] > cfg.min_prob]
        if cfg.horizon and legal[A_UPGRADE] and A_UPGRADE not in top:
            top = np.append(top, A_UPGRADE)  # a policy that gave it up must be able to learn it
        cands.append(top)
    # End Turn is a rollout like the others when the turns after it count.
    ends = cfg.horizon > 0
    turn = np.round(f[:, 0] * 20)
    duelled = np.array([duels is not None and t + cfg.horizon >= cfg.duel_turn for t in turn])
    jobs = [(i, k, r) for i, top in enumerate(cands) if len(top) > 1
            for k, a in enumerate(top) if a != A_END or ends or duelled[i]
            for r in range(cfg.rollouts)]
    if not jobs:
        return [None] * len(games)
    pos, _, roll = np.array(jobs).T
    seeds = rng.integers(1, 2**63, (len(games), cfg.rollouts))
    acts = np.array([cands[i][k] for i, k, _ in jobs])
    stay = acts == A_END
    pool = Pool(games, pos.tolist(), seeds[pos, roll].tolist(),
                np.where(stay, N_ACTIONS, acts).tolist(), 0, cfg.env_threads)
    stats, values = np.full(len(jobs), np.nan), np.full(len(jobs), np.nan)
    won, place = np.full(len(jobs), np.nan), np.zeros(len(jobs), int)
    s, v = play_out(model, critic, pool, cfg.temperature, idx=np.flatnonzero(~stay))
    stats[~stay], values[~stay] = s[~stay], v[~stay]
    stats[stay] = [warband_stats(f[i], c[i]) for i in pos[stay]]
    values[stay] = value[pos[stay]]
    # An action that ended the game (it killed the hero) has no stats.
    live = np.flatnonzero(~np.isnan(stats))
    # The later turns: against the same warbands for all candidates of a position in rollout `r`.
    for h in range(1, cfg.horizon + 1):
        if not len(live):
            break
        foes = np.stack([[foe.draw(t + h, rng) for _ in range(cfg.rollouts)] for t in turn])
        picks = foes[pos[live], roll[live]]
        end = pool.next_turn(live.tolist(), foe.recs, picks.ravel().tolist())
        place[live] = np.frombuffer(end, np.uint8)
        live = live[place[live] == 0]
        s, v = play_out(model, critic, pool, cfg.temperature, idx=live)
        stats[live], values[live] = s[live], v[live]
    if duelled.any():
        picks = np.stack([[duels.draw(t + cfg.horizon, rng) for _ in range(cfg.rollouts)]
                          for t in turn])
        luck = rng.integers(1, 2**63, picks.shape)
        at = live[duelled[pos[live]] & ~np.isnan(stats[live])]
        if len(at):
            won[at] = duels.fight(pool, at, picks[pos[at], roll[at]], luck[pos[at], roll[at]])
    # A game that is over counts as its placement; without a warband, unless it was won.
    over = place > 0
    values[over] = (4.5 - place[over]) / 3.5
    first = place == 1
    won[over] = np.where(first[over], 1.0, -1.0)
    stats[over & ~first] = 0.0

    army = np.where(duelled[pos], won / cfg.duel_scale, np.log(stats + 20) / cfg.stats_scale)
    scores = army + values / cfg.value_scale
    out = [None if len(top) < 2 else np.full((len(top), cfg.rollouts), np.nan) for top in cands]
    for (i, k, r), q in zip(jobs, scores):
        out[i][k, r] = q
    for i, top in enumerate(cands):
        if out[i] is None:
            continue
        if not ends and not duelled[i]:
            now = np.log(warband_stats(f[i], c[i]) + 20) / cfg.stats_scale
            out[i][top == A_END] = now + value[i] / cfg.value_scale
        # An action that ended the game is the worst there is.
        bad = np.isnan(out[i])
        if bad.all():
            out[i] = None
        elif bad.any():
            out[i][bad] = np.nanmin(out[i]) - 1.0
    return [None if q is None else (top, q, p[top]) for top, q, p in zip(cands, out, probs)]


def advantages(actions, scores, probs, n_actions, clip=4.0):
    """The mean scores as a row over all actions, 0 = what the policy gets on average."""
    q, w = scores.mean(1), probs / probs.sum()
    row = np.zeros(n_actions, np.float32)
    row[actions] = np.clip(q - (q * w).sum(), -clip, clip)
    return row


def headroom(scores, probs):
    """How much the best action by one half of the rollouts beats the policy's likeliest action on
    the other half, averaged over both ways round."""
    half = scores.shape[1] // 2
    a, b = scores[:, :half].mean(1), scores[:, half:2 * half].mean(1)
    top = probs.argmax()
    return float((b[a.argmax()] - b[top] + a[b.argmax()] - a[top]) / 2)


def compare_all(model, critic, games, obs, cfg, rng, duels=None, foe=None):
    """`compare`, looking `cfg.horizon` turns ahead only where a Tavern upgrade is legal."""
    far = obs[2][:, A_UPGRADE].astype(bool) & (cfg.horizon > 0)
    ahead = replace(cfg, rollouts=cfg.far_rollouts, stats_scale=cfg.stats_scale * cfg.far_scale,
                    value_scale=cfg.value_scale * cfg.far_scale,
                    duel_scale=cfg.duel_scale * cfg.far_scale)
    out = [None] * len(games)
    for idx, how in ((np.flatnonzero(~far), replace(cfg, horizon=0)), (np.flatnonzero(far), ahead)):
        for at in range(0, len(idx), cfg.label_batch):
            j = idx[at:at + cfg.label_batch]
            got = compare(model, critic, [games[i] for i in j], tuple(x[j] for x in obs), how, rng,
                          duels, foe)
            for i, x in zip(j, got):
                out[i] = x
    return out


class Collector:
    """Plays games with the policy and labels some of the late decisions on the way."""

    def __init__(self, cfg, rules, recordings, seed):
        from taverngym import BatchEnv

        self.cfg, self.rng = cfg, np.random.default_rng(seed)
        if cfg.duels and not recordings:
            raise ValueError("--duels needs --boards")
        self.duels = Duels(recordings, cfg.duels) if cfg.duels else None
        if cfg.horizon and not recordings:
            raise ValueError("--horizon needs --boards")
        self.foe = Duels(recordings, 8) if cfg.horizon else None  # one per seat
        self.env = BatchEnv(cfg.games, seed=seed, controlled=(0,), config=rules,
                            threads=cfg.env_threads)
        if recordings:
            self.env.set_recordings(recordings)
            self.env.set_recorded_mix(cfg.boards_share)
            self.env.set_practice(cfg.practice_share, *cfg.practice_turns)
            self.env.restart()

    def collect(self, model, critic, n, alive=lambda: None):
        """`n` labelled decisions (features, cards, mask, advantages) and up to half as many
        unlabelled early ones; the mean headroom. `alive` is called after every batch of labels."""
        from taverngym import N_ACTIONS

        cfg, rng = self.cfg, self.rng
        rows, early, room, games, wait = [], [], [], [], []

        def keep(f, c, m, adv):
            # Half precision: the buffer holds tens of thousands of observations.
            f = np.clip(f, -65000, 65000).astype(np.float16)
            return f, c.astype(np.int16), np.packbits(m), adv

        while len(rows) < n:
            o = self.env.observe()
            ready = np.flatnonzero(o["ready"])
            f, c, m = (o[k][ready] for k in ("features", "cards", "action_mask"))
            logits, _ = _forward(model, f, c, m)
            a = torch.distributions.Categorical(logits=logits / cfg.temperature).sample()
            turn = np.round(f[:, 0] * 20)
            late = turn >= cfg.from_turn
            for j in np.flatnonzero(late & (m.sum(1) > 1) & (rng.random(len(ready)) < 0.1)):
                games.append(self.env.game(int(ready[j])))
                wait.append((f[j], c[j], m[j]))
            if len(early) < n // 2:
                for j in np.flatnonzero(~late & (rng.random(len(ready)) < 0.05)):
                    early.append(keep(f[j], c[j], m[j], None))
            if len(games) >= cfg.label_batch:
                obs = tuple(np.stack(x) for x in zip(*wait))
                for w, got in zip(wait, compare_all(model, critic, games, obs, cfg, rng,
                                                    self.duels, self.foe)):
                    if got is not None:
                        rows.append(keep(*w, advantages(*got, N_ACTIONS)))
                        if cfg.rollouts > 1:
                            room.append(headroom(*got[1:]))
                games, wait = [], []
                alive()
            act = np.zeros(self.env.n_slots, dtype=np.int64)
            act[ready] = a.cpu().numpy()
            self.env.step(act)
        return rows + early, float(np.mean(room)) if room else None


class Decisions:
    """The rows of `Collector.collect` as tensors on the CPU."""

    def __init__(self, rows):
        from taverngym import N_ACTIONS

        self.f = torch.from_numpy(np.stack([r[0] for r in rows]))
        self.c = torch.from_numpy(np.stack([r[1] for r in rows]))
        m = np.unpackbits(np.stack([r[2] for r in rows]), axis=1)[:, :N_ACTIONS]
        self.m = torch.from_numpy(m.astype(bool))
        self.labelled = torch.tensor([r[3] is not None for r in rows])
        zero = np.zeros(N_ACTIONS, np.float32)
        self.adv = torch.from_numpy(np.stack([zero if r[3] is None else r[3] for r in rows]))

    def __len__(self):
        return len(self.f)

    def batch(self, j, dev):
        return (self.f[j].float().to(dev), self.c[j].long().to(dev), self.m[j].to(dev),
                self.adv[j].to(dev), self.labelled[j].to(dev))


def _terms(model, ref, x):
    """(expected score, KL from `ref`, value error, expected score of `ref`) of a batch."""
    f, c, m, adv, lab = x
    logits, v = model(f, c, m)
    with torch.no_grad():
        ref_logits, ref_v = ref(f, c, m)
        ref_lp = F.log_softmax(ref_logits, -1)
    lp = F.log_softmax(logits, -1)
    kl = (ref_lp.exp() * (ref_lp - lp).masked_fill(~m, 0.0)).sum(-1).mean()
    n = lab.sum().clamp(min=1)
    return ((lp.exp() * adv).sum() / n, kl, ((v - ref_v) ** 2).mean(),
            (ref_lp.exp() * adv).sum() / n)


def learn(model, ref, data, cfg, seed=0):
    """Train on `data`, a tenth held out; the statistics on that tenth."""
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(data), generator=g)
    held, train = perm[:len(data) // 10], perm[len(data) // 10:]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    total = cfg.epochs * -(-len(train) // cfg.minibatch)
    step = 0
    for _ in range(cfg.epochs):
        model.train()
        for j in train[torch.randperm(len(train), generator=g)].split(cfg.minibatch):
            for group in opt.param_groups:
                group["lr"] = cfg.lr * max(0.05, 1 - step / total)
            gain, kl, v, _ = _terms(model, ref, data.batch(j, dev))
            loss = -cfg.beta * gain + kl + 0.5 * v
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
    model.eval()
    with torch.no_grad():
        out = [[x.item() for x in _terms(model, ref, data.batch(j, dev))]
               for j in held.split(1024)]
    if not out:
        return {}
    return dict(zip(("gain", "kl", "value_err", "gain_ref"), np.mean(out, 0).tolist()))


def train(cfg: ImproveConfig):
    from taverngym.rl.evaluate import evaluate
    from taverngym.rl.opponents import load_boards
    from taverngym.rl.ppo import stall_exit

    dev = resolve_device(cfg.device)
    setup_torch(dev, cfg.torch_threads)
    print(f"device {device_info(dev)}", flush=True)
    run = Path(cfg.run)
    run.mkdir(parents=True, exist_ok=True)
    latest = run / "latest.pt"
    path = cfg.resume if cfg.resume != "auto" else str(latest) if latest.exists() else None
    path = path or cfg.init
    if not path:
        raise ValueError("--init: the checkpoint to improve")
    model, ckpt = load_checkpoint(path)
    start = ckpt.get("round", 0) if path != cfg.init else 0
    spent = ckpt.get("hours", 0.0) if path != cfg.init else 0.0
    print(f"from {path}, round {start}", flush=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    rules = rules_for_checkpoint(ckpt, None, path)
    model.to(dev).eval()
    torch.manual_seed(cfg.seed + start)
    train_boards = load_boards(cfg.boards, "train") if cfg.boards else None
    exam = load_boards(cfg.boards, "eval") if cfg.boards else None
    ref, _ = load_checkpoint(path)
    ref.to(dev).eval()
    judge = cfg.critic or cfg.init or path
    critic, judge_ckpt = load_checkpoint(judge)
    if "candidates" in (judge_ckpt.get("config") or {}):
        print(f"WARNING: the critic {judge} comes from `improve`, which does not learn how games "
              "end. Pass the PPO checkpoint that run was judged by as --critic (FINDINGS F33)",
              flush=True)
    critic.to(dev).eval()
    col = Collector(cfg, rules, train_boards, cfg.seed + 7919 * start)
    kept, t0 = [], time.time()

    def save(name, n):
        save_checkpoint(run / name, model, round=n, config=asdict(cfg), rules=rules,
                        hours=spent + (time.time() - t0) / 3600)

    with open(run / "log.jsonl", "a") as logf, stall_exit(run, cfg.stall_exit) as alive:
        for r in range(start, cfg.rounds):
            if cfg.hours and spent + (time.time() - t0) / 3600 >= cfg.hours:
                break
            alive()
            t = time.time()
            rows, room = col.collect(model, critic, cfg.labels, alive)
            kept = [*kept, rows][-cfg.keep_rounds:]
            rec = {"round": r + 1, "labels": sum(x[3] is not None for x in rows),
                   "headroom": room, "collect_s": round(time.time() - t, 1)}
            alive()
            t = time.time()
            ref.load_state_dict(model.state_dict())
            rec.update(learn(model, ref, Decisions([x for k in kept for x in k]), cfg, cfg.seed + r))
            rec["learn_s"] = round(time.time() - t, 1)
            save("latest.pt", r + 1)
            save(f"round{r + 1:04d}.pt", r + 1)
            alive()
            if cfg.eval_every and (r + 1) % cfg.eval_every == 0:
                for name, boards in (("eval", None), ("eval_boards", exam)):
                    if name == "eval" or boards:
                        ev = evaluate(model, cfg.eval_episodes, 64, cfg.eval_seed, rules,
                                      env_threads=cfg.env_threads, recordings=boards,
                                      temperature=cfg.eval_temperature)
                        rec.update({f"{name}_{k}": v for k, v in ev.items()})
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items() if "act_" not in k), flush=True)
            start = r + 1
    save("final.pt", start)
    return model
