"""Evaluate a policy against the scripted bots.

    python -m taverngym.rl eval runs/ppo1/final.pt --episodes 1000
    python -m taverngym.rl eval bot --episodes 1000      # the scripted bot itself
    python -m taverngym.rl eval random --episodes 200    # uniform over legal actions
    python -m taverngym.rl eval runs/ppo1/final.pt --boards boards.json  # human warbands

The policy plays seat 0 of every game against seven scripted bots; the seeds are fixed by
`--seed`, so two checkpoints are compared on the same lobbies. Lower mean placement is
better: 4.5 is the scripted bot's level by symmetry. The result also counts the policy's
actions by kind (`moves_per_turn`, `freezes_per_turn`, `act_<kind>`: `taverngym.rl.actions`).

With `--boards` (a file of `python -m taverngym.replay boards`) the other seats field the
warbands of its held-out human games instead (`taverngym.rl.opponents`); `--boards-share` below 1
leaves some of them to the bot. The warbands do not react and carry on after the human's own
last turn, so a mean placement here compares policies: it is not a rank among humans.

`--practice FIRST LAST` begins every game in the middle, on one of those turns, in the place of
the human of a held-out game: how well the policy plays on from a warband it would not build.

The policy draws its actions, as in training. `--temperature 0.25` (or `--greedy`) shows it nearer
its best: training keeps it exploring, and the unlikely actions it still tries cost places. Compare
checkpoints at the same setting. A greedy policy can repeat itself (play a card, cancel, play it
again) until the turn's action cap.

A checkpoint is played under the rules it was trained with (`turn_action_caps` and the like)
unless `--rules` is given; `--rules '{}'` forces the default rules. Rules that differ from the
training ones are played as given, with a warning.
"""

import numpy as np
import torch

from taverngym.rl.actions import ActionStats
from taverngym.rl.rollout import EpisodeStats


def evaluate(policy, episodes=500, games=64, seed=12345, rules=None, greedy=False,
             env_threads=4, torch_threads=None, device="auto", recordings=None,
             recorded_share=1.0, practice=None, temperature=1.0):
    """`policy` is a checkpoint path, an `ActorCritic`, "bot" or "random". Returns the
    episode summary (mean placement, top-4 and first-place rates). A checkpoint is loaded on
    `device`; a model passed in stays on its own device and its train/eval mode is restored
    afterwards, so a training run can call this between iterations. A checkpoint path is played
    under its training rules when `rules` is None (`rules_for_checkpoint`); a model passed in
    uses `rules` as given. `recordings` (`load_boards`) are the human games that the opponent
    seats field, each with chance `recorded_share`; without them all are scripted bots. `practice`
    (first turn, last turn) begins the games in the middle, from the recordings' starts."""
    from taverngym.rl.model import load_checkpoint, resolve_device, rules_for_checkpoint

    if torch_threads is not None:
        torch.set_num_threads(torch_threads)
    model, was_training, dev = None, False, None
    if isinstance(policy, str) and policy not in ("bot", "random"):
        model, ckpt = load_checkpoint(policy)
        rules = rules_for_checkpoint(ckpt, rules, str(policy))
        model.to(resolve_device(device))
    elif not isinstance(policy, str):
        model = policy
        was_training = model.training
    if model is not None:
        model.eval()
        dev = next(model.parameters()).device
    try:
        return _run(policy, model, episodes, games, seed, rules, greedy, env_threads, dev,
                    recordings, recorded_share, practice, temperature)
    finally:
        if was_training:
            model.train()


def _run(policy, model, episodes, games, seed, rules, greedy, env_threads, dev,
         recordings=None, recorded_share=1.0, practice=None, temperature=1.0):
    from taverngym import BatchEnv

    rng = np.random.default_rng(seed)
    env = BatchEnv(games, seed=seed, controlled=(0,), config=rules, threads=env_threads)
    if recordings:
        env.set_recordings(recordings)
        env.set_recorded_mix(recorded_share)
        if practice:
            env.set_practice(1.0, *practice)
        env.restart()
    stats, acts = EpisodeStats(), ActionStats()
    # Only the first episode of each game counts until enough are in, so every game index
    # contributes evenly and the result does not favour short games.
    counted = np.zeros(games, dtype=np.int64)
    per_game = -(-episodes // games)
    while len(stats.placements) + stats.stopped < episodes:
        obs = env.observe()
        ready = np.flatnonzero(obs["ready"])
        actions = np.zeros(env.n_slots, dtype=np.int64)
        if ready.size:
            if policy == "bot":
                actions = np.maximum(env.bot_actions(), 0)
            elif policy == "random":
                for s in ready:
                    actions[s] = rng.choice(np.flatnonzero(obs["action_mask"][s]))
            else:
                a, _, _ = model.act(
                    torch.as_tensor(obs["features"][ready], device=dev),
                    torch.as_tensor(obs["cards"][ready], dtype=torch.long, device=dev),
                    torch.as_tensor(obs["action_mask"][ready], device=dev), greedy=greedy,
                    temperature=temperature)
                actions[ready] = a.cpu().numpy()
            acts.add(actions[ready])
        _, dones, info = env.step(actions)
        for s in np.flatnonzero(dones):
            if counted[s] < per_game:
                counted[s] += 1
                stats.add(info["placement"][s])
    return {**stats.summary(), **acts.summary()}
