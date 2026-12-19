# Reinforcement learning

[Back to AutoTavern](../README.md) · [TavernGym](TAVERNGYM.md)

`taverngym.rl` is a baseline training pipeline on top of `BatchEnv`: behaviour cloning from the
scripted bot as a warm start, then PPO with action masking. It needs PyTorch:

```bash
pip install -e ".[rl]"
```

## Pipeline

```bash
# 1. Imitate the scripted bot (DAgger: the bot labels every state, the student drives more
#    and more of the games as beta falls from 1.0 to 0.2)
python -m taverngym.rl bc --run runs/bc --iters 400

# 2. PPO from the imitation policy; the first iterations fit only the value head
python -m taverngym.rl ppo --run runs/ppo --init runs/bc/final.pt --critic-warmup 20 --iters 2000

# 3. Mean placement against seven scripted bots on fixed lobbies (lower is better)
python -m taverngym.rl eval runs/ppo/final.pt --episodes 1000
python -m taverngym.rl eval bot --episodes 1000       # reference: the scripted bot (~4.5)
```

Every option of a command is a field of `BCConfig` or `PPOConfig`
([bc.py](../python/taverngym/rl/bc.py), [ppo.py](../python/taverngym/rl/ppo.py)) and a flag of
the same name (`--games`, `--steps`, `--lr`, `--ent-coef`...). `--rules '{"...": ...}'` passes
`RulesConfig` fields. `--controlled 0 1 2 3 4 5 6 7` trains by self-play, one network playing
every controlled seat. `--resume runs/ppo/iter00500.pt` continues a run with its optimizer.

Each run directory gets `config.json`, `log.jsonl` (one line per iteration: placements of the
episodes that finished, losses, KL, explained variance, timings) and checkpoints.

## Components

| Module | Contents |
| :--- | :--- |
| [model.py](../python/taverngym/rl/model.py) | `ActorCritic`: a learned embedding per card slot, concatenated in slot order with the symlog-scaled features, an MLP trunk with LayerNorm, a masked policy head (245 logits) and a value head. Checkpoint save and load. |
| [rollout.py](../python/taverngym/rl/rollout.py) | `RolloutCollector`: per-slot trajectories and GAE. Slots need not act in lockstep (self-play, a seat knocked out while another acts); a reward arriving between two actions goes to the slot's last transition, and an open transition carries over to the next rollout. |
| [bc.py](../python/taverngym/rl/bc.py) | Behaviour cloning on the labels of `BatchEnv.bot_actions()`. |
| [ppo.py](../python/taverngym/rl/ppo.py) | Clipped PPO with an early stop on KL, entropy bonus, value warm-up. |
| [evaluate.py](../python/taverngym/rl/evaluate.py) | Mean placement, top-4 and first-place rates for a checkpoint, the bot or a random policy. |

`BatchEnv.bot_actions()` returns the scripted bot's choice for every ready slot (-1 for the
others) without moving the games' random streams, so asking for it never changes a game.

## Reward and discount

The reward is the placement reward when the seat's episode ends (1st = 1, 8th = -1) and 0
otherwise; masked sampling never takes an illegal action. A game is about 100 to 150 decisions
of the learning seat, so the default discount is per decision, `gamma = 0.999`, with
`lambda = 0.95`.

## Patches and checkpoints

A checkpoint records the observation size, card vocabulary (`N_CARDS`) and action count it was
trained with, and `load_checkpoint` refuses one that does not match the current build. A patch
that adds cards or observation features therefore needs a new run (or a manual transfer of the
weights); new cards are appended to the card table, so the embedding rows of the existing cards
keep their meaning.
