# Reinforcement learning

[Back to AutoTavern](../README.md) · [TavernGym](TAVERNGYM.md) · [Findings so far (Japanese)](FINDINGS.md)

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
`RulesConfig` fields; they are kept in the checkpoints (in `config`), and `eval` and `trace`
play a checkpoint under them unless given `--rules` themselves (`--rules '{}'` for the default
rules), with a warning when the rules given differ from the training ones. `--controlled 0 1 2 3 4 5 6 7` trains by self-play, one network playing
every controlled seat. `--resume runs/ppo/latest.pt` (or `--resume auto`) continues a run with
its optimizer.

Each run directory gets `config.json`, `log.jsonl` (one line per iteration: placements of the
episodes that finished, losses, KL, explained variance, timings) and checkpoints: `latest.pt`
every `--save-every` iterations, a kept `iterNNNNN.pt` every `--keep-every`, `best.pt` (with
`--eval-every`) and `final.pt`.

Every command takes `--device`: `auto` (the default) uses the first CUDA GPU when PyTorch sees
one and the CPU otherwise; `cpu`, `cuda` or `cuda:1` choose explicitly.

## Long runs on a GPU

The simulator always runs on the CPU (`--env-threads` Rust threads); the GPU runs the network,
for the actions of the rollout and for the PPO update. On a 4-core CPU without a GPU the
update of the default network takes about twice as long as the rollout that fed it
(`python -m taverngym.rl bench`), so moving the network to a GPU can cut an iteration to
between a half and a third of its time there, and the batch can then grow with the CPU's
cores.

### Windows with an NVIDIA GPU

Python is managed with [uv](https://docs.astral.sh/uv/). Install once: uv
(`winget install astral-sh.uv`), the NVIDIA driver, Rust (`winget install Rustlang.Rustup`) and
the Visual Studio C++ build tools (`winget install Microsoft.VisualStudio.2022.BuildTools
--override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`).
Then, from the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_windows_gpu.ps1
.venv\Scripts\Activate.ps1
python -m taverngym.rl device      # names the GPU; exits with 1 if PyTorch cannot use it
```

[setup_windows_gpu.ps1](../tools/setup_windows_gpu.ps1) installs the Python of
[.python-version](../.python-version) with `uv python install`, makes `.venv` with `uv venv`,
installs the CUDA build of PyTorch that matches the driver (`uv pip install torch
--torch-backend auto`, trying other variants if that one cannot see the GPU), builds the engine
with `uv pip install -e ".[rl,test]"` and checks the GPU. `-Cuda cu128` forces a CUDA variant
and `-Python 3.13` another Python.

PyPI's Windows wheel of PyTorch is CPU-only, so do not run `uv sync` or a plain `uv run` in
this environment: they would resolve `torch` from PyPI and replace the CUDA build. Activate
`.venv` and call `python`, or use `uv run --no-sync python -m taverngym.rl ...`.

### Choosing the batch

```bash
python -m taverngym.rl bench --games 64 128 256 512
```

prints decisions per second for each `--games` and `--env-threads` (default: half and all of
the logical CPUs) and the time of one PPO update on the same batch. Take an `--env-threads`
near the number of physical cores and the smallest `--games` past which decisions per second
stop growing; one iteration then holds `games x steps` transitions. Keep `--minibatch` near a
sixteenth of that, so an epoch is still sixteen gradient steps.

### A run

```bash
# 1. Imitation, larger batches than the CPU default
python -m taverngym.rl bc --run runs/bc-gpu --iters 400 --games 256 --env-threads 12 --minibatch 4096

# 2. PPO: evaluation against the bots every 50 iterations on fixed lobbies, best.pt kept,
#    learning rate falling linearly to 0
python -m taverngym.rl ppo --run runs/ppo-gpu --init runs/bc-gpu/final.pt --critic-warmup 20 \
    --iters 5000 --games 256 --env-threads 12 --steps 128 --minibatch 2048 \
    --eval-every 50 --eval-episodes 512 --anneal-lr

# 3. After a stop (Ctrl+C, a reboot, Windows Update): the same command with --resume auto
python -m taverngym.rl ppo --run runs/ppo-gpu --resume auto --iters 5000 --games 256 \
    --env-threads 12 --steps 128 --minibatch 2048 --eval-every 50 --eval-episodes 512 --anneal-lr

# 4. The final comparison, on more lobbies than the periodic evaluation
python -m taverngym.rl eval runs/ppo-gpu/best.pt --episodes 2000
python -m taverngym.rl eval bot --episodes 2000
```

The scripted bot places 4.5 on average by symmetry, so `eval_mean_placement` under about 4.4
on 512 episodes (the standard error is about 0.1) is the first sign of a policy that beats it.
`python -m taverngym.rl plot runs/ppo-gpu` draws the log as `runs/ppo-gpu/plot.png` (evaluation
against the bots, training placement, entropy, KL, explained variance, seconds per iteration);
`--watch 60` shows it in a window redrawn every minute, and several run directories are drawn
on the same panels for a comparison. Follow a run with
`Get-Content runs\ppo-gpu\log.jsonl -Wait -Tail 3` in PowerShell (or
`tail -f`); the lines also carry `rollout_s` and `update_s`, which say which half to speed up.
`--resume auto` takes the run's `latest.pt` (written every `--save-every` iterations, 50 by
default) with its optimizer, iteration count and best evaluation; the learning-rate schedule
follows the iteration count, so give the same `--iters`.

Two guards keep an engine bug from stopping a run. An effect that runs away (more than 262,144
engine entry points in one action or one combat; ordinary games stay under 4,096) costs only its
game: the game ends with placement 0, counts under `stopped` in the log, and is written to a
`taverngym-guard-*.json` file (directory `TAVERNGYM_GUARD_DIR`, at most 20 files per process) so
that the card can be fixed. If an iteration still takes longer than `--stall-exit` seconds (1,800
by default, 0 = never), the process writes its stacks to `stall.txt` in the run directory and ends
with exit code 1. To go on from the last save by itself, start the run in a loop; in PowerShell,
with `--resume auto` in `$cmd`:

```powershell
foreach ($try in 1..3) { python @cmd; if ($LASTEXITCODE -eq 0) { break } }
```

On Windows, keep the PC awake during a long run (Settings > System > Power, or
`powercfg /change standby-timeout-ac 0` while plugged in) and leave Windows Update's active
hours covering it; a stop costs at most `--save-every` iterations.

## Learning from compared actions

`improve` starts from a trained checkpoint and judges late decisions on the spot instead of by the
end of the game: each of the likeliest actions is tried, the policy plays the turn out a few times
from there, and the network moves towards the actions that left the better warband (total stats
and the critic's value; `python/taverngym/rl/improve.py` has the details, FINDINGS F25 and
F27 the results). `--duels 8` scores turns 9 and later by fights against the warbands human games
had on that turn, instead of by the stats (F34). `--horizon 2` plays two more turns before it
scores where a Tavern upgrade is legal: without it the policy gives up Tavern upgrades, which make this turn's warband weaker (F35,
F36, F37). A round takes several times as long. The critic is the one of the starting checkpoint
(or `--critic`) and does not count unspent Gold. To go on from an earlier run in a new directory,
give the critic that run had: `--init runs/a/final.pt --critic runs/ppo/final.pt` (F33).
Watch the placements, not `gain`: a flaw in the score shows as a rising gain with falling places.

```bash
python -m taverngym.rl improve --run runs/cmp --init runs/ppo/final.pt --boards boards.json --hours 3
```

A round collects `--labels` decisions, trains on the last `--keep-rounds` rounds and writes
`latest.pt` and `roundNNNN.pt`. `--resume auto` goes on from `latest.pt`; the collected decisions
are not saved, so the first round after it trains on its own ones only.

The critic only knows the games it was trained on, and `improve` stops gaining when its policy has
moved away from them (F39, F40). `critic` plays games of the current policy and teaches a copy of the
critic how they end; go on with `improve --init runs/cmp/final.pt --critic critic.pt`:

```bash
python -m taverngym.rl critic --policy runs/cmp/final.pt --critic runs/ppo/final.pt --boards boards.json --out critic.pt
```

Give `eval` `--temperature 0.25` to measure a policy near its best. Training keeps a policy
exploring, and the unlikely actions it draws cost it places (F25); use one setting for all the
checkpoints of a comparison.

## Watching a game

`trace` records one game of a policy, decision by decision, for
[Tavern Workbench](https://github.com/take610/tavern-workbench)'s agent tab:

```bash
python -m taverngym.rl trace runs/ppo/final.pt --seed 7 --out traces/ppo-seed7.json
python -m taverngym.rl trace runs/ppo/final.pt --seed 7 --greedy --out traces/ppo-seed7-greedy.json
python -m taverngym.rl trace bot --seed 7 --out traces/bot-seed7.json   # the scripted bot, for comparison
```

The policy plays `--seat` (0) against seven scripted bots, under the rules the checkpoint was
trained with unless `--rules` is given. The trace holds the seed, the rules played and the journal of every seat's actions, so the game can be rebuilt at any decision, and for
each decision of the policy: the turn, Health, Tier and Gold, the action with a readable label,
the probability of every legal action, the value estimate (as an expected placement), the
policy's entropy, and the action the scripted bot would have taken in the same position.
Sampling is seeded (`--policy-seed`, default `--seed`), so a trace is reproducible. See
[trace.py](../python/taverngym/rl/trace.py) for the format.

## Imitation from replays

Real games recorded as HSReplay XML (one `.xml` or `.xml.zip` per game, as Hearthstone Deck
Tracker and Firestone save them) can replace or complement the bot as the teacher:

```bash
# Decisions of the recording player -> observations, legal masks and actions
python -m taverngym.replay extract replays/ replays.npz --index replays/index.csv --modes battlegrounds

# Supervised training, a tenth of the games held out for validation accuracy
python -m taverngym.rl bc-replay --data replays.npz --run runs/bcr --epochs 20
python -m taverngym.rl eval runs/bcr/best.pt --episodes 500
python -m taverngym.rl ppo --run runs/ppo-r --init runs/bcr/best.pt --critic-warmup 20
```

`--arch tokens` trains the network that reads the cards one by one
(`taverngym.rl.tokens`) instead of the MLP; `ppo`, `eval` and the rest read the architecture from
the checkpoint. It matches the human's purchases far more often, though not yet by how they fit the warband
([FINDINGS.md](FINDINGS.md), F13),
and costs 15 to 20 times as much on a CPU: time it with `bench --arch tokens` before a long run.
`--card-pretrain 2000` (`tokens`) starts the card embeddings from metric learning on the training
games (`--card-pretrain-task pairs` or `masked`); `--card-relations` adds the types and mechanics a
card's text rewards to its attributes. `python -m taverngym.rl buys CHECKPOINT --data X.npz` measures
late-game purchases on the held-out games, with the warband swapped and by tribe (F23).

`--fit 0.5` adds a second task to its imitation ([fit.py](../python/taverngym/rl/fit.py)): buying
back a minion taken off a human's warband, among six, which makes its purchases follow the warband
(F15). `--fit-same-tribe` (0.7) is the share of the questions where all six are of one tribe; the
log carries `fit_acc` and `fit_same_tribe_acc` on the held-out games (1 in 6 by chance).
`--amp` (`ppo` and `bench`) runs its attention layers in bfloat16.
`--dropout 0.1` (imitation only) helps on this little data.

PPO soon unlearns what imitation taught and early rewards do not show, such as the Tavern
upgrades of the first turns. `--bc-kl` keeps it near the policy it started from: the loss gains
`--bc-kl` x KL(reference || policy), where the frozen reference is `--bc-ref` (default `--init`).

| Option | Default | Effect |
|---|---|---|
| `--bc-kl` | `0` | Weight of the term; `0` turns it off. |
| `--bc-kl-turns` | `0` | Apply it to turns 1 to N only, and leave the later game to PPO; `0` is the whole game. |
| `--bc-kl-decay` | `0` | Bring the weight linearly to 0 at iteration N; `0` keeps it constant. |
| `--bc-ref` | `--init` | The reference checkpoint. Give it (or `--init`) again with `--resume`. |

The log carries `bc_kl` (the divergence of the policy that played the batch, over the turns the
term applies to) and `bc_kl_coef`.

[replay.py](../python/taverngym/replay.py) follows the entity tags of the log, takes a snapshot
of the recording player at each `<Options>` (hero, Health, Tier, Gold, warband, hand, Tavern) and
reads the decision from what happened before the next one: buy, sell, play (with the position
the minion landed on), Magnetize, Activate, Refresh, Freeze, upgrade, Hero Power, a warband move,
or ending the turn; Discover, hero, Hero Power and trinket picks; and the target of a played
card or Hero Power, as a second decision after the play. `Game.from_snapshot` rebuilds each snapshot in the engine, so the observation
and mask are exactly what TavernGym produces. The opponents are the ones of the replay: hero,
Health, Armor, Tier, place, who fights next and who fought last, and the warband each brought to
its last combat against the player. The lobby's tribes, which the log does not state, are the five
the Tavern offered most over the game. The extra stats of Blood Gems, Tavern spells and minions
in the Tavern "this game", the Fodders waiting for the next Refreshes, the Tier of a Triple
Reward and countdowns ("5 left!") are read from the log. The rest (the pool, other "this game"
effects) comes from a template game with a new seed for each decision, so that a model cannot rely on it. Decisions whose action is not legal in the rebuilt position, or
whose position holds a card the table lacks, are dropped and counted in the extraction report.
Choose One modes and offers of several picks are not extracted.

The 37.2 cards are in the card table under provisional ids (`DBF_<dbf>`); `card_aliases.json`
(made by [tools/hsbg_ids.py](../tools/hsbg_ids.py) from the hsbg.cards API) maps the client ids
of replays to them.

## Components

| Module | Contents |
| :--- | :--- |
| [model.py](../python/taverngym/rl/model.py) | `ActorCritic`: a learned embedding per card slot, concatenated in slot order with the symlog-scaled features, an MLP trunk with LayerNorm, a masked policy head (245 logits) and a value head. Checkpoint save and load. |
| [rollout.py](../python/taverngym/rl/rollout.py) | `RolloutCollector`: per-slot trajectories and GAE. Slots need not act in lockstep (self-play, a seat knocked out while another acts); a reward arriving between two actions goes to the slot's last transition, and an open transition carries over to the next rollout. |
| [bc.py](../python/taverngym/rl/bc.py) | Behaviour cloning on the labels of `BatchEnv.bot_actions()`. |
| [bc_replay.py](../python/taverngym/rl/bc_replay.py) | Behaviour cloning on replay decisions, validated on held-out games. |
| [ppo.py](../python/taverngym/rl/ppo.py) | Clipped PPO with an early stop on KL, entropy bonus, value warm-up, periodic evaluation with a best checkpoint, linear learning-rate decay, resumption. |
| [evaluate.py](../python/taverngym/rl/evaluate.py) | Mean placement, top-4 and first-place rates for a checkpoint, the bot or a random policy. |
| [opponents.py](../python/taverngym/rl/opponents.py) | Human games and past checkpoints as opponents, and the schedule of their share. |
| [shaping.py](../python/taverngym/rl/shaping.py) | The potential of `--shaping`, the human stats per turn it compares with, and the price of Gold left over. |
| [gail.py](../python/taverngym/rl/gail.py) | `Gail`: the discriminator of `--gail`, which tells the policy's turns from a human's, and the summaries of turns it sees. |
| [growth.py](../python/taverngym/rl/growth.py) | Stats added in one turn from human positions, by the human and by a policy. |
| [actions.py](../python/taverngym/rl/actions.py) | Action kinds, the training limits on moves and Freeze (`training_rules`), the step penalty's actions, and `ActionStats`, the counts of each kind per turn. |
| [opening.py](../python/taverngym/rl/opening.py) | Upgrades, buys and Tier in the first turns, for human replays, a checkpoint or the bot. |
| [plot.py](../python/taverngym/rl/plot.py) | Panels of a run's `log.jsonl` (PPO, imitation or replay imitation), one colour per run. |
| [tokens.py](../python/taverngym/rl/tokens.py) | `TokenActorCritic` (`--arch tokens`): a token per card, self-attention, and each action scored from the cards it acts on. |
| [fit.py](../python/taverngym/rl/fit.py) | `FitTask`: which card belongs on this warband, the second task of `bc-replay --fit`. |
| [bench.py](../python/taverngym/rl/bench.py) | Rollout and update throughput for a range of `--games` and `--env-threads`. |
| [trace.py](../python/taverngym/rl/trace.py) | One game of a policy with its probabilities and values per decision, for Tavern Workbench. |

`BatchEnv.bot_actions()` returns the scripted bot's choice for every ready slot (-1 for the
others) without moving the games' random streams, so asking for it never changes a game.

## Reward and discount

The reward is the placement reward when the seat's episode ends (1st = 1, 8th = -1), minus the
step penalty below for each action; masked sampling never takes an illegal action. A game is about 100 to 150 decisions
of the learning seat, so the default discount is per decision, `gamma = 0.999`, with
`lambda = 0.95`.

### Rewards between the placements

`--shaping C` (default `0`) adds C x (gamma x phi(next) - phi(now)) to every decision, where phi is
a potential over positions ([shaping.py](../python/taverngym/rl/shaping.py)): Health and Armor,
Tavern Tier, the warband's stats against the human median of the turn, and minions in hand. It is
taken back at the end of the game, so it speeds up learning without changing which play is best.
`--growth-reward` is not of this kind and counts the stats too: do not use both.

| Option | Default | Effect |
|---|---|---|
| `--shaping` | `0` | Scale of the potential; `1` is meant for the placement reward. |
| `--shaping-weights` | `0.6 0.15 0.2 0.1` | Life (in 40s), Tier (in 6s), log(stats / target), minions in hand (in 10s). |
| `--gold-penalty` | `0` | Off the reward for each Gold left at End Turn. This one does change the aim: keep it small (`0.01`). |

Give `--critic-warmup` when starting from a policy, as the values to learn shift by phi. The targets
come from `python -m taverngym.rl targets replays.npz`.

### Playing like the human

`--gail C --gail-human human-turns.npz` pays for turns that look like the recorded human's
([gail.py](../python/taverngym/rl/gail.py)). A small network trained along with the policy tells
the two apart from a summary of each turn: the Tier, the warband's Tiers, tribe and Golden
minions, the Gold spent, earned and left, and the counts of refreshes, upgrades, buys, sells and
plays. The total stats are not in it. A turn is paid C x its log odds, less the policy's own mean on
turns of that number, spread over its decisions as the turn builds up.

```sh
python -m taverngym.rl turns replays.npz --out human-turns.npz   # from a taverngym.replay extraction
```

The log carries `gail_acc` (the share of turns told right; 0.5 is no better than chance).

## Wasted actions: moves and Freeze

With seven minions in the warband, 42 of the legal actions are moves, and pressing Freeze a
second time unfreezes the Tavern; neither advances the game, so an untrained policy spends many
decisions on them. Training (`bc` and `ppo`) therefore runs under these limits, set in
[actions.py](../python/taverngym/rl/actions.py):

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--turn-action-caps` | `20 25 30 35 40` | At most this many actions in turn 1, 2, ... (the last value for later turns); past it only End Turn and pending choices are legal (`RulesConfig::turn_action_caps`). `--turn-action-caps` with no value removes the cap. |
| `--freeze-presses` | `1` | Freeze presses per turn (`RulesConfig::freeze_presses_per_turn`): the Tavern can be frozen once and not unfrozen again. `0` keeps the game's 10. |
| `--step-penalty` | `0.001` | PPO only: subtracted from the reward of every action other than End Turn and a pending choice. |
| `--move-penalty` | `0` | PPO only: subtracted on top of it from the reward of every warband move. A policy making 5 moves a turn over 14 turns loses about one placement (2/7) at `0.004`. |

The caps leave room for the scripted bot's turns (its 99th percentile over 100 games is 8
actions in turn 1, about 20 by turn 7 and about 40 from turn 8 on; it rarely goes past 40). The two rule limits apply
to every seat of the training games, bots included, and to the periodic evaluation; a key set
in `--rules` wins over them. Both are written to the run's `config.json` (`effective_rules`)
and to every checkpoint (`rules`), so `eval` and `trace` play a checkpoint under them.

Each line of a PPO log carries `actions_per_turn` (choices left out), `moves_per_turn`,
`freezes_per_turn` and the share of every action kind (`act_move`, `act_freeze`, `act_buy`...)
of the rollout, and the same keys with `eval_` for the evaluation; `eval` prints them too, and
`plot` draws moves and freezes per turn. For the human reference, count a replay extraction:

```bash
python -m taverngym.rl actions replays.npz
```

## The opening turns

`opening` counts what a player does in the first turns: the share of games with a Tavern
upgrade, minions and Tavern spells bought, refreshes, sales and the Tier at the end of the turn.
The human curve is counted on the replay logs themselves, not on the extracted decisions:

```bash
python -m taverngym.rl opening replays/ --index replays/index.csv   # human games
python -m taverngym.rl opening runs/bcr/best.pt                     # imitation
python -m taverngym.rl opening runs/ppo-r/best.pt                   # after PPO
```

The checkpoints of `bc-replay` do not record rules: pass the `--rules` PPO uses to compare them
under the same caps. Extractions made before the upgrade price was read from the replay hold no
turn-2 upgrade at all (4 Gold against a price left at 5); extract the replays again before
training on them. Those made before the "this game" bonuses were read show them as 0.

## Stronger opponents

Seven scripted bots stop teaching anything once a policy beats them. Two kinds of opponents can
take their seats ([opponents.py](../python/taverngym/rl/opponents.py)): the warbands of human
games, and past checkpoints.

```bash
# The warband, Tier and "this game" bonuses the recording player ended each turn with,
# one replay in five held out for evaluation (--jobs N reads them with N processes)
python -m taverngym.replay boards replays/ boards.json --index replays/index.csv

# Mean placement when every opponent fields a held-out human game, or three in ten do
python -m taverngym.rl eval runs/ppo1/best.pt --boards boards.json
python -m taverngym.rl eval runs/ppo1/best.pt --boards boards.json --boards-share 0.3

# PPO against bots, human games and two seats of past checkpoints
python -m taverngym.rl ppo --run runs/ppo2 --init runs/ppo1/best.pt --critic-warmup 20 \
    --boards boards.json --boards-share 0.2 --past-policies runs/ppo0/best.pt runs/ppo1/best.pt
```

A seat that plays a human game ([recorded.rs](../crates/taverngym/src/recorded.rs)) takes the
recorded warband and minions in hand every turn and fights with them; its Health follows from its fights here. It does
not react, buys nothing from the shared pool, and keeps its last warband after the human's own
last turn, so placements against it compare policies but are not a rank among humans.

| Option | Default | Effect |
|---|---|---|
| `--boards` | none | The file of human games. Training draws from its `train` list; `--eval-every` also plays the `eval` list (`eval_boards_mean_placement`...) and picks `best.pt` on it. |
| `--boards-share` | `0` | The share of the bots' seats that field human games at the start (`boards_level` in the log). The weakest games are drawn first: the weakest quarter of the list at 0, all of it at 1. |
| `--boards-target` | `4.5` | Raise the share by 0.02 when the learner's mean placement over at least 200 games is better than this by more than 0.1, lower it when worse. `0` keeps it fixed. |
| `--past-policies` | none | Frozen checkpoints; each seat draws one per game. |
| `--past-seats` | `2` | The seats they play. |

A run resumed with `--resume` goes on from the share it had reached.

### Practice from human positions

A policy that never builds a strong warband never learns what to do with one. `--practice-share`
begins that share of the games in the middle, in the place of the human of a `--boards` game: hero,
warband, hand, Tavern, Gold, Health and bonuses at the first free decision of a turn (after the
Timewarp visit of turns 6 and 9), against opponents with the Health the replay shows that all
field human games. The reward is still the final placement, a few turns away instead of a whole
game.

| Option | Default | Effect |
|---|---|---|
| `--practice-share` | `0` | The share of the games that begin in the middle. They are shorter, so their share of the decisions is lower. |
| `--practice-turns` | `7 11` | The first and last turn to begin on; each turn is as likely. |

The log counts these games apart (`practice_mean_placement`...), and `--eval-every` adds held-out
ones (`eval_practice_mean_placement`...; `eval --practice 7 11` measures them alone). What a replay
does not give (the pool, the opponents' hands, counters of the hero) starts afresh.

Placements alone teach little there: against human warbands several times larger, a warband that
grows by a tenth places like one that does not grow. `--growth-reward C` (default `0`) adds C x the
change of log(1 + total stats of the warband) between two decisions, in every game: doubling the
warband is worth about 0.7 C, and one place is worth 0.29. Stats in hand count while a minion that
fights with them (Choral Mrrrglr, Diremuck Forager..., `HAND_PAYOFFS` in
[growth.py](../python/taverngym/rl/growth.py)) is in the warband. It changes what the policy aims for, so
keep it small. It also favours what grows the warband at once over Tavern upgrades: with
`--growth-from 9` only the decisions of turn 9 and later get it (default `1`: all).

Boards files made before the hands were recorded lack them: make them again.

`growth` shows what the practice is for: the stats a policy adds to a human's warband in one turn,
next to what the human added.

```bash
python -m taverngym.rl growth runs/ppo2/best.pt --boards boards.json
```

## Patches and checkpoints

A checkpoint records the observation size, card vocabulary (`N_CARDS`) and action count it was
trained with, and `load_checkpoint` refuses one that does not match the current build. A patch
that adds cards or observation features therefore needs a new run (or a manual transfer of the
weights); new cards are appended to the card table, so the embedding rows of the existing cards
keep their meaning.
