# Board-conditional pick rates (`taverngym.pick`)

Issue #17: estimate `P(buy | warband, hand, Tavern)` from replays, and check whether card
embeddings learned by metric learning on co-picked cards help when the replays cover few of
the possible boards.

```bash
python -m taverngym.replay extract REPLAYS runs/replays.npz
python -m taverngym.pick experiment --data runs/replays.npz --out runs/pick-exp
python -m taverngym.pick pretrain --data runs/replays.npz --out runs/pick/encoder.pt \
    --json runs/pick/pretrained.json
python -m taverngym.pick export --data runs/replays.npz --out runs/pick/pick_model.json
python -m taverngym.pick neighbours runs/pick/pretrained.json runs/pick/pick_model.json \
    --data runs/replays.npz --out runs/pick/neighbours.md --csv runs/pick/neighbours.csv
```

`export` trains one model (`pre_ft` by default) on every game, fits a softmax temperature on
the 15% of games held out for early stopping, and writes the weights and every card's
embedding as JSON (`taverngym/pick/export.py` documents the format; `export.score` is a numpy
reference). tavern-workbench loads that file to show pick probabilities in its Tavern.
`neighbours` lists the five nearest pool cards of every pool card in one or more embeddings.

`experiment` writes `results.json` (one row per split, training fraction and variant) and
`summary.md` (the tables). It runs on a CPU in about half an hour for 200 games.

## Model

- **Card encoder**: `e(card) = f(attributes) + r(card id)`. The attributes are the engine's
  static card features (`taverngym.card_static`: kind, Tier, stats, types, keywords, mechanics)
  and a bag of words from the card text. `r` starts at zero and has an L2 penalty, so a card
  seen rarely stays close to what its attributes say. Golden cards use their normal card.
- **Pick model**: a softmax over the cards that can be bought. The warband and the hand are
  pooled as sets (their order does not matter), joined with turn, Health, Gold, Tier and lobby
  types into a context `h`; a card's score is `g(e) . h + w . e`.
- **Metric learning**: InfoNCE. Positive pairs come from `POSITIVE_SOURCES`
  (`taverngym/pick/data.py`): `board` (cards on the same end-of-turn warband) and
  `buy_context` (a bought card and the warband it was bought for). Negatives come from
  `NEGATIVE_SOURCES` (`taverngym/pick/metric.py`): `lobby_tier` draws pool cards of the
  lobby's types within one Tier of the positive, by frequency^0.75.

`--negatives` also takes `in_batch` (the other pairs of the batch are the negatives, as in the
Multiple Negatives Ranking Loss) and combinations joined with `+` (`in_batch+lobby_tier`).

`python -m taverngym.pick stability --data runs/replays.npz --out runs/pick/stability` splits
the games in two halves, pretrains on each and reports how many of each card's five nearest
cards come back (overlap@5), by how often the card was bought, for every negative source and
for the `attr_id` and `id`-only encoders.

To compare another source (for example opponents' warbands as positives, or cards left in the
Tavern as weak negatives), add a function to one of these dictionaries and pass its name with
`--positives` / `--negatives`.

## Variants

| variant | card representation |
| :--- | :--- |
| `pop` | one logit per card, no context (popularity corrected for what was offered) |
| `attr` | `f(attributes)`, learned with the pick model |
| `id` | `r(card id)` from a random start (like the policy's embedding today) |
| `attr_id` | `f + r` from a random start |
| `pre_frozen` | `f + r` pretrained by metric learning on the training games, then frozen |
| `pre_ft` | the same, fine-tuned at a tenth of the learning rate |

Splits: random held-out games (20%, five seeds) and held-out archetypes (all games whose last
warband is mostly one type). Each split is trained on 25%, 50% and 100% of its training games.
Metrics on the held-out buys: NLL, top-1 / top-3 accuracy, expected calibration error, and
the NLL on buys of cards bought fewer than five times in training.
