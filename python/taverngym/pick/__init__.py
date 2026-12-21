"""Board-conditional pick rates from replays, with card embeddings learned by metric learning
(Issue #17).

    python -m taverngym.pick pretrain --data runs/replays.npz --out runs/pick/encoder.pt
    python -m taverngym.pick experiment --data runs/replays.npz --out runs/pick-exp

- `cards.CardTable`: static card attributes (`taverngym.card_static`, text tokens) per
  embedding index, the normal form of Golden cards, the pool cards used as negatives.
- `data`: buy decisions (shop, warband, hand, turn, tier, Gold, lobby types) and the positive
  pairs for metric learning, from a `taverngym.replay extract` file.
- `model.CardEncoder`: e(card) = f(attributes) + r(card id); `model.PickModel`: P(buy slot i |
  warband, hand, shop) as a choice among the cards offered.
- `metric.pretrain`: InfoNCE on co-picked cards, negatives drawn from the same lobby types
  and Tavern Tier band.
- `experiment`: compares pick models (popularity, attributes only, ids only, attributes + ids,
  pretrained frozen / fine-tuned) on held-out games and held-out archetypes, with learning
  curves over the number of training games.
"""
