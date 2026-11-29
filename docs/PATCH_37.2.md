# TavernGym 37.2 update (in progress)

[Back to AutoTavern](../README.md)

Work toward Hearthstone Battlegrounds **37.2** (Season 15, released 2026-12-01). The card data
for 37.2 is not in the table yet; this page lists the engine changes made so far.

## Card table

- `CardId` is a `u32`: the low 16 bits are the table index (up to 65,536 cards), bits 16-19
  mark owned instances. Every existing card keeps its index. The layout is part of
  `CardDb::fingerprint`; a save written with this card table in the old `u16` layout (such as
  the released TavernBench states) still loads through `Game::from_json`, which moves its card
  ids to the new layout. Saves from any other table are refused.
- `tools/gen_carddb.py --base crates/taverngym/data/cards.json --overlay tools/overlays/<patch>.json`
  applies a patch overlay without the resource bundle. An overlay's `new_cards` are appended
  after every existing card.

## Keywords and mechanics

- **Resilient** (`Kw::RESILIENT`, card keyword `RESILIENT`): a minion that is attacked takes
  half of the attacker's hit, rounded up (`combat::resilient_damage`). Cleave splash, the hit it
  takes back when it attacks and other damage are not reduced. The keyword name in the client
  data is not known yet; `RESILIENT` is a placeholder until the 37.2 data is available.
- **Bonus Keywords**: Resilient replaces Stealth (`Kw::BONUS`, `content::BONUS_KWS`,
  `demons::bonus_keywords`).
- **Mission**: `Script::mission = Some((goal, reward))`. A card's hooks report progress with
  `Ctx::mission_progress`; the reward runs once, when the goal is reached. Progress made in
  combat is kept on the warband. Simulator convention until the server's rule is known: a
  Golden made from a triple keeps the furthest progress of its parts and stays complete if any
  part completed its Mission. `Minion::mission` / `mission_done` hold the state;
  `debug::minion_json` shows it as `mission`.

## Interface

- Each minion block of the observation adds one keyword value (Resilient) and two Mission
  values: 3,497 floats per observation instead of 3,227. Models trained on the 37.0.2 layout
  need retraining or an adapter. The action space (245) and card indices (124) are unchanged.
