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
- `tools/blizzard_cards.py fetch` saves the official Battlegrounds card library
  (hearthstone.blizzard.com, en-us and zh-cn) to `tools/snapshots/blizzard.json`;
  `tools/blizzard_cards.py overlay` turns that snapshot into `tools/overlays/37.2.json`. Cards are
  matched by `dbf`. A card the table lacks becomes a new card with the provisional id
  `DBF_<dbf>` until the client data with its real id is out. Known cards get their
  Attack, Health, Tier, Cost, text and new keywords (Resilient, Mission).
- The library leaves out numbers it fills in at runtime ("Give a minion + /+ ."). A text
  that differs from the table's only there is not a change; a changed text with such gaps is not
  applied and is listed in `tools/overlays/37.2.review.json`.
- Only the minion pools are taken from the library as they are. The hero, spell, trinket and
  timewarp lists there ignore the Naga rotation and bans (they show Queen Azshara while no Naga
  minion is in the pool), so a known card they list that our pool leaves out is held in the
  review file instead of added. Removals and new cards are applied.
- The snapshot of 2026-11-29 gives 300 new cards and 126 changed ones; minion pool +41/-114
  plus 67 new. The overlay is not yet applied to `cards.json`: applied, 39 Rust tests that pin
  37.0.2 numbers or the scripts of changed cards fail, so the table moves to 37.2 together with
  those script updates.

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
