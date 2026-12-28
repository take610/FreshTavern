# TavernGym 37.2.2 update

[Back to AutoTavern](../README.md) · [37.2 update](PATCH_37.2.md)

Hearthstone Battlegrounds **37.2.2** (2026-12-10) is the live patch. 37.2.1 (2026-12-07) changed
only rules and fixed bugs. The card table (`meta.server_patch` 37.2.2) and the card scripts now
follow 37.2.2.

## Card table

- The official card library still shows 37.2 values, so the 37.2.2 changes come from the
  hsbg.cards patch notes. `tools/hsbg_notes.py fetch 37.2.2` saves them to
  `tools/snapshots/hsbg_37.2.2.json` (each change as `Field: old → new`, plus the new text).
- `tools/hsbg_notes.py overlay 37.2.2` matches cards by name against the 37.2 table kept in
  `tools/snapshots/cards_37.2.json.gz`, checks every old value against it, and writes
  `tools/overlays/37.2.2.json`: 231 cards change (Tier, Attack, Health, Cost, text, keywords,
  Hero armor). Leyline Surfacer and Air Baller return to the minion pool (241 minions).
- Golden cards get doubled stats. Their texts follow the normal text where each number keeps
  its relation to the old Golden text (same or doubled). The 30 Golden texts this can't decide
  are written by hand in `tools/overlays/37.2.2.manual.json`; they are listed in
  `tools/overlays/37.2.2.review.json`.
- Chinese texts get the new numbers when only numbers changed; otherwise they are left empty.
- `tools/overlays/37.2.2.timewarp.json` holds the offer rules of the Timewarp cards from the client
  data, five returning cards the 37.2 overlay had held back and the ban of Timewarped Looter
  ([TIMEWARP.md](TIMEWARP.md)). Attack, Health, Cost and Tier of every Timewarp card agree with
  the client data 37.2.2.260263.
- `tools/gen_carddb.py` applies 37.0.2, 37.2, 37.2.manual, 37.2.2, 37.2.2.manual and
  37.2.2.timewarp.

### Fixes to the 37.2 builder

Checking the notes' old values against the 37.2 table found two gaps in `tools/blizzard_cards.py`:
new Timewarp minions got cost 3 instead of their Timewarp cost, and Hero armor was never
updated. Both are fixed and `tools/overlays/37.2.json` is regenerated (only costs, plus C'Thun's
armor 20 → 12, change).

## Card scripts

Every changed number used by a script follows 37.2.2 (each change is marked `37.2.2` in the
source). Changes that alter behavior:

- Humming Bird gives all your minions Attack, not only Beasts (`SideState::atk_aura`).
- Ashen Corruptor and Distractor gain the new stat bonuses; Reverberating Rumbler can target any
  friendly minion; Dauntless Defender is now Activate (1) on another friendly minion.
- Greymist Watcher counts damage it deals (goal 15); Cannoneer checks Attack 6 or more.
- Geopriestess and Earthsong skip themselves; Sin'dorei Straight Shot also removes Reborn and
  Resilient.
- Cage Gnawer has Avenge (3) casting Goldrinn's Blessing; Spawn of N'Zoth gives only peak Attack;
  Recyclebot gives 2 Satellites (Golden: 2 Golden ones); Soldier returns in combat.
- Sr. Scout's cap is 7 when Tier 7 is open; Timewarped Zerus can't become Sr. Scout or a Mission
  minion.
- Tumultuous Growth can't be cast at random (Yogg, Untamed Sorcery, random spells).

## Rules (37.2.1 and 37.2.2)

- Timewarped Clan Trainer and Skipper are not offered with a Hero Power from Voone, Reno, Zerek,
  Eternus, Morchie or Sylvanas.
- Timewarped Future Fighter is not offered with a Hero Power from Voone, Reno, Zerek, Sylvanas,
  Gallywix, Millhouse, Flurgl, Kael'thas or Sindragosa.
- Power of Sylvanas is not offered when Aberrations are in the lobby.
- A Timewarp Hero Power (Double Time) is not offered when you already have it.

## Checked against replays

160 human games were replayed one action at a time: each position was loaded into the engine, the
human's action was applied, and the minions' total stats were compared with the next position in the
replay. Part of the remaining gap is state that replays don't show (this-game counters, random
targets). Fixed because of it:

- Goldrinn's Blessing gets "your Tavern spells give an extra" bonuses (matches 179 of 198 casts;
  64 before).
- Arcane Absorption rounds half the stats up (142 of 142; 71 before).
- Drakkari Enchanter doubles the end of turn effects that Timewarped Engineer triggers (the cards
  gained match in the replays). Efficient Engineer has the same rule by analogy: no replay shows it.

Played spells now match in 89.1% (86.3% before), all compared actions in 94.7% (94.2%).

## Guesses

- The Golden numbers of "improve" effects (Eclectic
  Shaman, Nether Drake, Land Upheaver) assume the Golden card doubles them.

## Not implemented

- Duos rules (Timewarped Voidpriest ban, Voidpriest Cloner, Duos armor): Duos is not simulated,
  and the table has no Duos armor field (22 Heroes, listed in the review file).
- Merciless Warden / C'Thun and Buttons / Empowered Mirror interactions.
- 37.2.2 bug fixes that depend on engine paths the simulator doesn't model the same way:
  Amalgam of the Deep with Hooktusk, Huhuran with Rally and Deathrattle, Ruthless Pursuer
  discounts after Freeze, Efficient Engineer with Timewarped Murk-Eye.
