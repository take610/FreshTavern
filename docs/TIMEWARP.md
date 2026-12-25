# Timewarp

The Timewarped Tavern is the global system of patch 34.2, back since 37.2: on a visit, a player
buys Timewarped cards with Chronum instead of Gold. The page describes patch 37.2.2. Sources: the
official patch notes 34.2 and 37.2, the Battlegrounds Developer Insight of 2025-12-01 (official
forum topic 154893), the client data 37.2.2.260263, and 227 replays of client 37.2.0.258741 with
445 visits. Where the replays and the Developer Insight differ, the replays win. Where every
source is silent, the simulator makes its own choice, marked "assumption" below. Code:
`crates/taverngym/src/content/timewarp.rs`.

## When a visit happens

- The global system is off by default (`timewarp_enabled = false`), although the live game has it:
  models and comparisons so far were trained without it. When it is on, every player visits the Minor Timewarp on turn 6
  and the Major Timewarp on turn 9 (`timewarp_turns`, default `[6, 9]`).
- Two heroes visit whatever the setting (extra visits when the system is on): Morchie (Warped
  Conflux: "On Turn 5, visit the Minor Timewarp") and Murozond, Unbounded (Alternate Timeline:
  "On Turn 8, visit the Major Timewarp"). A player who gains one of these Hero Powers later still
  visits on that turn, or not at all if that turn has already started (assumption).

## Card pool

The Minor Timewarp offers the Tier 3 Timewarp cards, the Major Timewarp the Tier 5 ones:

| | Minor | Major |
| --- | --- | --- |
| Minions | 74 | 89 |
| Spells | 10 | 15 |
| Second Hero Powers ("Power of ...") | 14 | none |

The pool is the 37.2 patch notes' list, except:

- Timewarped Thief and Master Thief ("Discover a minion from your warband last game"): a
  simulated game has no previous game. (Thief came in 15 of 218 Major visits of the replays.)
- Timewarped Secrecy: it costs 3 Chronum, and no visit of the replays has a card for 3.
- Timewarped Looter, banned since 2026-12-11 (official forum topic 151289).

Each pool card has these attributes from client tags (`CardDef` fields in
`crates/taverngym/src/cards.rs`, stored in `data/cards.json`). `tools/timewarp_tags.py` reads them
from the client's `CardDefs.xml` into `tools/overlays/37.2.2.timewarp.json`:

| Field | Meaning |
| --- | --- |
| `tw_types` | Types the card is tied to for offers; can differ from its own type (Timewarped Graverobber, no type: Undead; Timewarped Greenskeeper, a Dragon: none) |
| `tw_open` | Offered to players who don't collect its type too, and every card without a type but three (see below) |
| `tw_weight` | Offer weight, 100 by default (Timewarped Astrogill: 400; Clan Trainer, Story: 50) |
| `tw_min_minions` | Minimum warband size: 4 for Timewarped Mothership, Recycler and Geomancer |
| `tw_menagerie` | Needs minions of three different types: Timewarped Nalaa, Mythrax, Amalgadon, Phalanx |

## A visit

- It opens at the start of the turn, before the normal recruit phase, as a pending choice
  (`Pending::Timewarp`) with `timewarp_chronum` Chronum (default 2, from the 34.2 notes). The
  player takes a card or leaves; all other actions wait until the visit ends.
- Cards cost Chronum only (1 or 2), never Gold. "Casts When Bought"
  spells are cast at once (a "Power of X" spell gives that Hero Power as a second one); other
  cards go to the hand, or wait for a free slot if it is full. The board, hand and Hero Power do
  not work inside the visit, so purchases trigger no "after you buy" effects.
- After a purchase the choice shows only the cards the rest of the Chronum still buys.
- The visit ends when no remaining card is affordable or the player leaves (the last option).
  Unspent Chronum is lost (assumption); only Timewarped Investment carries Chronum over. No visit
  opens if no card can be offered.

## Offer rules

A card can be offered only if:

1. it is in this visit's pool (Tier 3 for Minor, Tier 5 for Major) and costs 1 or 2;
2. when tied to types, one of them is in the lobby;
3. it is open to everyone (`tw_open`), or the player is "in" one of its types: at least 2 minions
   of that type (Minor) or 3 (Major) across warband and hand (`timewarp_type_min`, default
   `[2, 3]`; a minion of all types counts for every type). A player is always "in" their hero's
   associated type and their most common type. Without any typed minion this rule is off
   (Eternus's visit on turn 1 in the replays);
4. the warband has `tw_min_minions` minions, and three types for a `tw_menagerie` card;
5. it meets the card conditions of the Developer Insight and 37.2.2: Timewarped Lei needs a hero
   with a Buddy and Murk-Eye a Battlecry minion on the board; Saurolisk is not for N'Zoth;
   Skipper, Clan Trainer and Future Fighter are not for some heroes (`card_ok`);
6. for a second Hero Power: the player has a single Hero Power, the offered one is not it, and it
   belongs to a hero in this lobby's hero pool.

Three cards without a type are not open: Timewarped Telescope, Phalanx and Rite of Atrocity. No
turn 6 or 9 visit of the replays has them; only Discovers and visits without a warband do.

The five cards are 3 minions and 2 non-minions, two costing 2 and then three costing 1. This
holds in all 445 visits. The simulator fills them in this order:

- Minor: one second Hero Power if one is eligible, and one spell costing 1 (two without a Hero
  Power). Major: one spell costing 1, and one costing 1 or 2 with the same chance.
- One minion tied to the most common type: the lobby type with the most minions across warband and
  hand (ties random).
- Two more minions among all eligible ones, at most one card per type besides the most common one.
- Every draw goes by `tw_weight`, without repeats.

The rules rebuilt from the replay positions give these shares of visits, by number of minions tied
to the most common type:

| | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Minor, replays (170 visits) | 8% | 62% | 28% | 2% |
| Minor, simulator | 0% | 72% | 26% | 3% |
| Major, replays (204 visits) | 5% | 37% | 46% | 11% |
| Major, simulator | 0% | 44% | 46% | 10% |

(Visits with a single most common type. The visits with none are not explained.)

## Special cards

- Timewarped Investment ("Gain 1 extra Chronum at your next Timewarp") is offered, by the
  simulator's choice, only in Minor visits of the global system, to save a Chronum for the Major.
- Timewarped Jungle King and Timewarped Tamuzo: the Developer Insight's condition "summoned a
  minion in the previous combat" is not implemented; only the Beast rule applies (assumption).
- Discovers from the Timewarp (Timewarped Morchie, Revelation, Beanstalk, Murozond, Timeworn
  Candelabra) show any card of the lobby's types, whatever the player collects, never a second
  Hero Power (replays of Morchie and Revelation).
- Timewarped Scroll turns into a random 2-Cost Minor card as soon as it is bought, since the visit
  comes before the start of the turn, and again each turn it stays in hand (replays).
- Eternus ("Skip your first turn to visit the Major Timewarp instead") has no Hero Power script yet.

## Scripts, interface and settings

Every pool card is scripted (`content/tw_*.rs`, second Hero Powers in `content/hero_powers.rs`;
tests in `crates/taverngym/tests/tw_*.rs`). Where text is silent, untiered random Gets and
Discovers are capped at the Tavern Tier and non-permanent combat buffs last for that combat only.

The observation shows a pending choice of kind "timewarp" (the cards with their Chronum costs,
then "leave") and a global feature with the Chronum of the open visit, or else the Chronum saved
for the next. Turning the system on changes neither the observation size nor the action space.
Replays give the same choice (`taverngym.replay`, kind "timewarp"); data extracted before that
has these picks as Discovers and must be extracted again. `DebugCmd::OpenTimewarp { p, major }` (`src/debug.rs`) forces a visit.

| Field | Default | Meaning |
| --- | --- | --- |
| `timewarp_enabled` | `false` | Every player visits on `timewarp_turns` |
| `timewarp_turns` | `[6, 9]` | Turns of the Minor and Major visits |
| `timewarp_chronum` | `2` | Chronum received at each visit |
| `timewarp_type_min` | `[2, 3]` | Minions needed to be "in" a type (Minor, Major) |

Enable it through the rules config, e.g. `taverngym.BatchEnv(8, config={"timewarp_enabled": True})`
or, in training, `--rules '{"timewarp_enabled": true}'`.
`experimental_mode` (off by default) also turns visits on, with other opt-in systems, and keeps
Chronum between visits; this page covers the default rules.
