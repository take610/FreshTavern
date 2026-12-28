"""Decisions from Hearthstone Battlegrounds replays (HSReplay XML), for imitation learning.

    python -m taverngym.replay extract REPLAY_DIR out.npz            # every *.xml / *.xml.zip
    python -m taverngym.replay extract REPLAY_DIR out.npz --index REPLAY_DIR/index.csv \\
        --modes battlegrounds                                         # solo games only
    python -m taverngym.replay boards REPLAY_DIR boards.json          # recorded opponents

A replay logs the game state as entity tags and, at each decision of the recording player,
the options the client offered (`<Options>`). The parser keeps the entity state, takes a
`Snapshot` of the recording player at each decision (hero, Health, Tier, Gold, warband, hand,
Tavern) and reads the decision from what happened before the next one:

| replay | TavernGym action |
| :--- | :--- |
| `TB_BaconShop_DragBuy[_Spell]` on a Tavern card | buy that Tavern slot |
| `TB_BaconShop_DragSell` on a minion | sell that warband slot |
| Refresh / Freeze / Tavern upgrade buttons | refresh / freeze / upgrade |
| the Hero Power | hero power (slot 0) |
| a hand card played | play that hand card at the warband position it landed on, or Magnetize |
| a warband minion played (Activate) | activate it |
| a warband minion moved, nothing played | move it |
| the turn ended, nothing done | end turn |
| the card or entity picked at a `<Choices>` (Discover, hero, Hero Power or trinket offer) | choose that option |
| the target of a played card or Hero Power | choose that target, after the play |

Client card ids that the card table holds under a provisional id (the 37.2 cards, "DBF_<dbf>")
are mapped through `card_aliases.json`.

A Choices decision rebuilds the offer as the snapshot's pending choice, in the replay's order.
A target is the second half of a play: the engine plays the card or uses the Hero Power on the
rebuilt position, asks for the target as a pending choice, and the replay's target is found
among the offered ids (snapshot cards carry their replay entity ids). Choose One modes and
offers of several picks are not extracted. Each snapshot is rebuilt in the
engine (`taverngym.Game.from_snapshot`) to get the observation and legal mask TavernGym uses;
a decision whose action is not legal there (an effect the engine models differently, a card
the table lacks) is dropped and counted.
"""

import csv
import io
import json
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Hearthstone game tags (GameTag enum).
ZONE, CONTROLLER, ZONE_POSITION, CARDTYPE = 49, 50, 263, 202
ATK, HEALTH, DAMAGE, ARMOR, COST, PREMIUM = 47, 45, 44, 292, 48, 12
RESOURCES, RESOURCES_USED, TEMP_RESOURCES, TURN, HERO_ENTITY = 26, 25, 295, 20, 27
FROZEN, LEADERBOARD_PLACE, PLAYER_ID = 260, 1373, 30
TECH_LEVEL, NEXT_OPPONENT = 1377, 1360
# On the game entity: 2 during combat (1 in the Tavern), and 1 while the warbands are set up.
BOARD_VISUAL_STATE, COMBAT_SETUP = 1347, 3533
KEYWORD_TAGS = {
    "TAUNT": 190, "DIVINE_SHIELD": 194, "WINDFURY": 189, "STEALTH": 191, "POISONOUS": 363,
    "REBORN": 1085, "VENOMOUS": 2853, "MEGA_WINDFURY": 1366, "MAGNETIC": 849,
    "RESILIENT": 4983,
}
# On the player: the extra stats of Blood Gems and Tavern spells "this game". On a card: the
# first number its text fills in: what is left of a countdown, the Tier of a Triple Reward.
GEM_ATK, GEM_HP, SPELL_ATK, SPELL_HP = 1844, 2827, 3989, 3990
SCRIPT_DATA, SCRIPT_DATA_2, ATTACHED = 2, 3, 40
# Enchantments on the player that hold the extra stats of the minions in the Tavern.
SHOP_BUFFS = {"BG_ShopBuff": "tavern", "BG_ShopBuff_Elemental": "tavern_elemental"}
# Enchantments that hold an effect a spell gave a minion, by the spell's client id: Echoing Roar
# and Dragonstorm (the amounts gained at the end of each turn), Unholy Ritual.
SPELL_EFFECTS = {"BG28_814e": "BG28_814", "BG37_311e": "BG37_311", "BG37_900e": "BG37_900"}
# Cards that show how far a "this game" improvement by discards is, also when none is in sight.
DISCARD_CARDS = {"HSBG_GrowingOoze": ("growing_ooze", 1), "DBF_134609": ("tormentor", 1),
                 "DBF_134610": ("tormentor", 2)}
# The enchantment that counts the Fodders waiting for the next Refresh, and the two after it.
FODDER_QUEUE, FODDER_TAGS = "BG35_150pe", (SCRIPT_DATA, SCRIPT_DATA_2, 2889)
Z_PLAY, Z_HAND, Z_SETASIDE = 1, 3, 6
T_HERO, T_MINION, T_SPELL, T_HERO_POWER, T_BG_SPELL = 3, 4, 5, 10, 42
BLOCK_PLAY = "7"

N_POS, N_BOARD = 8, 7
A_END, A_REFRESH, A_FREEZE, A_UPGRADE, A_HERO_POWER = 0, 1, 2, 3, 4
A_CHOOSE = 30
# What opens a Timewarped Tavern visit: the turn 6 and 9 system and the Hero Powers of Murozond,
# Morchie and Eternus. Its options are cards to buy with Chronum, not a Discover.
TIMEWARP_SOURCES = {"BG34_BlackMarket", "BG34_HERO_000p", "BG34_HERO_004p", "BG37_HERO_301p"}
TIMEWARP_CHRONUM = 2  # received at each visit
INVESTMENT = "BG34_Treasure_300"  # 1 extra Chronum at the next visit
ENTITY_OFFSET = 1 << 30  # taverngym::replay::ENTITY_OFFSET
A_BUY, A_SELL, A_ACTIVATE, A_PLAY, A_MAGNETIZE, A_MOVE = 8, 16, 23, 46, 126, 196


_ALIASES = None


def card_id(client_id):
    """The card table's id for a client card id: the same, or its alias for cards the table
    holds under a provisional id (`card_aliases.json`, made by tools/hsbg_ids.py)."""
    global _ALIASES
    if _ALIASES is None:
        _ALIASES = json.loads((Path(__file__).with_name("card_aliases.json"))
                              .read_text(encoding="utf-8"))
    return _ALIASES.get(client_id, client_id)


def hero_id(client_id):
    """The table id of a hero, whichever skin the player uses."""
    return card_id(client_id.split("_SKIN_")[0])


_KINDS = None


def card_kind(card):
    """The card table's kind of a card id ("minion", "hero", "trinket_lesser"...), or None."""
    global _KINDS
    if _KINDS is None:
        import taverngym

        _KINDS = {c["id"]: c["kind"] for c in json.loads(taverngym.catalog_json())}
    return _KINDS.get(card)


_POOL_TRIBES = None


def lobby_tribes(snapshots, n=5):
    """The tribes of the lobby, which the client announces but the log does not: the `n` most
    common ones among the pool minions of one tribe that the Tavern offered over the game
    (other tribes only get in through rare effects). Fewer when fewer were seen."""
    global _POOL_TRIBES
    if _POOL_TRIBES is None:
        import taverngym

        _POOL_TRIBES = {c["id"]: c["races"][0] for c in json.loads(taverngym.catalog_json())
                        if c["kind"] == "minion" and c["in_pool"] and len(c["races"]) == 1
                        and c["races"] != ["ALL"]}
    offers = {c["entity"]: c["id"] for s in snapshots for c in s["shop"]}
    count = Counter(_POOL_TRIBES[c] for c in offers.values() if c in _POOL_TRIBES)
    return sorted(t for t, _ in count.most_common(n))


def choice_kind(cards):
    """The snapshot pending kind of an offer of `cards` (table ids), or None."""
    kinds = {card_kind(c) for c in cards}
    if kinds == {"hero"}:
        return "hero"
    if kinds == {"hero_power"}:
        return "hero_power"
    if kinds and all(k and k.startswith("trinket") for k in kinds):
        return "trinket"
    if kinds and kinds <= {"minion", "tavern_spell", "spell"}:
        return "discover"
    return None


def read_xml(path):
    """The XML text of a replay file (`.xml` or a zip holding one)."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".xml"))
            return z.read(name)
    return path.read_bytes()


class _State:
    def __init__(self):
        self.tags = {}
        self.card = {}
        self.main_player = None  # (entity id, playerID)
        self.tiers_bought = 0
        self.game = None  # entity id of the game
        self.scouted = {}  # playerID -> (turn, warband) of the last combat against it
        self.last_fight = None  # (playerID, own life, its life) as the last combat began
        self.last_result = (False, False)  # won, lost
        self.result_turn = 0

    def life(self, hero):
        """Health and Armor left."""
        return self.tag(hero, HEALTH) - self.tag(hero, DAMAGE) + self.tag(hero, ARMOR)

    def leaderboard(self):
        """The opponents' heroes on the leaderboard: {playerID: entity}. A hero that was
        replaced leaves the set-aside zone; combat uses copies in play."""
        me = self.main_player[1]
        return {d[PLAYER_ID]: e for e, d in self.tags.items()
                if d.get(CARDTYPE) == T_HERO and d.get(ZONE) == Z_SETASIDE
                and d.get(PLAYER_ID, me) != me and d.get(LEADERBOARD_PLACE) and e in self.card}

    def combat_starts(self):
        """The warbands stand on the board: remember what the opponent brought."""
        pe, me = self.main_player
        foe = next((d[PLAYER_ID] for d in self.tags.values()
                    if d.get(CARDTYPE) == T_HERO and d.get(ZONE) == Z_PLAY
                    and d.get(CONTROLLER) != me and d.get(PLAYER_ID, me) != me), None)
        if foe is None:
            return
        self.scouted[foe] = (self.tag(pe, TURN), [
            self.snap_card(e) for e in self.shop() if self.tag(e, CARDTYPE) == T_MINION])
        them = self.leaderboard().get(foe)
        self.last_fight = (foe, self.life(self.tag(pe, HERO_ENTITY)),
                           self.life(them) if them else 0)

    def opponents(self):
        """The seven others in playerID order, as the leaderboard shows them."""
        pe, _ = self.main_player
        out = []
        for pid, e in sorted(self.leaderboard().items()):
            health = self.tag(e, HEALTH) - self.tag(e, DAMAGE)
            turn, board = self.scouted.get(pid, (0, []))
            out.append({
                "hero": hero_id(self.card[e]), "health": health, "armor": self.tag(e, ARMOR),
                "tier": max(1, self.tag(e, TECH_LEVEL)), "alive": health > 0,
                "placement": self.tag(e, LEADERBOARD_PLACE) if health <= 0 else 0,
                "next": self.tag(pe, NEXT_OPPONENT) == pid,
                "last": self.last_fight is not None and self.last_fight[0] == pid,
                "board": board, "seen_turn": turn,
            })
        return out

    def combat_result(self):
        """(won, lost) of the last combat, from who lost Health or Armor in it. Read once, at
        the first decision after it."""
        pe, _ = self.main_player
        turn = self.tag(pe, TURN)
        if self.last_fight is not None and self.result_turn != turn:
            foe, mine, theirs = self.last_fight
            them = self.leaderboard().get(foe)
            lost = self.life(self.tag(pe, HERO_ENTITY)) < mine
            self.last_result = (not lost and them is not None and self.life(them) < theirs, lost)
            self.result_turn = turn
        return self.last_result

    def tag(self, e, t, default=0):
        return self.tags.get(e, {}).get(t, default)

    def set_entity(self, el):
        eid = int(el.get("id") or el.get("entity"))
        d = self.tags.setdefault(eid, {})
        for x in el:
            if x.tag == "Tag":
                d[int(x.get("tag"))] = int(x.get("value"))
        if el.get("cardID"):
            self.card[eid] = el.get("cardID")

    def mine(self, zone, kinds):
        pid = self.main_player[1]
        es = [e for e, d in self.tags.items()
              if d.get(ZONE) == zone and d.get(CONTROLLER) == pid and d.get(CARDTYPE) in kinds
              and e in self.card]
        return sorted(es, key=lambda e: self.tag(e, ZONE_POSITION))

    def board(self):
        return self.mine(Z_PLAY, (T_MINION,))

    def hand(self):
        return self.mine(Z_HAND, (T_MINION, T_SPELL, T_BG_SPELL))

    def shop(self):
        """Tavern offers: minions left to right, then spells (the order of a snapshot)."""
        pid = self.main_player[1]
        offers = [e for e, d in self.tags.items()
                  if d.get(ZONE) == Z_PLAY and d.get(CONTROLLER) not in (None, pid)
                  and d.get(CARDTYPE) in (T_MINION, T_BG_SPELL) and e in self.card]
        return sorted(offers, key=lambda e: (self.tag(e, CARDTYPE) != T_MINION,
                                             self.tag(e, ZONE_POSITION)))

    def upgrade_cost(self):
        """The price on the player's Tavern upgrade button, or None without one (top Tier)."""
        pid = self.main_player[1]
        for e, card in self.card.items():
            if ("TechUp" in card and self.tag(e, ZONE) == Z_PLAY
                    and self.tag(e, CONTROLLER) == pid):
                return self.tags[e].get(COST)
        return None

    def snap_card(self, e):
        c = {"id": card_id(self.card[e]), "entity": e}
        if self.tag(e, CARDTYPE) == T_MINION:
            c["atk"] = self.tag(e, ATK)
            c["hp"] = self.tag(e, HEALTH) - self.tag(e, DAMAGE)
            c["golden"] = self.tag(e, PREMIUM) > 0
            c["keywords"] = [k for k, t in KEYWORD_TAGS.items() if self.tag(e, t)]
        if self.tag(e, SCRIPT_DATA) > 0:
            c["value"] = self.tag(e, SCRIPT_DATA)
        return c

    def spell_effects(self):
        """Entity -> the `SPELL_EFFECTS` it carries."""
        out = {}
        for e, card in self.card.items():
            if card in SPELL_EFFECTS and self.tag(e, ZONE) == Z_PLAY:
                out.setdefault(self.tag(e, ATTACHED), []).append(
                    {"id": card_id(SPELL_EFFECTS[card]), "atk": self.tag(e, SCRIPT_DATA),
                     "hp": self.tag(e, SCRIPT_DATA_2)})
        return out

    def this_game(self):
        """What enchantments on the player keep, by snapshot field: the "minions in the Tavern
        have +X/+Y this game" bonuses and the Fodders waiting for the next Refreshes. Also the
        highest number that the player's `DISCARD_CARDS` showed so far."""
        pe, pid = self.main_player
        out, fodder = Counter(), Counter()
        for e, card in self.card.items():
            field, golden = DISCARD_CARDS.get(card_id(card), (None, 1))
            if field and self.tag(e, CONTROLLER) == pid:
                out[field] = max(out[field], self.tag(e, SCRIPT_DATA) // golden)
            if card != FODDER_QUEUE and card not in SHOP_BUFFS:
                continue
            if self.tag(e, ATTACHED) != pe or self.tag(e, ZONE) != Z_PLAY:
                continue
            if card == FODDER_QUEUE:
                fodder.update({i: self.tag(e, t) for i, t in enumerate(FODDER_TAGS)})
            else:
                out[SHOP_BUFFS[card] + "_atk"] += self.tag(e, SCRIPT_DATA)
                out[SHOP_BUFFS[card] + "_hp"] += self.tag(e, SCRIPT_DATA_2)
        return {**out, "fodder": [min(fodder[i], 255) for i in range(len(FODDER_TAGS))]}

    def snapshot(self):
        pe, _ = self.main_player
        hero = self.tag(pe, HERO_ENTITY)
        shop = self.shop()
        won, lost = self.combat_result()
        board, effects = [self.snap_card(e) for e in self.board()], self.spell_effects()
        for c in board:
            if c["entity"] in effects:
                c["attached"] = effects[c["entity"]]
        return {
            "turn": max(1, self.tag(pe, TURN)),
            "hero": card_id(self.card[hero]) if hero in self.card else None,
            "health": self.tag(hero, HEALTH) - self.tag(hero, DAMAGE),
            "armor": self.tag(hero, ARMOR),
            "tier": min(7, 1 + self.tiers_bought),
            "gold": (self.tag(pe, RESOURCES) - self.tag(pe, RESOURCES_USED)
                     + self.tag(pe, TEMP_RESOURCES)),
            "upgrade_cost": self.upgrade_cost(),
            "frozen": any(self.tag(e, FROZEN) for e in shop),
            "board": board,
            "hand": [self.snap_card(e) for e in self.hand()],
            "shop": [self.snap_card(e) for e in shop],
            "won_last": won,
            "lost_last": lost,
            "gem_atk": self.tag(pe, GEM_ATK),
            "gem_hp": self.tag(pe, GEM_HP),
            "spell_atk": self.tag(pe, SPELL_ATK),
            "spell_hp": self.tag(pe, SPELL_HP),
            **self.this_game(),
            "opponents": self.opponents(),
        }


def _first_play_block(window):
    """The first PLAY block of a window (its element)."""
    for el in window:
        if el.tag == "Block" and el.get("type") == BLOCK_PLAY:
            return el
    return None


def _move(before, after):
    """(from, to) when exactly one minion changed place between two warband orders."""
    if before == after or sorted(before) != sorted(after):
        return None
    for i, e in enumerate(before):
        rest = before[:i] + before[i + 1:]
        if rest == [x for x in after if x != e]:
            return i, after.index(e)
    return None


def decisions(xml_bytes):
    """Yield (snapshot dict, action index or None, reason, target entity or None) for each
    decision of the recording player, plus a final {"placement": n} dict as the last item.

    A target entity is the replay entity a played card or Hero Power targeted: the engine asks
    for it as a pending choice after the action, which `extract` turns into a second
    decision. Choices (Discover, hero, Hero Power, trinket and Timewarp offers) are decisions
    whose snapshot holds the offer as `pending` and whose action chooses the picked option."""
    root = ET.parse(io.BytesIO(xml_bytes)).getroot()
    game = root.find("Game")
    st = _State()
    # Flatten the log in order, keeping Blocks as markers with their children after them.
    events = []

    def flatten(node):
        for ch in node:
            events.append(ch)
            if ch.tag == "Block":
                flatten(ch)
                events.append(ET.Element("BlockEnd", {"entity": ch.get("entity")}))

    flatten(game)
    pending = None  # (snapshot, hand, board, shop, turn) at the last Options

    def close(window, now_board, now_turn):
        """(action, reason, target entity) of a window."""
        a, why = _close(window, now_board, now_turn)
        block = _first_play_block(window)
        target = None
        if block is not None and why in ("play_minion", "play_spell", "hero_power"):
            target = int(block.get("target") or 0) or None
        return a, why, target

    def _close(window, now_board, now_turn):
        _, hand, board, shop, turn = pending
        block = _first_play_block(window)
        if block is not None:
            return _action_of_block(block, window, st, hand, board, shop)
        mv = _move(board, now_board)
        if mv is not None:
            f, t = mv
            if f < N_BOARD and t < N_BOARD:
                return A_MOVE + f * N_BOARD + t, "move"
            return None, "move_out_of_range"
        if now_turn != turn:
            return A_END, "end_turn"
        return None, "no_action"

    window = []
    chronum = {"turn": None, "left": 0, "saved": 0}  # of the open Timewarp visit; for the next
    last_choice = None  # (snapshot, option entities, kind) of the open offer
    for el in events:
        t = el.tag
        if t == "Player":
            st.set_entity(el)
            if el.get("isMainPlayer") == "true":
                st.main_player = (int(el.get("id")), int(el.get("playerID")))
            continue
        if t in ("GameEntity", "FullEntity", "ShowEntity", "ChangeEntity"):
            st.set_entity(el)
            if t == "GameEntity":
                st.game = int(el.get("id"))
        elif t == "TagChange":
            e, k, v = int(el.get("entity")), int(el.get("tag")), int(el.get("value"))
            st.tags.setdefault(e, {})[k] = v
            if (e == st.game and k == COMBAT_SETUP and v == 0
                    and st.tag(e, BOARD_VISUAL_STATE) == 2 and st.main_player is not None):
                st.combat_starts()
        elif t == "Block" and el.get("type") == BLOCK_PLAY:
            name = st.card.get(int(el.get("entity")), "")
            if "TechUp" in name and st.tag(int(el.get("entity")), CONTROLLER) == st.main_player[1]:
                st.tiers_bought += 1
        if t == "Choices" and st.main_player is not None \
                and el.get("playerID") == str(st.main_player[0]):
            opts = [int(c.get("entity")) for c in el if c.tag == "Choice"]
            cards = [card_id(st.card.get(e, "")) for e in opts]
            kind = choice_kind(cards)
            if el.get("max") == "1" and kind is not None:
                snap = st.snapshot()
                src = st.card.get(int(el.get("source") or 0))
                snap["pending"] = {"kind": kind, "options": [{"id": c} for c in cards],
                                   "source": card_id(src) if src else None}
                if src in TIMEWARP_SOURCES:
                    kind = "timewarp"
                    if chronum["turn"] != snap["turn"] or chronum["left"] <= 0:
                        chronum.update(turn=snap["turn"], saved=0,
                                       left=TIMEWARP_CHRONUM + chronum["saved"])
                    snap["pending"].update(kind=kind, chronum=chronum["left"],
                                           costs=[st.tag(e, COST) for e in opts])
                last_choice = (snap, opts, kind)
            else:
                yield None, None, "choice_unsupported", None
        elif t == "ChosenEntities" and last_choice is not None \
                and el.get("playerID") == str(st.main_player[0]):
            # Choices ids repeat; a pick answers the player's latest open offer.
            (snap, opts, kind), last_choice = last_choice, None
            picked = [int(c.get("entity")) for c in el if c.tag == "Choice"]
            if kind == "timewarp":
                chronum["left"] -= sum(st.tag(e, COST) for e in picked)
                chronum["saved"] += sum(st.card.get(e) == INVESTMENT for e in picked)
            if len(picked) == 1 and picked[0] in opts and opts.index(picked[0]) < 16:
                yield snap, A_CHOOSE + opts.index(picked[0]), "choose_" + kind, None
            else:
                yield snap, None, "choose_unmatched", None
        if t == "Options" and st.main_player is not None:
            if pending is not None:
                a, why, target = close(window, st.board(), st.tag(st.main_player[0], TURN))
                yield pending[0], a, why, target
            pending = (st.snapshot(), st.hand(), st.board(), st.shop(),
                       st.tag(st.main_player[0], TURN))
            window = []
        elif pending is not None:
            window.append(el)
    if pending is not None:
        a, why, target = close(window, st.board(), st.tag(st.main_player[0], TURN))
        yield pending[0], a, why, target
    hero = st.tag(st.main_player[0], HERO_ENTITY)
    yield {"placement": st.tag(hero, LEADERBOARD_PLACE)}


def _action_of_block(block, window, st, hand, board, shop):
    e = int(block.get("entity"))
    target = int(block.get("target") or 0)
    name = st.card.get(e, "")
    if name.startswith("TB_BaconShop_DragBuy"):
        return (A_BUY + shop.index(target), "buy") if target in shop else (None, "buy_unknown")
    if name.startswith("TB_BaconShop_DragSell"):
        if target in board and board.index(target) < N_BOARD:
            return A_SELL + board.index(target), "sell"
        return None, "sell_unknown"
    if "Reroll_Button" in name:
        return A_REFRESH, "refresh"
    if "LockAll_Button" in name:
        return A_FREEZE, "freeze"
    if "TechUp" in name:
        return A_UPGRADE, "upgrade"
    if st.tag(e, CARDTYPE) == T_HERO_POWER:
        return A_HERO_POWER, "hero_power"
    if e in hand:
        h = hand.index(e)
        if h >= 10:
            return None, "hand_out_of_range"
        if target in board and st.tag(e, KEYWORD_TAGS["MAGNETIC"]):
            return A_MAGNETIZE + h * N_BOARD + board.index(target), "magnetize"
        if st.tag(e, CARDTYPE) == T_MINION:
            pos = _landed_position(window, e, st)
            return A_PLAY + h * N_POS + min(pos, N_POS - 1), "play_minion"
        return A_PLAY + h * N_POS, "play_spell"
    if e in board:
        return A_ACTIVATE + board.index(e), "activate"
    return None, "other_block"


def _landed_position(window, e, st):
    """Where a played minion entered the warband (0-based), from its first ZONE_POSITION
    change in the window, else its final position."""
    for el in window:
        if (el.tag == "TagChange" and int(el.get("entity")) == e
                and int(el.get("tag")) == ZONE_POSITION and int(el.get("value")) > 0):
            return int(el.get("value")) - 1
    return max(0, st.tag(e, ZONE_POSITION) - 1)


def extract(paths, seed=0, config=None, log=print):
    """Observation arrays of every extractable decision in `paths`: dict of `features`
    float32 [n, OBS_FLOATS], `cards` int32 [n, OBS_CARDS], `mask` bool [n, N_ACTIONS],
    `action` int64 [n], `placement` uint8 [n] (the recording player's final place in that
    game), `game` int32 [n] (index into `paths`), and `stats` (a Counter of outcomes).
    `seed` is the first of the template games' seeds, one per decision."""
    import taverngym

    out = {k: [] for k in ("features", "cards", "mask", "action", "placement", "game")}
    stats = Counter()
    n_snaps = 0
    for gi, path in enumerate(paths):
        try:
            items = list(decisions(read_xml(path)))
        except (ET.ParseError, zipfile.BadZipFile, StopIteration, KeyError, TypeError) as exc:
            stats["bad_file"] += 1
            log(f"{path}: {exc}")
            continue
        placement = items[-1]["placement"]
        rules = dict(config or {})
        rules.setdefault("lobby_types", lobby_tribes([i[0] for i in items[:-1] if i[0]]))
        cfg = json.dumps(rules)
        n0 = len(out["action"])

        def add(g, action, why, placement=placement, gi=gi):
            mask = np.frombuffer(g.legal_mask(0), dtype=np.uint8).astype(bool)
            if not mask[action]:
                stats["illegal_" + why] += 1
                return False
            f, c = g.observe(0)
            out["features"].append(np.frombuffer(f, dtype="<f4"))
            out["cards"].append(np.frombuffer(c, dtype="<i4"))
            out["mask"].append(mask)
            out["action"].append(action)
            out["placement"].append(placement)
            out["game"].append(gi)
            stats["ok_" + why] += 1
            return True

        for snap, action, why, target in items[:-1]:
            if action is None:
                stats["skip_" + why] += 1
                continue
            n_snaps += 1
            try:
                # A new template game each time: what the snapshot does not hold must not be
                # the same in every decision, or a model learns to rely on it and misreads real
                # lobbies.
                g = taverngym.Game.from_snapshot(json.dumps(snap), seed + n_snaps, cfg)
            except ValueError as exc:
                stats["unknown_card" if "unknown card" in str(exc) else "snapshot_error"] += 1
                continue
            if not add(g, action, why):
                continue
            if target is None:
                continue
            # The target choice the engine asks for after the action.
            g.step(0, action)
            top = json.loads(g.view(0))["me"].get("pending")
            if not isinstance(top, dict) or top.get("kind") != "target":
                stats["target_not_asked"] += 1
                continue
            options = top.get("targets", [])
            if ENTITY_OFFSET + target not in options:
                stats["target_unmatched"] += 1
                continue
            add(g, A_CHOOSE + options.index(ENTITY_OFFSET + target), "target")
        log(f"[{gi + 1}/{len(paths)}] {Path(path).name}: {len(out['action']) - n0} decisions, "
            f"placement {placement}")
    if not out["action"]:
        raise ValueError(f"no decisions extracted: {dict(stats)}")
    return {
        "features": np.stack(out["features"]).astype(np.float32),
        "cards": np.stack(out["cards"]).astype(np.int32),
        "mask": np.stack(out["mask"]),
        "action": np.asarray(out["action"], dtype=np.int64),
        "placement": np.asarray(out["placement"], dtype=np.uint8),
        "game": np.asarray(out["game"], dtype=np.int32),
        "stats": stats,
    }


def recording(items, name="", start_turns=range(4, 14)):
    """The recording player's game for `BatchEnv.set_recordings`, from the `decisions` of a
    replay: the position each recruit turn ended in (`turns`, for an opponent) and the whole
    position of the first free decision of the turns in `start_turns` (`starts`, for games that
    begin there). None when the replay shows no place or no turn."""
    first, last = {}, {}
    snaps = [i[0] for i in items[:-1] if i[0]]
    for snap in snaps:
        if not snap.get("pending"):
            first.setdefault(snap["turn"], snap)
            last[snap["turn"]] = snap
    placement = items[-1]["placement"]
    if not last or not placement:
        return None
    keep = ("turn", "tier", "health", "armor", "gold", "board", "hand", "gem_atk", "gem_hp",
            "spell_atk", "spell_hp", "tavern_atk", "tavern_hp", "tavern_elemental_atk",
            "tavern_elemental_hp", "fodder")
    turns = [{k: s[k] for k in keep if k in s} for _, s in sorted(last.items())]
    hero = last[max(last)]["hero"]
    return {"name": name, "placement": placement, "turns": turns,
            "hero": hero if card_kind(hero) == "hero" else None,
            "starts": [s for t, s in sorted(first.items()) if t in start_turns],
            "lobby_types": lobby_tribes(snaps)}


def _recording_of(path):
    """(`recording` of a replay file, None) or (None, why it can't be read)."""
    try:
        return recording(list(decisions(read_xml(path))), Path(path).name.split(".")[0]), None
    except (ET.ParseError, zipfile.BadZipFile, StopIteration, KeyError, TypeError) as exc:
        return None, f"{path}: {exc!r}"


def recordings(paths, log=print, jobs=1):
    """`recording` of every replay in `paths`, read by `jobs` processes, weakest first: by place,
    then by the stats of the last warband."""
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            read = list(pool.map(_recording_of, paths))
    else:
        read = [_recording_of(p) for p in paths]
    for _, why in read:
        if why:
            log(why)
    out = [r for r, _ in read if r is not None]

    def strength(r):
        return -r["placement"], sum(c["atk"] + c["hp"] for c in r["turns"][-1]["board"])

    return sorted(out, key=strength)


def held_out(name, every=5):
    """Whether the replay `name` is kept for evaluation: one in `every`, by its name, so the
    split stays the same when replays are added."""
    return zlib.crc32(name.encode()) % every == 0


def replay_files(directory, index=None, modes=None):
    """Replay files of `directory`; with an `index` CSV (columns reviewId, mode), only those
    whose mode is in `modes`."""
    directory = Path(directory)
    files = sorted([*directory.glob("*.xml"), *directory.glob("*.xml.zip")])
    if index and modes:
        with open(index, newline="", encoding="utf-8") as f:
            keep = {r["reviewId"] for r in csv.DictReader(f) if r["mode"] in modes}
        files = [p for p in files if p.name.split(".")[0] in keep]
    return files


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m taverngym.replay")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="replays -> npz of observations and actions")
    ex.add_argument("replays", help="directory of .xml / .xml.zip replays")
    ex.add_argument("out", help="output .npz")
    bo = sub.add_parser("boards", help="replays -> JSON of recorded opponents "
                        "(BatchEnv.set_recordings), split into train and eval")
    bo.add_argument("replays", help="directory of .xml / .xml.zip replays")
    bo.add_argument("out", help="output .json")
    bo.add_argument("--jobs", type=int, default=1, help="processes that read replays")
    for p in (ex, bo):
        p.add_argument("--index", help="CSV with reviewId and mode columns")
        p.add_argument("--modes", nargs="+", default=["battlegrounds"])
        p.add_argument("--limit", type=int, default=None, help="first N replays only")
    a = ap.parse_args(argv)
    files = replay_files(a.replays, a.index, a.modes)[:a.limit]
    if a.cmd == "boards":
        out = {"train": [], "eval": []}
        for r in recordings(files, jobs=a.jobs):
            out["eval" if held_out(r["name"]) else "train"].append(r)
        Path(a.out).write_text(json.dumps(out), encoding="utf-8")
        print(f"{len(out['train'])} train and {len(out['eval'])} eval recordings -> {a.out}")
        return 0
    data = extract(files)
    stats = data.pop("stats")
    np.savez_compressed(a.out, **data, files=np.asarray([p.name for p in files]))
    print(json.dumps(dict(sorted(stats.items())), indent=2))
    print(f"{len(data['action'])} decisions from {len(files)} replays -> {a.out}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
