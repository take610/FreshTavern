"""Static card attributes per embedding index (CardId + 1; row 0 = empty slot)."""

import json
import re
from collections import Counter

import numpy as np

KINDS = ("minion", "tavern_spell", "spell", "hero", "hero_power", "trinket_lesser",
         "trinket_greater", "dark_gift", "quest", "quest_reward")
RACE_NAMES = ("BEAST", "DEMON", "DRAGON", "ELEMENTAL", "MECHANICAL", "MURLOC", "PIRATE",
              "QUILBOAR", "UNDEAD", "ABERRATION", "NAGA")
ALL_RACES = (1 << len(RACE_NAMES)) - 1

# card_static columns (see `taverngym._core.card_static`).
_C_TIER, _C_ATK, _C_HP, _C_COST, _C_ARMOR = 10, 11, 12, 13, 14
_C_RACES = 15

_STOP = {"a", "an", "the", "and", "or", "of", "to", "your", "you", "it", "its", "this", "that",
         "with", "for", "in", "on", "at", "is", "are", "be", "from", "by", "as", "into", "each",
         "when", "after", "get", "gets", "gain", "gains", "give", "gives", "have", "has"}


# Type names as card texts write them (singular, plural and short forms).
_RACE_WORDS = {
    "BEAST": ("beast", "beasts"), "DEMON": ("demon", "demons"), "DRAGON": ("dragon", "dragons"),
    "ELEMENTAL": ("elemental", "elementals"), "MECHANICAL": ("mech", "mechs", "mechanical"),
    "MURLOC": ("murloc", "murlocs"), "PIRATE": ("pirate", "pirates"),
    "QUILBOAR": ("quilboar",), "UNDEAD": ("undead",), "ABERRATION": ("aberration", "aberrations"),
    "NAGA": ("naga", "nagas"),
}
# What a card rewards, read from its text (a card that only has the keyword itself does not match).
PAYOFFS = {
    "battlecry": r"battlecr(y|ies) trigger|a battlecry|your battlecr|with battlecry",
    "deathrattle": r"deathrattles? trigger|a deathrattle|your deathrattle|with deathrattle",
    "spell": r"cast a |after you cast|you cast|spells? (cost|ha(s|ve)|give)|tavern spells?",
    "divine_shield": r"lose(s)? (a |their )?divine shield|divine shield is (lost|broken)",
    "gold": r"gain \d+ gold|extra gold|gold next turn|spend \d+ gold|spend gold",
    "blood_gem": r"blood gems?",
    "hand": r"in your hand|from your hand|cards? in hand",
    "sell": r"\bsell\b|\bsold\b",
    "refresh": r"\brefresh",
    "summon": r"(after|whenever) you summon|summoned",
    "golden": r"golden",
    "tavern": r"in the tavern|tavern minions?|refreshes? the tavern",
}


def text_relations(text, own_races):
    """[11 mentioned types, 11 mentioned types the card does not have, len(PAYOFFS) payoffs]."""
    t = re.sub(r"<[^>]+>", " ", text or "").lower()
    words = set(re.findall(r"[a-z]+", t))
    mention = np.array([any(w in words for w in _RACE_WORDS[r]) for r in RACE_NAMES], np.float32)
    own = np.array([own_races >> k & 1 for k in range(len(RACE_NAMES))], np.float32)
    payoff = np.array([bool(re.search(rx, t)) for rx in PAYOFFS.values()], np.float32)
    return np.concatenate([mention, mention * (1 - own), payoff])


def text_tokens(text):
    """Lower-case words of a card text, markup and numbers removed."""
    text = re.sub(r"<[^>]+>|\[x\]|\$|#|\{\d\}", " ", text or "")
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w) > 1]


class CardTable:
    """Attributes of every card in the engine's table, by embedding index.

    `attrs` [n, A] float32: the engine's static features (`card_static`, stats symlogged,
    Tier one-hot) and a bag of text tokens shared by at least `min_token_cards` pool cards.
    `normal` [n]: the index of a card's normal form (a Golden card maps to its normal card).
    With `relations`, the attributes also say which types a card's text names (all of them, and
    those it does not have itself) and which mechanics it rewards (`PAYOFFS`).
    `pool` [n] bool: normal minions and Tavern spells that can be offered in a Tavern.
    `tier` [n], `races` [n]: Tavern Tier and type bits (ALL_RACES for All-type minions).
    """

    def __init__(self, static=None, catalog=None, min_token_cards=4, max_tokens=300,
                 relations=False):
        if static is None or catalog is None:
            import taverngym

            cols, raw = taverngym.card_static()
            static = np.frombuffer(raw, np.float32).reshape(-1, cols)
            catalog = json.loads(taverngym.catalog_json())
        static = np.asarray(static, np.float32)
        self.n = n = static.shape[0]
        assert len(catalog) == n - 1, "catalog and card_static disagree"
        by_id = {c["id"]: i + 1 for i, c in enumerate(catalog)}
        self.ids = [""] + [c["id"] for c in catalog]
        self.names = [""] + [c["name"] for c in catalog]
        self.normal = np.arange(n)
        for i, c in enumerate(catalog):
            if c.get("normal_id"):
                self.normal[i + 1] = by_id.get(c["normal_id"], i + 1)
        self.tier = static[:, _C_TIER].astype(np.int64)
        races = static[:, _C_RACES:_C_RACES + len(RACE_NAMES)] > 0.5
        self.races = (races * (1 << np.arange(len(RACE_NAMES)))).sum(1).astype(np.int64)
        kind = np.array([""] + [c["kind"] for c in catalog])
        in_pool = np.array([False] + [bool(c.get("in_pool")) for c in catalog])
        self.pool = in_pool & np.isin(kind, ("minion", "tavern_spell")) & (
            self.normal == np.arange(n))

        toks = [[]] + [text_tokens(c.get("text")) for c in catalog]
        df = Counter(t for i in np.flatnonzero(self.pool) for t in set(toks[i]))
        self.vocab = [t for t, k in df.most_common(max_tokens) if k >= min_token_cards]
        widx = {t: j for j, t in enumerate(self.vocab)}
        bag = np.zeros((n, len(self.vocab)), np.float32)
        for i, ts in enumerate(toks):
            for t in ts:
                if t in widx:
                    bag[i, widx[t]] = 1.0
        tier_oh = np.eye(8, dtype=np.float32)[np.clip(self.tier, 0, 7)]
        stats = np.sign(static[:, _C_ATK:_C_ARMOR + 1]) * np.log1p(
            np.abs(static[:, _C_ATK:_C_ARMOR + 1]))
        rest = np.delete(static, range(_C_TIER, _C_ARMOR + 1), axis=1)
        parts = [rest, tier_oh, stats, bag]
        if relations:
            # Which types and mechanics a card's text rewards (`text_relations`).
            parts.append(np.stack([np.zeros(22 + len(PAYOFFS), np.float32)] + [
                text_relations(c.get("text"), self.races[i + 1])
                for i, c in enumerate(catalog)]))
        self.attrs = np.concatenate(parts, axis=1).astype(np.float32)
        self.attrs[0] = 0.0

    def race_ok(self, idx, lobby):
        """Whether cards `idx` can appear in a lobby with type bits `lobby` (neutral and
        All-type cards always can; a dual-type card when either type is in the lobby)."""
        r = self.races[idx]
        return (r == 0) | (r == ALL_RACES) | ((r & lobby) != 0)
