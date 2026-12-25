"""Buy decisions and metric-learning pairs from a `taverngym.replay extract` file.

Positive pairs come from named sources (`POSITIVE_SOURCES`) so that other sources can be
added and compared later (for example opponents' warbands, or cards left in the Tavern as weak
negatives); the experiment names the ones it uses.
"""

from dataclasses import dataclass

import numpy as np

# Observation layout (taverngym::obs): card slots and global features.
HERO = 0
BOARD = slice(19, 26)
HAND = slice(26, 36)
SHOP = slice(36, 44)
F_TURN, F_HEALTH, F_GOLD, F_TIER = 0, 5, 7, 10
F_LOBBY = slice(42, 53)
A_BUY, N_SHOP = 8, 8


def check_layout():
    """The slot offsets above match the installed engine's observation layout."""
    import taverngym

    lay = dict(taverngym.layout())
    assert lay["A_BUY"] == A_BUY and lay["N_SHOP"] == N_SHOP
    q, s = lay["N_QUESTS"], lay["N_SECRETS"]
    board0 = 1 + lay["N_POWERS"] + 2 + 3 * q + s
    assert (board0, board0 + lay["N_BOARD"] + lay["N_HAND"]) == (BOARD.start, SHOP.start)
    assert lay["GLOBAL_F"] == F_LOBBY.stop


def load(path):
    d = np.load(path)
    return {k: d[k] for k in ("features", "cards", "mask", "action", "placement", "game")}


@dataclass
class Buys:
    """One row per buy decision. Card arrays hold normal-form embedding indices (0 = none)."""

    shop: np.ndarray      # [N, 8], 0 where the slot is empty or cannot be bought
    y: np.ndarray         # [N] chosen slot
    board: np.ndarray     # [N, 7]
    hand: np.ndarray      # [N, 10]
    glob: np.ndarray      # [N, G] turn, Health, Gold, Tier one-hot, lobby types
    lobby: np.ndarray     # [N] lobby type bits
    game: np.ndarray      # [N]
    placement: np.ndarray

    def __len__(self):
        return len(self.y)

    def take(self, rows):
        return Buys(*(getattr(self, k)[rows] for k in self.__dataclass_fields__))

    @property
    def chosen(self):
        return self.shop[np.arange(len(self.y)), self.y]


def lobby_bits(features):
    return ((features[:, F_LOBBY] > 0.5) * (1 << np.arange(F_LOBBY.stop - F_LOBBY.start))
            ).sum(1).astype(np.int64)


def global_features(features):
    tier = np.clip(np.rint(features[:, F_TIER] * 6).astype(int), 1, 6)
    return np.concatenate([
        features[:, [F_TURN, F_HEALTH, F_GOLD]],
        np.eye(6, dtype=np.float32)[tier - 1],
        features[:, F_LOBBY],
    ], axis=1).astype(np.float32)


def extract_buys(d, table):
    a = d["action"]
    rows = np.flatnonzero((a >= A_BUY) & (a < A_BUY + N_SHOP))
    f, c = d["features"][rows], d["cards"][rows]
    legal = d["mask"][rows][:, A_BUY:A_BUY + N_SHOP]
    shop = np.where(legal, table.normal[c[:, SHOP]], 0)
    y = a[rows] - A_BUY
    keep = shop[np.arange(len(y)), y] > 0
    b = Buys(shop=shop, y=y, board=table.normal[c[:, BOARD]], hand=table.normal[c[:, HAND]],
             glob=global_features(f), lobby=lobby_bits(f), game=d["game"][rows],
             placement=d["placement"][rows])
    return b.take(np.flatnonzero(keep))


def turn_of(features):
    return np.rint(features[:, F_TURN] * 20).astype(int)


def end_of_turn_boards(d, table):
    """(boards [M, 7], lobby [M], game [M]): each game's warband at its last decision of each
    turn."""
    turn = turn_of(d["features"])
    game = d["game"]
    last = np.ones(len(game), bool)
    last[:-1] = (game[1:] != game[:-1]) | (turn[1:] != turn[:-1])
    rows = np.flatnonzero(last)
    return (table.normal[d["cards"][rows, BOARD]], lobby_bits(d["features"][rows]),
            game[rows])


def _pairs_within(sets, lobby, game):
    """All ordered pairs of distinct cards within each row of `sets`."""
    a, b, lb, gm = [], [], [], []
    for row, lo, g in zip(sets, lobby, game):
        u = np.unique(row[row > 0])
        if len(u) < 2:
            continue
        i, j = np.meshgrid(u, u, indexing="ij")
        off = i != j
        a.append(i[off]); b.append(j[off])
        lb.append(np.full(off.sum(), lo)); gm.append(np.full(off.sum(), g))
    if not a:
        z = np.zeros(0, np.int64)
        return z, z, z, z
    return tuple(np.concatenate(x) for x in (a, b, lb, gm))


def pairs_board(d, table, buys):
    """Cards on the same end-of-turn warband."""
    return _pairs_within(*end_of_turn_boards(d, table))


def pairs_buy_context(d, table, buys):
    """The bought card and each card on the warband when it was bought (both directions)."""
    ch = buys.chosen
    a, b, lb, gm = [], [], [], []
    for k in range(buys.board.shape[1]):
        m = (buys.board[:, k] > 0) & (buys.board[:, k] != ch)
        for x, y in ((ch[m], buys.board[m, k]), (buys.board[m, k], ch[m])):
            a.append(x); b.append(y); lb.append(buys.lobby[m]); gm.append(buys.game[m])
    return tuple(np.concatenate(x) for x in (a, b, lb, gm))


POSITIVE_SOURCES = {
    "board": pairs_board,
    "buy_context": pairs_buy_context,
}


def positive_pairs(d, table, buys, sources, games=None):
    """(a, b, lobby) of the named sources, restricted to `games` when given."""
    parts = [POSITIVE_SOURCES[s](d, table, buys) for s in sources]
    a, b, lb, gm = (np.concatenate(x) for x in zip(*parts))
    if games is not None:
        keep = np.isin(gm, games)
        a, b, lb = a[keep], b[keep], lb[keep]
    return a, b, lb


def archetype_of_games(d, table):
    """{game: main type of its last warband} (the type most of its minions have; None when
    no type has at least 3 minions)."""
    boards, _, game = end_of_turn_boards(d, table)
    out = {}
    for row, g in zip(boards, game):
        out[g] = row  # the last turn wins
    arch = {}
    for g, row in out.items():
        r = table.races[row[row > 0]]
        counts = [((r >> k) & 1).sum() for k in range(11)]
        k = int(np.argmax(counts))
        arch[g] = k if counts[k] >= 3 else None
    return arch
