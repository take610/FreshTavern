"""An extra task for imitation: which card belongs on this warband (`bc-replay --fit`).

Imitation alone prices a Tavern card by how often humans buy it and hardly looks at the warband
(docs/FINDINGS.md, F13). Here one minion is taken off a human's warband and offered in the Tavern
with five others, and the network must buy it back, from the rest of the warband and the hand. The
others stood on the warbands of other games around the same turn, so that being popular does not
tell which one it was; in a share `--fit-same-tribe` of the questions they also have its tribe, so
that the tribe does not either.
"""

import numpy as np
import torch
import torch.nn.functional as F

from taverngym.rl.sell import with_sell_values

OFFERS = 6
FIRST_TURN, MIN_BOARD = 6, 4  # warbands that say something about what fits


class FitTask:
    """Questions from the decisions `index` of a replay extraction `d` (one split of it: the other
    minions come from the same split)."""

    def __init__(self, d, index, seed=0, table=None):
        import taverngym
        from taverngym.pick.cards import CardTable
        from taverngym.rl.tokens import N_MISC

        g = dict(taverngym.layout())
        table = table or CardTable()
        self.normal, self.races = table.normal, table.races
        self.d, self.rng = d, np.random.default_rng(seed)
        self.n_board, self.minion_f = g["N_BOARD"], g["MINION_F"]
        self.n_shop, self.item_f = g["N_SHOP"], g["ITEM_F"]
        self.board_f = g["GLOBAL_F"] + g["N_QUESTS"] * g["QUEST_F"] + g["PENDING_KINDS"]
        self.shop_f = (self.board_f + self.n_board * self.minion_f + g["N_HAND"] * self.item_f)
        self.board_c, self.shop_c = N_MISC, N_MISC + self.n_board + g["N_HAND"]
        index = np.asarray(index)
        self._looks(index)
        turn = np.round(d["features"][index, 0] * 20).astype(int)
        free = d["features"][index, self.board_f - g["PENDING_KINDS"]] > 0  # no pending choice
        board = d["cards"][index, self.board_c:self.board_c + self.n_board]
        use = free & (turn >= FIRST_TURN) & ((board > 0).sum(1) >= MIN_BOARD)
        self.index, self.turn = index[use], turn[use]
        board = self.normal[board[use]]
        self.around = {}
        for t in np.unique(self.turn):
            c = board[np.abs(self.turn - t) <= 1].ravel()
            self.around[t] = c[self.known[c]]

    def _looks(self, index):
        """How each minion looks in a Tavern: its first sighting there."""
        d, n = self.d, len(self.normal)
        self.known, self.look = np.zeros(n, bool), np.zeros((n, self.item_f), np.float32)
        for s in range(self.n_shop):
            cards, first = np.unique(d["cards"][index, self.shop_c + s], return_index=True)
            at = self.shop_f + s * self.item_f
            for c, i in zip(cards, index[first]):
                item = d["features"][i, at:at + self.item_f]
                if c and not self.known[c] and item[1] > 0:  # a minion
                    self.known[c], self.look[c] = True, item

    def _others(self, card, own, pool, same_tribe):
        if same_tribe:
            tribe = self.races[card]
            pool = pool[(self.races[pool] & tribe) > 0 if tribe else self.races[pool] == 0]
        # Drawn as often as they stand on warbands; a few draws nearly always give enough.
        out = []
        for c in self.rng.choice(pool, 60) if len(pool) else ():
            if c != card and c not in own and c not in out:
                out.append(int(c))
                if len(out) == OFFERS - 1:
                    return out
        return None

    def batch(self, n, same_tribe=0.0):
        """(features, cards, answers) of up to `n` questions; the answer is a Tavern slot."""
        fs, cs, ys = [], [], []
        w, m = self.n_board, self.minion_f
        for k in self.rng.choice(len(self.index), min(n, len(self.index)), replace=False):
            f = self.d["features"][self.index[k]].copy()
            c = self.d["cards"][self.index[k]].copy()
            board = c[self.board_c:self.board_c + w]  # a view, like the ones below
            slots = [s for s in range(w) if board[s] and self.known[self.normal[board[s]]]]
            if not slots:
                continue
            s = self.rng.choice(slots)
            card, own = int(self.normal[board[s]]), set(self.normal[board].tolist())
            others = self._others(card, own, self.around[self.turn[k]],
                                  self.rng.random() < same_tribe)
            if others is None:
                continue
            offers = np.array([*others, card])
            self.rng.shuffle(offers)
            stats = f[self.board_f:self.board_f + w * m].reshape(w, m)
            stats[s:-1], stats[-1] = stats[s + 1:].copy(), 0
            board[s:-1], board[-1] = board[s + 1:].copy(), 0
            shop = f[self.shop_f:self.shop_f + self.n_shop * self.item_f].reshape(-1, self.item_f)
            shop[:], shop[:OFFERS] = 0, self.look[offers]
            c[self.shop_c:self.shop_c + self.n_shop] = 0
            c[self.shop_c:self.shop_c + OFFERS] = offers
            fs.append(f)
            cs.append(c)
            ys.append(int(np.flatnonzero(offers == card)[0]))
        if not ys:
            raise ValueError("no late warbands to ask about")
        fs, cs = np.stack(fs), np.stack(cs)
        return (torch.as_tensor(with_sell_values(fs, cs)), torch.as_tensor(cs).long(),
                torch.as_tensor(ys))


def buy_logits(model, features, cards):
    from taverngym import N_ACTIONS, layout

    buy = dict(layout())["A_BUY"]
    everything = torch.ones(len(cards), N_ACTIONS, dtype=torch.bool, device=cards.device)
    return model(features, cards, everything)[0][:, buy:buy + OFFERS]


def fit_loss(model, questions):
    dev = next(model.parameters()).device
    f, c, y = (x.to(dev) for x in questions)
    return F.cross_entropy(buy_logits(model, f, c), y)


@torch.no_grad()
def fit_accuracy(model, task, same_tribe=0.0, n=1000):
    """The share of the questions answered right (1 in 6 by chance)."""
    was, dev = model.training, next(model.parameters()).device
    model.eval()
    f, c, y = task.batch(n, same_tribe)
    right = [(buy_logits(model, a.to(dev), b.to(dev)).argmax(-1).cpu() == z).sum().item()
             for a, b, z in zip(f.split(512), c.split(512), y.split(512))]
    model.train(was)
    return sum(right) / len(y)
