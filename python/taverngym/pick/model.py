"""Card encoder and the board-conditional pick model."""

import torch
from torch import nn


class CardEncoder(nn.Module):
    """e(card) = f(attributes) + r(card id).

    `use_attr` / `use_id` switch the two parts. With both, r starts at zero and is kept small by
    `residual_penalty`, so a card seen rarely stays close to what its attributes say. The
    embedding of index 0 (empty slot) is zero.
    """

    def __init__(self, table, dim=32, hidden=64, use_attr=True, use_id=True):
        super().__init__()
        assert use_attr or use_id
        self.dim, self.use_attr, self.use_id = dim, use_attr, use_id
        self.register_buffer("attrs", torch.as_tensor(table.attrs))
        self.register_buffer("normal", torch.as_tensor(table.normal, dtype=torch.long))
        if use_attr:
            self.f = nn.Sequential(nn.Linear(table.attrs.shape[1], hidden), nn.ReLU(),
                                   nn.Linear(hidden, dim))
        if use_id:
            self.r = nn.Embedding(table.n, dim)
            if use_attr:
                nn.init.zeros_(self.r.weight)
            else:
                nn.init.normal_(self.r.weight, std=0.1)

    def forward(self, idx):
        idx = self.normal[idx]
        e = 0
        if self.use_attr:
            e = e + self.f(self.attrs[idx])
        if self.use_id:
            e = e + self.r(idx)
        return e * (idx > 0).unsqueeze(-1)

    def residual_penalty(self, idx):
        if not (self.use_id and self.use_attr):
            return torch.zeros((), device=self.attrs.device)
        return self.r(self.normal[idx]).pow(2).sum(-1).mean()


class PickModel(nn.Module):
    """P(buy slot i | warband, hand, shop): a softmax over the cards offered.

    The warband and the hand are sets: each card embedding goes through a shared layer and is
    pooled (mean and max for the warband, mean for the hand), so the order of the slots does not
    matter. With the global features (turn, Health, Gold, Tier, lobby types) they give a context
    h; a card's score is g(e_i) . h + w . e_i.

    `encoder=None` is the popularity baseline: one learned logit per card, no context.
    """

    def __init__(self, n_cards, glob_dim, encoder=None, hidden=64):
        super().__init__()
        self.encoder = encoder
        if encoder is None:
            self.bias = nn.Embedding(n_cards, 1)
            nn.init.zeros_(self.bias.weight)
            return
        d = encoder.dim
        self.phi = nn.Sequential(nn.Linear(d, hidden), nn.ReLU())
        self.ctx = nn.Sequential(nn.Linear(3 * hidden + glob_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden))
        self.item = nn.Linear(d, hidden)
        self.pop = nn.Linear(d, 1)

    @staticmethod
    def _pool(x, mask):
        m = mask.unsqueeze(-1).float()
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        mx = x.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return mean, mx

    def forward(self, shop, board, hand, glob):
        """Logits [B, 8]; slots that cannot be bought are -inf."""
        valid = shop > 0
        if self.encoder is None:
            s = self.bias(shop).squeeze(-1)
        else:
            bm, bx = self._pool(self.phi(self.encoder(board)), board > 0)
            hm, _ = self._pool(self.phi(self.encoder(hand)), hand > 0)
            h = self.ctx(torch.cat([bm, bx, hm, glob], dim=1))
            e = self.encoder(shop)
            s = (self.item(e) * h.unsqueeze(1)).sum(-1) + self.pop(e).squeeze(-1)
        return s.masked_fill(~valid, float("-inf"))
