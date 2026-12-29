"""Masked-card pretraining of card embeddings: hide one card of a warband and find it again
from the rest (a set-level counterpart of the pairwise metric learning in `metric`).

The context is the rest of the warband, pooled (mean and max of phi(e)); a candidate's score is
g(e_c) . h. The candidates are the hidden card and negatives: `lobby_tier` draws pool cards of
the lobby's types within one Tier of the hidden card, `in_batch` uses the other questions'
hidden cards. Warbands come from the player's end-of-turn warbands and, with `opponents`, from
the opponents' warbands the player saw (cards slots of the observation; a warband shown in many
decisions is used once).

The trained `CardEncoder` loads into a `tokens` network like the pairwise one
(`TokenActorCritic.load_card_encoder`).
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from taverngym.pick import data as D
from taverngym.pick.metric import LobbyTierNegatives

OPP = slice(75, 124)  # opponents' last seen warbands, 7 x 7 (obs.rs)


def warbands(d, table, games=None, opponents=True, min_cards=3):
    """(boards [M, 7], lobby [M]): distinct warbands of at least `min_cards` cards."""
    rows = np.arange(len(d["game"])) if games is None else np.flatnonzero(
        np.isin(d["game"], games))
    boards, lobby, _ = D.end_of_turn_boards(
        {k: d[k][rows] for k in ("features", "cards", "game")}, table)
    out_b, out_l = [boards], [lobby]
    if opponents:
        opp = table.normal[d["cards"][rows, OPP]].reshape(len(rows), 7, 7)
        lob = D.lobby_bits(d["features"][rows])
        flat = np.concatenate([opp.reshape(-1, 7), np.repeat(lob, 7)[:, None],
                               np.repeat(d["game"][rows], 7)[:, None]], axis=1)
        flat = np.unique(flat, axis=0)
        out_b.append(flat[:, :7])
        out_l.append(flat[:, 7])
    b, lo = np.concatenate(out_b), np.concatenate(out_l)
    keep = (b > 0).sum(1) >= min_cards
    return b[keep], lo[keep]


class Context(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.out = nn.Linear(2 * hidden, hidden)
        self.cand = nn.Linear(dim, hidden)

    def forward(self, e_ctx, mask):
        x = self.phi(e_ctx)
        m = mask.unsqueeze(-1).float()
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        mx = x.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        return self.out(torch.cat([mean, mx], -1))


def pretrain_masked(encoder, table, boards, lobby, negatives="lobby_tier+in_batch", steps=2000,
                    batch=512, k=32, lr=3e-3, residual_l2=1e-2, seed=0, log=None):
    """Train `encoder` in place; returns the losses."""
    names = negatives.split("+")
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    ctx = Context(encoder.dim, encoder.dim)
    boards_t = torch.as_tensor(boards, dtype=torch.long)
    lobby_t = torch.as_tensor(lobby, dtype=torch.long)
    nz = boards[boards > 0]
    sampler = (LobbyTierNegatives(table, nz, nz) if "lobby_tier" in names else None)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(ctx.parameters()), lr=lr)
    losses = []
    encoder.train()
    for step in range(steps):
        i = torch.randint(len(boards_t), (batch,), generator=g)
        b = boards_t[i]
        present = b > 0
        # one present card per warband is the question
        pick = torch.multinomial(present.float(), 1, generator=g).squeeze(1)
        target = b[torch.arange(batch), pick]
        ctx_cards = b.clone()
        ctx_cards[torch.arange(batch), pick] = 0
        ctx_cards[ctx_cards == target.unsqueeze(1)] = 0  # copies of it say too much
        h = ctx(encoder(ctx_cards), ctx_cards > 0)
        cand = ctx.cand(encoder(target))
        parts = [(cand * h).sum(-1, keepdim=True)]
        if sampler is not None:
            neg = sampler(target, target, lobby_t[i], k)
            parts.append(torch.einsum("bh,bkh->bk", h, ctx.cand(encoder(neg))))
        if "in_batch" in names:
            same = target.unsqueeze(0) == target.unsqueeze(1)
            parts.append((h @ cand.T).masked_fill(same, float("-inf")))
        logits = torch.cat(parts, 1) / encoder.dim ** 0.5
        loss = F.cross_entropy(logits, torch.zeros(batch, dtype=torch.long))
        loss = loss + residual_l2 * encoder.residual_penalty(target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log and (step + 1) % 500 == 0:
            log(f"  masked pretrain step {step + 1}: loss {np.mean(losses[-500:]):.3f}")
    encoder.eval()
    return losses
