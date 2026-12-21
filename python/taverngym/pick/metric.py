"""Metric learning of card embeddings from co-picked cards (InfoNCE).

For a positive pair (a, b) the loss asks e(a) to be closer to e(b) than to K negatives. The
negatives are cards that could have been in that game's Tavern at about the same time: pool
cards whose type is in the lobby (or neutral) and whose Tier is within one of b's, drawn with
probability ~ frequency^0.75 (frequency in the positive pairs, plus one). Drawing them from the
same lobby and Tier band keeps the embedding from learning only "same type, same Tier", which
the attributes already say.

Negative samplers are named (`NEGATIVE_SOURCES`) so that others (such as cards left in the
Tavern) can be added and compared later.
"""

import numpy as np
import torch
import torch.nn.functional as F


class LobbyTierNegatives:
    def __init__(self, table, a, b, tier_band=1, device="cpu"):
        cand = np.flatnonzero(table.pool)
        freq = np.bincount(np.concatenate([a, b]), minlength=table.n)[cand] + 1.0
        self.cand = torch.as_tensor(cand, device=device)
        self.w = torch.as_tensor(freq ** 0.75, dtype=torch.float32, device=device)
        self.races = torch.as_tensor(table.races[cand], device=device)
        self.tier = torch.as_tensor(table.tier[cand], device=device)
        self.tier_of = torch.as_tensor(table.tier, device=device)
        self.band = tier_band

    def __call__(self, a, b, lobby, k):
        r = self.races.unsqueeze(0)
        lob = lobby.unsqueeze(1)
        ok = (r == 0) | (r == ((1 << 11) - 1)) | ((r & lob) != 0)
        ok &= (self.tier.unsqueeze(0) - self.tier_of[b].unsqueeze(1)).abs() <= self.band
        c = self.cand.unsqueeze(0)
        ok &= (c != a.unsqueeze(1)) & (c != b.unsqueeze(1))
        w = self.w.unsqueeze(0) * ok
        empty = w.sum(1) == 0
        w[empty] = self.w
        return self.cand[torch.multinomial(w, k, replacement=True)]


NEGATIVE_SOURCES = {"lobby_tier": LobbyTierNegatives}


def info_nce(encoder, a, b, neg, tau=0.1):
    za = F.normalize(encoder(a), dim=-1)
    zb = F.normalize(encoder(b), dim=-1)
    zn = F.normalize(encoder(neg), dim=-1)
    pos = (za * zb).sum(-1, keepdim=True)
    negs = torch.einsum("bd,bkd->bk", za, zn)
    logits = torch.cat([pos, negs], dim=1) / tau
    return F.cross_entropy(logits, torch.zeros(len(a), dtype=torch.long, device=a.device))


def pretrain(encoder, table, pairs, negatives="lobby_tier", steps=2000, batch=512, k=32,
             lr=3e-3, tau=0.1, residual_l2=1e-2, seed=0, log=None):
    """Train `encoder` in place on positive `pairs` (a, b, lobby); returns the last losses."""
    a, b, lobby = (torch.as_tensor(x, dtype=torch.long) for x in pairs)
    if len(a) == 0:
        raise ValueError("no positive pairs")
    sampler = NEGATIVE_SOURCES[negatives](table, pairs[0], pairs[1])
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(encoder.parameters(), lr=lr)
    losses = []
    encoder.train()
    for step in range(steps):
        i = torch.randint(len(a), (batch,), generator=g)
        neg = sampler(a[i], b[i], lobby[i], k)
        loss = info_nce(encoder, a[i], b[i], neg, tau)
        loss = loss + residual_l2 * encoder.residual_penalty(torch.cat([a[i], b[i]]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log and (step + 1) % 500 == 0:
            log(f"  pretrain step {step + 1}: loss {np.mean(losses[-500:]):.3f}")
    encoder.eval()
    return losses


@torch.no_grad()
def neighbours(encoder, table, idx, k=5, among=None):
    """The k nearest cards (cosine) to each card in `idx`, among `among` (default: pool)."""
    among = np.flatnonzero(table.pool) if among is None else np.asarray(among)
    z = F.normalize(encoder(torch.as_tensor(among)), dim=-1)
    out = {}
    for i in idx:
        q = F.normalize(encoder(torch.as_tensor([i])), dim=-1)
        s = (z @ q.T).squeeze(1)
        order = [j for j in s.argsort(descending=True).tolist() if among[j] != i][:k]
        out[int(i)] = [(int(among[j]), float(s[j])) for j in order]
    return out
