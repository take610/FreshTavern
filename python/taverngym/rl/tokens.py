"""Actor-critic network with a token per card (`--arch tokens`).

`model.ActorCritic` flattens the observation: a card means something else in every slot, and how
well a Tavern card fits the warband has to be learned for each pair of slots. Here every card is
a token (warband, hand, Tavern, choices, hero, trinkets..., one more for the rest of the
observation and one per opponent), self-attention lets the tokens look at one another, and an
action is scored from the tokens it acts on: buying from the Tavern card, selling from the
minion, magnetizing from the hand card and its target.

With `pair` (new networks), the score of buying a card also gets a term for each card of the
warband and of the hand: how well the two go together, whatever else is on the board. Together with
the task of `taverngym.rl.fit` it makes purchases follow the warband (docs/FINDINGS.md, F15).

With `inputs="digits"` the network also gets the turn, health, armor and Gold as base-4 digits
(`digits`), on every token and as a term of each card's own for buying, selling and playing it,
and of the opponents only the next one. At the size they have in the observation it hardly looks
at these numbers, and the other opponents do not help it (docs/FINDINGS.md, F28).

A card's embedding is a function of its attributes (Tier, types, keywords, words of its text:
`taverngym.pick.cards.CardTable`) plus a vector of its own, so that a card seen rarely starts
from what it says.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from taverngym.rl.model import PolicyBase, symlog

N_MISC = 19  # hero, powers, Deity, choice source, Quests with rewards, Secrets (obs.rs)
N_TRINKETS = 8
PAIR_DIM = 32
INPUTS = ("raw", "digits")
F_NEXT = 8  # "is the next opponent" among an opponent's public numbers (obs.rs)
# What `digits` writes in base 4: (global feature, its scale in obs.rs, digits).
DIGITS = ((0, 20, 3), (5, 40, 3), (6, 20, 3), (7, 10, 4))  # turn, health, armor, Gold
DIGIT_GAIN = 10  # makes Adam learn the weights on the digits this much faster (F30)
N_DIGITS = sum(n for _, _, n in DIGITS) + 7 + 2


def digits(features):
    """[B, N_DIGITS]: turn, health, armor and Gold in base 4 (each digit's logarithm, 0 to 1), a
    flag per Tavern Tier, and whether the last combat was won and lost."""
    out = []
    for i, scale, n in DIGITS:
        v = (features[:, i] * scale).round().clamp(0, 4 ** n - 1)
        out += [torch.log1p(torch.floor(v / 4 ** k) % 4) / math.log(4) for k in range(n)]
    tier = (features[:, 10] * 6).round()
    out += [(tier == k).float() for k in range(1, 8)]
    return torch.stack(out + [(features[:, 27] > 0.5).float(), (features[:, 28] > 0.5).float()], 1)


class _Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.dropout = heads, 0.0
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x, seen):
        b, n, d = x.shape
        p = self.dropout if self.training else 0.0
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(
            2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=seen, dropout_p=p)
        x = x + F.dropout(self.out(h.transpose(1, 2).reshape(b, n, d)), p, self.training)
        return x + F.dropout(self.ff(self.n2(x)), p, self.training)


class TokenActorCritic(PolicyBase):
    def __init__(self, obs_floats, obs_cards, n_cards, n_actions, attr_dim, hidden=128, layers=3,
                 heads=4, pair=False, inputs="raw"):
        super().__init__()
        if inputs not in INPUTS:
            raise ValueError(f"--inputs {inputs}: one of {INPUTS}")
        self.amp = False
        import taverngym

        self.dims = {"arch": "tokens", "obs_floats": obs_floats, "obs_cards": obs_cards,
                     "n_cards": n_cards, "n_actions": n_actions, "attr_dim": attr_dim,
                     "hidden": hidden, "layers": layers, "heads": heads, "pair": pair,
                     "inputs": inputs}
        g = self.lay = dict(taverngym.layout())
        self.n_glob = (g["GLOBAL_F"] + g["N_QUESTS"] * g["QUEST_F"] + g["PENDING_KINDS"])
        n_opp = g["N_OPP"] * g["N_BOARD"]
        items = g["N_HAND"] + g["N_SHOP"] + g["N_CHOICE"]
        self.at_sell = (self.n_glob + (g["N_BOARD"] + n_opp) * g["MINION_F"]
                        + items * g["ITEM_F"] + g["N_OPP"] * g["OPP_F"])
        # What each minion of the warband, the hand and the Tavern would sell for (obs.rs), at the
        # end of the observation; older networks do not have it (`upgrade`).
        self.n_sell = obs_floats - self.at_sell
        assert self.n_sell in (0, g["SELL_F"])
        assert obs_cards == (N_MISC + g["N_BOARD"] + items + N_TRINKETS + g["N_OPP"] + n_opp)
        d = hidden
        # Filled by `for_env`, or from a checkpoint.
        self.register_buffer("attrs", torch.zeros(n_cards, attr_dim))
        self.from_attrs = nn.Sequential(nn.Linear(attr_dim, d), nn.ReLU(), nn.Linear(d, d))
        self.own = nn.Embedding(n_cards, d, padding_idx=0)
        with torch.no_grad():
            self.own.weight.normal_(std=0.02)[0] = 0
        self.minion, self.item = nn.Linear(g["MINION_F"], d), nn.Linear(g["ITEM_F"], d)
        if self.n_sell:
            # Starts at zero, so that a network that gets the input later plays as before.
            self.sell = nn.Linear(1, d, bias=False)
            nn.init.zeros_(self.sell.weight)
        self.glob, self.opp = nn.Linear(self.n_glob, d), nn.Linear(g["OPP_F"], d)
        self.zone, self.slot = nn.Embedding(7, d), nn.Embedding(g["N_CHOICE"], d)
        self.blocks = nn.ModuleList(_Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.pi_glob, self.pi_board = nn.Linear(d, g["A_BUY"]), nn.Linear(d, 2)
        self.pi_buy, self.pi_choose = nn.Linear(d, 1), nn.Linear(d, 1)
        self.pi_play = nn.Linear(d, g["N_POS"])
        self.mag_q, self.mag_k = nn.Linear(d, d // 2), nn.Linear(d, d // 2)
        self.move_q, self.move_k = nn.Linear(d, d // 2), nn.Linear(d, d // 2)
        self.pair = pair
        if pair:
            self.pair_shop, self.pair_board, self.pair_hand = (
                nn.Linear(d, PAIR_DIM, bias=False) for _ in range(3))
            nn.init.normal_(self.pair_shop.weight, std=0.02)
        self.inputs = inputs
        if inputs == "digits":
            self.digits = nn.Linear(N_DIGITS, d, bias=False)
            self.card_digits = nn.Embedding(n_cards, N_DIGITS)
            nn.init.zeros_(self.digits.weight)
            nn.init.zeros_(self.card_digits.weight)
        self.v = nn.Linear(d, 1)
        for m in (self.pi_glob, self.pi_board, self.pi_buy, self.pi_choose, self.pi_play,
                  self.mag_q, self.move_q):
            nn.init.orthogonal_(m.weight, gain=0.01)
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.v.weight, gain=1.0)
        nn.init.zeros_(self.v.bias)

    @classmethod
    def for_env(cls, relations=False, **kw):
        """A network for this build. `relations` adds the types and mechanics a card's text
        rewards to its attributes (`CardTable(relations=True)`)."""
        import taverngym
        from taverngym.pick.cards import CardTable

        attrs = torch.as_tensor(CardTable(relations=relations).attrs, dtype=torch.float32)
        m = cls(taverngym.OBS_FLOATS, taverngym.OBS_CARDS, taverngym.N_CARDS,
                taverngym.N_ACTIONS, attr_dim=attrs.shape[1], **kw)
        m.attrs.copy_(attrs)
        return m

    @staticmethod
    def upgrade(ckpt, obs_floats):
        """Let a checkpoint from before the sell values load into this build, where it plays as it
        did. The optimizer's state no longer fits and is dropped."""
        import taverngym

        dims = ckpt["dims"]
        if dims["obs_floats"] == obs_floats - dict(taverngym.layout())["SELL_F"]:
            ckpt["dims"] = {**dims, "obs_floats": obs_floats}
            ckpt["env"] = {**ckpt["env"], "obs_floats": obs_floats}
            ckpt["model"] = {**ckpt["model"], "sell.weight": torch.zeros(dims["hidden"], 1)}
            ckpt["optimizer"] = None
        return ckpt

    @torch.no_grad()
    def load_card_encoder(self, enc):
        """Start the card embeddings from a pretrained `taverngym.pick.model.CardEncoder` of the
        same size and attributes: its f becomes `from_attrs`, its r becomes `own` (a Golden card
        gets its normal card's vector, as the encoder gives it)."""
        if not (enc.use_attr and enc.use_id) or enc.dim != self.own.embedding_dim:
            raise ValueError("needs an encoder with attributes and ids, of the token width")
        if enc.attrs.shape != self.attrs.shape or not torch.equal(enc.attrs, self.attrs):
            raise ValueError("the encoder was trained on other card attributes")
        self.from_attrs.load_state_dict(enc.f.state_dict())
        self.own.weight.copy_(enc.r.weight[enc.normal])
        self.own.weight[0] = 0

    def set_dropout(self, p):
        for b in self.blocks:
            b.dropout = p

    def set_amp(self, on):
        self.amp = bool(on)

    def _cards(self, idx):
        """Embeddings of card indices; an empty slot is zero."""
        if idx.numel() > len(self.attrs):  # the whole table once is cheaper
            e = self.from_attrs(self.attrs)[idx]
        else:
            e = self.from_attrs(self.attrs[idx])
        return (e + self.own(idx)) * (idx > 0).unsqueeze(-1)

    def _pairs(self, cards):
        """[B, N_SHOP]: how well each Tavern card goes with the warband and the hand."""
        g, at = self.lay, N_MISC
        n = g["N_BOARD"] + g["N_HAND"] + g["N_SHOP"]
        board, hand, shop = self._cards(cards[:, at:at + n]).split(
            [g["N_BOARD"], g["N_HAND"], g["N_SHOP"]], 1)
        have = self.pair_board(board).sum(1) + self.pair_hand(hand).sum(1)
        return (self.pair_shop(shop) @ have.unsqueeze(-1))[..., 0] / PAIR_DIM ** 0.5

    def _by_digits(self, features, cards):
        """What the digits add for each card of the warband, the hand and the Tavern."""
        g = self.lay
        n = [g["N_BOARD"], g["N_HAND"], g["N_SHOP"]]
        own = self.card_digits(cards[:, N_MISC:N_MISC + sum(n)])
        return (DIGIT_GAIN * own @ digits(features).unsqueeze(-1))[..., 0].split(n, 1)

    def encode(self, features, cards):
        """The tokens after attention: rest of the observation, warband, hand, Tavern, choices."""
        g, x, n = self.lay, symlog(features), len(features)
        at_f, at_c = self.n_glob, N_MISC
        e = self._cards(cards)
        glob = x[:, :self.n_glob]
        toks = [self.glob(glob).unsqueeze(1) + self.zone.weight[0]]
        seen = [torch.ones(n, 1, dtype=torch.bool, device=x.device)]
        if self.n_sell:
            # 0 for the usual 1 Gold and up to 10: at the size of the other inputs the network
            # hardly learns from it (docs/FINDINGS.md, F28).
            more = (features[:, self.at_sell:] * 5 - 1).clamp(0, 4) * 2.5
            sell = self.sell(more.unsqueeze(-1)).split(
                [g["N_BOARD"], g["N_HAND"], g["N_SHOP"]], 1)
        for z, (count, width, lin) in enumerate((
                (g["N_BOARD"], g["MINION_F"], self.minion), (g["N_HAND"], g["ITEM_F"], self.item),
                (g["N_SHOP"], g["ITEM_F"], self.item), (g["N_CHOICE"], g["ITEM_F"], self.item)), 1):
            f = x[:, at_f:at_f + count * width].reshape(n, count, width)
            toks.append(lin(f) + e[:, at_c:at_c + count] + self.zone.weight[z]
                        + self.slot.weight[:count])
            if self.n_sell and z <= len(sell):
                toks[-1] = toks[-1] + sell[z - 1]
            seen.append(f[..., 0] > 0)  # every slot begins with "present"
            at_f, at_c = at_f + count * width, at_c + count
        misc = torch.cat([torch.arange(N_MISC), torch.arange(at_c, at_c + N_TRINKETS)]).to(x.device)
        toks.append(e[:, misc] + self.zone.weight[5])
        seen.append(cards[:, misc] > 0)
        at_c += N_TRINKETS
        # An opponent (with "digits", the next one alone): its public numbers, its hero and the
        # warband it was last seen with.
        no, nb = g["N_OPP"], g["N_BOARD"]
        pub = x[:, at_f:at_f + no * g["OPP_F"]].reshape(n, no, -1)
        at_f += no * g["OPP_F"]
        mf = x[:, at_f:at_f + no * nb * g["MINION_F"]].reshape(n, no, nb, -1)
        there = (mf[..., 0] > 0).unsqueeze(-1)
        hero = e[:, at_c:at_c + no]
        band = e[:, at_c + no:at_c + no + no * nb].reshape(n, no, nb, -1)
        if self.inputs == "digits":
            is_next = (pub[..., F_NEXT] > 0).to(x.dtype)[:, None]  # [B, 1, N_OPP], one at most
            pub, hero = is_next @ pub, is_next @ hero
            mf, band = ((is_next @ z.flatten(2)).reshape(n, 1, nb, -1) for z in (mf, band))
            there, no = (mf[..., 0] > 0).unsqueeze(-1), 1
        band = self.minion(mf) + band
        band = (band * there).sum(2) / there.sum(2).clamp(min=1)
        toks.append(self.opp(pub) + hero + band + self.zone.weight[6])
        seen.append(pub[..., 0] > 0)
        t, seen = torch.cat(toks, 1), torch.cat(seen, 1)
        if self.inputs == "digits":
            t = t + DIGIT_GAIN * self.digits(digits(features)).unsqueeze(1)
        # Most slots are empty, and no token looks at an empty one: leave out as many as the
        # fullest observation of the batch allows. What comes out for an empty slot scores only
        # illegal actions.
        width = int(seen.sum(1).max())
        at = torch.argsort(seen.int(), dim=1, descending=True, stable=True)[:, :width]
        index = at.unsqueeze(-1).expand(-1, -1, t.shape[-1])
        packed, there = t.gather(1, index), seen.gather(1, at)[:, None, None]
        with torch.autocast(t.device.type, torch.bfloat16, enabled=self.amp):
            for b in self.blocks:
                packed = b(packed, there)
        t = torch.zeros_like(t).scatter(1, index, packed.to(t.dtype))
        return self.norm(t).split(
            [1, g["N_BOARD"], g["N_HAND"], g["N_SHOP"], g["N_CHOICE"],
             N_MISC + N_TRINKETS + no], 1)[:5]

    def value_input(self, features, cards):
        """What the value head `v` reads (PPO's warm-up trains that head alone)."""
        return self.encode(features, cards)[0][:, 0]

    def forward(self, features, cards, mask):
        """Masked logits [B, n_actions] and values [B]."""
        glob, board, hand, shop, choice = self.encode(features, cards)
        on_board = self.pi_board(board)
        scale = self.mag_k.out_features ** 0.5
        magnetize = self.mag_q(hand) @ self.mag_k(board).transpose(1, 2) / scale
        move = self.move_q(board) @ self.move_k(board).transpose(1, 2) / scale
        buy = self.pi_buy(shop)[..., 0]
        if self.pair:
            buy = buy + self._pairs(cards)
        sell, play = on_board[..., 0], self.pi_play(hand)
        if self.inputs == "digits":
            on_sell, on_play, on_buy = self._by_digits(features, cards)
            sell, play, buy = sell + on_sell, play + on_play.unsqueeze(-1), buy + on_buy
        logits = torch.cat([  # in the order of the actions (taverngym.layout)
            self.pi_glob(glob[:, 0]), buy, sell,
            on_board[..., 1], self.pi_choose(choice)[..., 0], play.flatten(1),
            magnetize.flatten(1), move.flatten(1)], 1)
        logits = logits.masked_fill(~mask, torch.finfo(torch.float32).min)
        return logits, self.v(glob[:, 0]).squeeze(-1)
