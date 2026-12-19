"""Actor-critic network for TavernGym observations.

The observation is a numeric vector (`features`, OBS_FLOATS floats) and a list of card
indices (`cards`, OBS_CARDS entries into the N_CARDS vocabulary, 0 = empty). Each card slot
gets a learned embedding; the embeddings are concatenated in slot order (a slot's position in
the list says where the card is: warband, hand, Tavern, choice...) and joined with the
features before a shared trunk. The policy head gives one logit per action; illegal actions
are masked out. The value head estimates the placement reward.
"""

import torch
from torch import nn
from torch.distributions import Categorical


def symlog(x):
    """sign(x) * log(1 + |x|): keeps small values, compresses large stats (attack, health)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


class ActorCritic(nn.Module):
    def __init__(self, obs_floats, obs_cards, n_cards, n_actions, card_dim=32, hidden=512,
                 layers=3):
        super().__init__()
        self.dims = {"obs_floats": obs_floats, "obs_cards": obs_cards, "n_cards": n_cards,
                     "n_actions": n_actions, "card_dim": card_dim, "hidden": hidden,
                     "layers": layers}
        self.card_emb = nn.Embedding(n_cards, card_dim, padding_idx=0)
        inp = obs_floats + obs_cards * card_dim
        trunk = []
        for i in range(layers):
            trunk += [nn.Linear(inp if i == 0 else hidden, hidden), nn.LayerNorm(hidden),
                      nn.ReLU()]
        self.trunk = nn.Sequential(*trunk)
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, gain=0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v.weight, gain=1.0)
        nn.init.zeros_(self.v.bias)

    @classmethod
    def for_env(cls, **kw):
        import taverngym

        return cls(taverngym.OBS_FLOATS, taverngym.OBS_CARDS, taverngym.N_CARDS,
                   taverngym.N_ACTIONS, **kw)

    def encode(self, features, cards):
        """The shared trunk's output [B, hidden]."""
        x = torch.cat([symlog(features), self.card_emb(cards).flatten(1)], dim=1)
        return self.trunk(x)

    def forward(self, features, cards, mask):
        """Masked logits [B, n_actions] and values [B]."""
        h = self.encode(features, cards)
        logits = self.pi(h).masked_fill(~mask, torch.finfo(torch.float32).min)
        return logits, self.v(h).squeeze(-1)

    @torch.no_grad()
    def act(self, features, cards, mask, greedy=False):
        """(actions, log-probabilities, values) for a batch of observations."""
        logits, value = self(features, cards, mask)
        if greedy:
            a = logits.argmax(-1)
            return a, torch.zeros_like(value), value
        dist = Categorical(logits=logits)
        a = dist.sample()
        return a, dist.log_prob(a), value

    def evaluate(self, features, cards, mask, actions):
        """(log-probabilities of `actions`, entropy, values), with gradients."""
        logits, value = self(features, cards, mask)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value


def env_signature():
    """What a checkpoint must match to be loaded into this build: the observation and action
    sizes and the card vocabulary (a new patch that adds cards changes N_CARDS)."""
    import taverngym

    return {
        "obs_floats": taverngym.OBS_FLOATS,
        "obs_cards": taverngym.OBS_CARDS,
        "n_cards": taverngym.N_CARDS,
        "n_actions": taverngym.N_ACTIONS,
        "game_version": taverngym.game_version(),
    }


def save_checkpoint(path, model, optimizer=None, **extra):
    torch.save({
        "dims": model.dims,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "env": env_signature(),
        **extra,
    }, path)


def load_checkpoint(path, strict_env=True):
    """(model, checkpoint dict). With `strict_env`, refuse a checkpoint whose observation or
    action sizes differ from this build's."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    here = env_signature()
    keys = ("obs_floats", "obs_cards", "n_cards", "n_actions")
    diff = {k: (ckpt["env"].get(k), here[k]) for k in keys if ckpt["env"].get(k) != here[k]}
    if diff and strict_env:
        raise ValueError(f"checkpoint {path} was trained on another environment layout "
                         f"(saved, current): {diff}")
    model = ActorCritic(**ckpt["dims"])
    model.load_state_dict(ckpt["model"])
    return model, ckpt
