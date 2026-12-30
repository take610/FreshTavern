"""Actor-critic network for TavernGym observations.

The observation is a numeric vector (`features`, OBS_FLOATS floats) and a list of card
indices (`cards`, OBS_CARDS entries into the N_CARDS vocabulary, 0 = empty). Each card slot
gets a learned embedding; the embeddings are concatenated in slot order (a slot's position in
the list says where the card is: warband, hand, Tavern, choice...) and joined with the
features before a shared trunk. The policy head gives one logit per action; illegal actions
are masked out. The value head estimates the placement reward.

`taverngym.rl.tokens` has the other architecture (`--arch tokens`), with the same interface.
"""

import json
import os
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical


def resolve_device(device="auto"):
    """The torch device for a `--device` value: "auto" is the first CUDA GPU when PyTorch
    sees one (a CUDA build of PyTorch and an NVIDIA driver), else the CPU; any other value
    ("cpu", "cuda", "cuda:1") is used as given, and asking for CUDA without it fails here
    rather than in the middle of a run."""
    if device in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"--device {device}: PyTorch sees no CUDA GPU (torch "
                           f"{torch.__version__}, CUDA build: {torch.version.cuda}). Install a "
                           "CUDA build of PyTorch, or use --device cpu.")
    return dev


def setup_torch(device, threads):
    """Thread count, and TF32 matrix products on GPUs that have them, for a training run."""
    torch.set_num_threads(threads)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")


def device_info(device):
    """A one-line description of `device` for the start of a run's output."""
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        return f"{device}: {p.name}, {p.total_memory / 2**30:.1f} GiB (torch {torch.__version__})"
    return f"{device} (torch {torch.__version__}, {torch.get_num_threads()} threads)"


def symlog(x):
    """sign(x) * log(1 + |x|): keeps small values, compresses large stats (attack, health)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


class PolicyBase(nn.Module):
    """What every policy network does with its `forward` (masked logits, values)."""

    def set_dropout(self, p):
        """Dropout while training; a network without any ignores it."""

    def set_amp(self, on):
        """bfloat16 in the attention layers (`--amp`); a network without any ignores it."""

    @torch.no_grad()
    def act(self, features, cards, mask, greedy=False, temperature=1.0):
        """(actions, log-probabilities, values) for a batch of observations. A `temperature`
        below 1 favours the likelier actions; `greedy` always takes the likeliest."""
        logits, value = self(features, cards, mask)
        logits = logits / temperature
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


class ActorCritic(PolicyBase):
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

    def value_input(self, features, cards):
        """What the value head `v` reads (PPO's warm-up trains that head alone)."""
        return self.encode(features, cards)

    def forward(self, features, cards, mask):
        """Masked logits [B, n_actions] and values [B]."""
        h = self.encode(features, cards)
        logits = self.pi(h).masked_fill(~mask, torch.finfo(torch.float32).min)
        return logits, self.v(h).squeeze(-1)


ARCHS = ("mlp", "tokens")


def new_model(cfg):
    """A fresh network for this build from the `arch`, `hidden`, `layers` and `card_dim` of a
    training config (0: the default of the architecture)."""
    kw = {k: v for k in ("hidden", "layers") if (v := getattr(cfg, k))}
    if cfg.arch == "tokens":
        from taverngym.rl.tokens import TokenActorCritic

        return TokenActorCritic.for_env(pair=True, relations=getattr(cfg, "card_relations", False),
                                        inputs=getattr(cfg, "inputs", "raw"), **kw)
    if cfg.arch != "mlp":
        raise ValueError(f"--arch {cfg.arch}: one of {ARCHS}")
    return ActorCritic.for_env(card_dim=cfg.card_dim, **kw)


def _model_from_dims(dims):
    dims = dict(dims)
    if dims.pop("arch", "mlp") == "tokens":
        from taverngym.rl.tokens import TokenActorCritic

        return TokenActorCritic(**dims)
    return ActorCritic(**dims)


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
    """Write a checkpoint atomically (a temporary file renamed over `path`), so a run stopped
    while saving never leaves a truncated file behind."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "dims": model.dims,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "env": env_signature(),
        **extra,
    }, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, strict_env=True):
    """(model, checkpoint dict). With `strict_env`, refuse a checkpoint whose observation or
    action sizes differ from this build's."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    here = env_signature()
    if ckpt["dims"].get("arch") == "tokens":
        from taverngym.rl.tokens import TokenActorCritic

        ckpt = TokenActorCritic.upgrade(ckpt, here["obs_floats"])
    keys = ("obs_floats", "obs_cards", "n_cards", "n_actions")
    diff = {k: (ckpt["env"].get(k), here[k]) for k in keys if ckpt["env"].get(k) != here[k]}
    if diff and strict_env:
        raise ValueError(f"checkpoint {path} was trained on another environment layout "
                         f"(saved, current): {diff}")
    model = _model_from_dims(ckpt["dims"])
    model.load_state_dict(ckpt["model"])
    return model, ckpt


class RulesMismatchWarning(UserWarning):
    """A checkpoint is played under other rules than it was trained with."""


def checkpoint_rules(ckpt):
    """(recorded, rules): the `RulesConfig` fields a checkpoint was trained with. BC and PPO
    keep them in the checkpoint's `config` (None: the default rules). `recorded` is False
    when the checkpoint does not say (one from behaviour cloning on replays, or one saved
    without a config)."""
    if "rules" in ckpt:
        return True, ckpt["rules"]
    cfg = ckpt.get("config")
    if isinstance(cfg, dict) and "rules" in cfg:
        return True, cfg["rules"]
    return False, None


def _resolved_rules(rules):
    """`rules` over the defaults, so that `None`, `{}` and a field set to its default compare
    equal."""
    import taverngym

    return {**json.loads(taverngym.default_config_json()), **(rules or {})}


def rules_for_checkpoint(ckpt, rules=None, name="checkpoint"):
    """The rules to play a checkpoint under: `rules` when given (`{}` for the default rules),
    otherwise the ones it was trained with. Warns (`RulesMismatchWarning`) when the given
    rules differ from the recorded ones."""
    recorded, trained = checkpoint_rules(ckpt)
    if rules is None:
        return trained
    if recorded and _resolved_rules(rules) != _resolved_rules(trained):
        warnings.warn(f"{name} was trained with rules {json.dumps(trained)} but is played "
                      f"with {json.dumps(rules)}", RulesMismatchWarning, stacklevel=2)
    return rules
