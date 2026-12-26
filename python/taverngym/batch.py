"""Batched environment: many eight-player games stepped together.

Each game is a full lobby. You control the seats in `controlled` (e.g. `(0,)` for one
learner against seven scripted bots, or `range(8)` for self-play); scripted bots play the
others. A *slot* is one controlled seat of one game: slot `i` is seat `controlled[i % k]` of
game `i // k`, with `k = len(controlled)`.

    env = BatchEnv(n_games=64, seed=0, controlled=(0,), threads=8)
    obs = env.observe()
    while training:
        actions = policy(obs["features"], obs["cards"], obs["action_mask"])  # int per slot
        rewards, dones, info = env.step(actions)
        obs = env.observe()

`observe()["ready"]` says which slots must act now; actions of the other slots are ignored.
Several seats of one game can be ready at once (the recruit phase is simultaneous). The
reward is the placement reward (1st = 1, last = -1) when a seat's episode ends, plus
`illegal_penalty` for a rejected action. A game whose controlled seats have all finished
starts again with a new seed. Results do not depend on `threads`.
"""

import json

import numpy as np

from taverngym._core import N_ACTIONS, OBS_CARDS, OBS_FLOATS
from taverngym._core import BatchEnv as _BatchEnv
from taverngym._core import Game


class BatchEnv:
    def __init__(self, n_games, seed=0, controlled=(0,), config=None, threads=1):
        config_json = json.dumps(config) if config is not None else None
        self._env = _BatchEnv(int(n_games), int(seed), [int(p) for p in controlled],
                              config_json, int(threads))

    @property
    def n_games(self):
        return self._env.n_games

    @property
    def n_slots(self):
        return self._env.n_slots

    @property
    def controlled(self):
        return tuple(self._env.controlled)

    @property
    def illegal_penalty(self):
        return self._env.illegal_penalty

    @illegal_penalty.setter
    def illegal_penalty(self, value):
        self._env.illegal_penalty = float(value)

    def slot(self, i):
        """(game index, seat) of slot `i`."""
        k = len(self.controlled)
        return i // k, self.controlled[i % k]

    def observe(self):
        """Per slot: `features` float32 [n_slots, OBS_FLOATS], `cards` int32
        [n_slots, OBS_CARDS] (card embedding indices, 0 = empty), `action_mask` bool
        [n_slots, N_ACTIONS] and `ready` bool [n_slots]."""
        f, c, m, r = self._env.observe()
        n = self.n_slots
        return {
            "features": np.frombuffer(f, dtype="<f4").reshape(n, OBS_FLOATS).copy(),
            "cards": np.frombuffer(c, dtype="<i4").reshape(n, OBS_CARDS).copy(),
            "action_mask": np.frombuffer(m, dtype=np.uint8).reshape(n, N_ACTIONS).astype(bool),
            "ready": np.frombuffer(r, dtype=np.uint8).astype(bool),
        }

    def step(self, actions):
        """Apply one action per slot. Returns (rewards float32 [n_slots], dones bool
        [n_slots], info) with `info["placement"]` (uint8, the final placement where done;
        0 if a simulator guard stopped the game), `info["rejected"]` (bool) and
        `info["practice"]` (uint8, the turn the game began on when it began in the middle, else
        0: see `set_practice`)."""
        a = np.ascontiguousarray(np.asarray(actions).reshape(-1), dtype="<i8")
        if a.shape[0] != self.n_slots:
            raise ValueError(f"{a.shape[0]} actions for {self.n_slots} slots")
        rw, dn, pl, rj, pr = self._env.step(a.tobytes())
        return (
            np.frombuffer(rw, dtype="<f4").copy(),
            np.frombuffer(dn, dtype=np.uint8).astype(bool),
            {
                "placement": np.frombuffer(pl, dtype=np.uint8).copy(),
                "rejected": np.frombuffer(rj, dtype=np.uint8).astype(bool),
                "practice": np.frombuffer(pr, dtype=np.uint8).copy(),
            },
        )

    def bot_actions(self):
        """The scripted bot's action for every ready slot, -1 for the others (int64
        [n_slots]). Asking does not move the games' random streams: use it as a teacher for
        imitation learning or as a baseline policy."""
        return np.frombuffer(self._env.bot_actions(), dtype="<i8").copy()

    def set_recordings(self, recordings):
        """The recorded games that opponents can play (`taverngym.replay` `boards`): a list of
        dicts, weakest first. Every game starts again. Returns how many."""
        return self._env.set_recordings(json.dumps(recordings))

    def set_recorded_mix(self, share, start=0.0, end=1.0):
        """Each seat you do not control plays, with chance `share`, a recorded game drawn from
        the part `start`..`end` of the list, else the scripted bot. Holds for the games that
        start from now on; `restart()` applies it to all at once."""
        self._env.set_recorded_mix(float(share), float(start), float(end))

    def set_practice(self, share, first_turn=1, last_turn=99):
        """Begin a `share` of the games in the middle, on a turn of `first_turn`..`last_turn`: seat
        0 takes a human's place at the start of that turn (the `starts` of the recordings) and
        every other seat plays a recording, so other controlled seats sit the game out. Only
        seat 0 can learn from it. Holds for the games that start from now on."""
        self._env.set_practice(float(share), int(first_turn), int(last_turn))

    def set_learners(self, seats):
        """The controlled seats a game goes on for (default: all of them). A game starts again
        when these have finished, whatever the other controlled seats do."""
        self._env.set_learners([int(p) for p in seats])

    def restart(self):
        """Start every game again from its first episode."""
        self._env.restart()

    def save(self, i):
        """Game `i` and its episode state as JSON; `load(i, s)` restores it exactly."""
        return self._env.save(int(i))

    def load(self, i, state):
        self._env.load(int(i), state)

    def episode_index(self, i):
        return self._env.episode_index(int(i))

    def game(self, i) -> Game:
        """An independent copy of game `i` (inspect it with `view`, `state_json`...)."""
        return self._env.game(int(i))
