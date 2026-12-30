"""What each minion would sell for, for observations saved before the engine wrote it itself.

The observation ends with the sell values of the warband, the hand and the Tavern (`SELL_F`,
`crates/taverngym/src/obs.rs`). It follows from the rest of the observation, so older recordings
of human decisions need not be extracted again."""

import functools
import json

import numpy as np

N_MISC = 19  # cards before the warband's (`tokens.N_MISC`)
F_LOST = 28  # "lost the last combat" among the global features
SHELL = "BG24_018"  # Tortollan Blue Shell: sells for 5 (Golden 10) after a loss


@functools.cache
def _table():
    import taverngym

    cat = json.loads(taverngym.catalog_json())
    ids = {c["id"]: i + 1 for i, c in enumerate(cat)}
    minion = np.array([False] + [c["kind"] == "minion" for c in cat])
    return minion, ids[SHELL], ids[SHELL + "_G"]


def sell_values(features, cards):
    """The sell block [N, SELL_F] of observations [N, .] under the default rules."""
    import taverngym

    minion, shell, golden = _table()
    c = np.asarray(cards)[:, N_MISC:N_MISC + dict(taverngym.layout())["SELL_F"]]
    lost = np.asarray(features)[:, F_LOST, None] > 0.5
    gold = np.where(lost & (c == shell), 5, np.where(lost & (c == golden), 10, 1))
    return (np.where(minion[c], gold, 0) / 5).astype(np.float32)


def with_sell_values(features, cards):
    """`features` with the sell block, whether or not they came with one."""
    import taverngym

    n = taverngym.OBS_FLOATS - dict(taverngym.layout())["SELL_F"]
    if features.shape[1] not in (n, taverngym.OBS_FLOATS):
        raise ValueError(f"observations of {features.shape[1]} numbers: this build has "
                         f"{taverngym.OBS_FLOATS}")
    return np.concatenate([features[:, :n], sell_values(features, cards)], 1)
