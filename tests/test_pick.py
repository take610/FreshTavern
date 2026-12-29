"""Pick-rate models and card metric learning (`taverngym.pick`); skipped without PyTorch."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import taverngym
from taverngym.pick import data as D
from taverngym.pick import experiment as X
from taverngym.pick.cards import CardTable
from taverngym.pick.metric import LobbyTierNegatives, pretrain
from taverngym.pick.model import CardEncoder, PickModel


@pytest.fixture(scope="module")
def table():
    return CardTable()


def synthetic(table, n_games=24, turns=8, seed=0):
    """Games whose warbands and buys follow one lobby type: the bought card is the offered
    card of that type."""
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(table.pool)
    rows = {k: [] for k in ("features", "cards", "mask", "action", "placement", "game")}
    for g in range(n_games):
        lobby = rng.choice(11, 5, replace=False)
        theme = lobby[0]
        mine = pool[(table.races[pool] >> theme & 1) == 1]
        other = pool[table.races[pool] == 0]
        for t in range(1, turns + 1):
            f = np.zeros(taverngym.OBS_FLOATS, np.float32)
            f[D.F_TURN] = t / 20
            f[D.F_TIER] = min(6, 1 + t // 2) / 6
            f[D.F_LOBBY.start + lobby] = 1
            c = np.zeros(taverngym.OBS_CARDS, np.int32)
            c[D.BOARD.start:D.BOARD.start + 4] = rng.choice(mine, 4)
            c[D.SHOP.start:D.SHOP.start + 4] = rng.choice(other, 4)
            y = rng.integers(4)
            c[D.SHOP.start + y] = rng.choice(mine)
            m = np.zeros(taverngym.N_ACTIONS, bool)
            m[D.A_BUY:D.A_BUY + 4] = True
            for k, v in zip(rows, (f, c, m, D.A_BUY + y, 1 + g % 8, g)):
                rows[k].append(v)
    return {k: np.array(v) for k, v in rows.items()}


def test_layout_matches_the_engine():
    D.check_layout()


def test_buys_and_pairs(table):
    d = synthetic(table)
    buys = D.extract_buys(d, table)
    assert len(buys) == len(d["action"])
    assert (buys.chosen > 0).all() and table.pool[buys.chosen].all()
    a, b, _ = D.positive_pairs(d, table, buys, ("board", "buy_context"))
    assert len(a) > 0 and (a != b).all()
    a2, _, _ = D.positive_pairs(d, table, buys, ("board",), games=np.array([0, 1]))
    assert 0 < len(a2) < len(a)


def test_negatives_respect_lobby_and_tier(table):
    pool = np.flatnonzero(table.pool)
    s = LobbyTierNegatives(table, pool[:50], pool[50:100])
    lobby = torch.full((20,), 0b11111, dtype=torch.long)
    a = torch.as_tensor(pool[:20])
    b = torch.as_tensor(pool[20:40])
    neg = s(a, b, lobby, 16).numpy()
    assert table.race_ok(neg, 0b11111).all()
    assert (np.abs(table.tier[neg] - table.tier[b.numpy()][:, None]) <= 1).all()


def test_pick_model_ignores_slot_order_and_masks_empty_slots(table):
    torch.manual_seed(0)
    enc = CardEncoder(table, 8, 16)
    model = PickModel(table.n, 20, enc, 16).eval()
    pool = torch.as_tensor(np.flatnonzero(table.pool))
    shop = torch.zeros(2, 8, dtype=torch.long)
    shop[:, :3] = pool[:3]
    board = torch.zeros(2, 7, dtype=torch.long)
    board[0, :3] = pool[10:13]
    board[1, :3] = pool[10:13].flip(0)
    hand = torch.zeros(2, 10, dtype=torch.long)
    logits = model(shop, board, hand, torch.zeros(2, 20))
    assert torch.isinf(logits[:, 3:]).all() and torch.isfinite(logits[:, :3]).all()
    assert torch.allclose(logits[0, :3], logits[1, :3], atol=1e-5)


def test_golden_cards_share_the_normal_embedding(table):
    golden = next(i for i in range(1, table.n) if table.normal[i] != i)
    enc = CardEncoder(table, 8, 16)
    x = enc(torch.as_tensor([golden, table.normal[golden]]))
    assert torch.equal(x[0], x[1])


def test_pretraining_lowers_the_loss(table):
    d = synthetic(table)
    buys = D.extract_buys(d, table)
    pairs = D.positive_pairs(d, table, buys, ("board",))
    enc = CardEncoder(table, 8, 16)
    losses = pretrain(enc, table, pairs, steps=150, batch=64, k=8)
    assert np.mean(losses[-20:]) < np.mean(losses[:20])


def test_experiment_runs_every_variant(table, tmp_path):
    d = synthetic(table)
    path = tmp_path / "d.npz"
    np.savez(path, **d)
    cfg = X.ExperimentConfig(data=str(path), fracs=(1.0,), seeds=(0,), archetypes=False,
                             pretrain_steps=20, epochs=3, dim=8, hidden=16, torch_threads=1)
    res = X.run(cfg, log=lambda *_: None)
    assert [r["variant"] for r in res] == list(X.VARIANTS)
    assert all(np.isfinite(r["nll"]) and 0 <= r["top1"] <= 1 for r in res)
    assert "Held-out games" in X.summarize(res)


def test_exported_json_scores_like_the_model(table, tmp_path):
    import json

    from taverngym.pick.export import score, train_and_export

    d = synthetic(table)
    path = tmp_path / "d.npz"
    np.savez(path, **d)
    cfg = X.ExperimentConfig(pretrain_steps=20, epochs=2, dim=8, hidden=16, torch_threads=1)
    model, _, _ = train_and_export(str(path), tmp_path / "m.json", "pre_ft", cfg=cfg,
                                   log=lambda *_: None)
    doc = json.loads((tmp_path / "m.json").read_text())
    buys = D.extract_buys(d, table)
    t = X._tensors(buys)
    for r in range(3):
        logits = model(t["shop"][r:r + 1], t["board"][r:r + 1], t["hand"][r:r + 1],
                       t["glob"][r:r + 1])
        want = torch.softmax(logits / doc["temperature"], -1)[0].detach().numpy()
        ids = lambda xs: [table.ids[x] for x in xs if x > 0]
        shop = [table.ids[x] if x > 0 else None for x in buys.shop[r]]
        got = score(doc, shop, ids(buys.board[r]), ids(buys.hand[r]), buys.glob[r])
        assert np.allclose(got, want, atol=1e-4)


@pytest.mark.parametrize("negatives", ["in_batch", "in_batch+lobby_tier"])
def test_in_batch_negatives_train(table, negatives):
    d = synthetic(table)
    buys = D.extract_buys(d, table)
    pairs = D.positive_pairs(d, table, buys, ("board",))
    enc = CardEncoder(table, 8, 16)
    losses = pretrain(enc, table, pairs, negatives, steps=150, batch=64, k=8)
    assert np.isfinite(losses).all() and np.mean(losses[-20:]) < np.mean(losses[:20])


def test_in_batch_skips_the_same_card(table):
    from taverngym.pick.metric import info_nce

    enc = CardEncoder(table, 8, 16)
    pool = np.flatnonzero(table.pool)
    a = torch.as_tensor(pool[[0, 1]])
    b = torch.as_tensor(pool[[2, 2]])  # both pairs have the same positive: no negatives left
    loss = info_nce(enc, a, b, None, in_batch=True)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        pretrain(enc, table, (a.numpy(), b.numpy(), np.zeros(2, int)), "nope", steps=1)


def test_stability_summary():
    from taverngym.pick.stability import summarize

    rows = [{"negatives": "in_batch", "encoder": "id", "seed": 0, "card": c, "bought": c,
             "overlap": 0.2 * (c % 6), "same_type": 0.5} for c in range(1, 40)]
    md = summarize(rows)
    assert "| in_batch | id |" in md and "bought 100+" in md


def test_relations_name_the_types_a_card_rewards():
    from taverngym.pick.cards import PAYOFFS, text_relations

    r = text_relations("Give your <b>Murlocs</b> +2/+2. After you cast a spell, gain 1 Gold.", 0)
    assert r[5] == 1 and r[11 + 5] == 1  # Murloc named, and not the card's own type
    assert r[22 + list(PAYOFFS).index("spell")] == 1
    own = text_relations("Your other Murlocs have +2 Attack.", 1 << 5)
    assert own[5] == 1 and own[11 + 5] == 0
    plain = CardTable()
    rel = CardTable(relations=True)
    assert rel.attrs.shape[1] == plain.attrs.shape[1] + 22 + len(PAYOFFS)


def test_tokens_start_from_a_pretrained_encoder():
    from taverngym.rl.tokens import TokenActorCritic

    model = TokenActorCritic.for_env(hidden=32, layers=1, heads=2)
    table = CardTable()
    enc = CardEncoder(table, dim=32, hidden=32)
    with torch.no_grad():
        enc.r.weight.normal_()
    model.load_card_encoder(enc)
    idx = torch.as_tensor(np.flatnonzero(table.pool)[:20])
    assert torch.allclose(model._cards(idx), enc(idx), atol=1e-5)
    with pytest.raises(ValueError):
        model.load_card_encoder(CardEncoder(table, dim=16, hidden=16))


def test_masked_pretraining_lowers_the_loss(table):
    from taverngym.pick.masked import pretrain_masked, warbands

    d = synthetic(table)
    boards, lobby = warbands(d, table, opponents=False)
    assert len(boards) > 0 and ((boards > 0).sum(1) >= 3).all()
    enc = CardEncoder(table, 8, 16)
    losses = pretrain_masked(enc, table, boards, lobby, steps=150, batch=64, k=8)
    assert np.isfinite(losses).all() and np.mean(losses[-20:]) < np.mean(losses[:20])
