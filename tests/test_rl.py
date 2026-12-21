"""The reinforcement-learning package (`taverngym.rl`); skipped without PyTorch."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import taverngym
from taverngym import BatchEnv
from taverngym.rl import bc, ppo
from taverngym.rl.evaluate import evaluate
from taverngym.rl.model import ActorCritic, load_checkpoint, save_checkpoint
from taverngym.rl.rollout import RolloutCollector

SMALL = {"hidden": 64, "card_dim": 8, "layers": 1}


def test_policy_only_picks_legal_actions():
    torch.manual_seed(0)
    model = ActorCritic.for_env(**SMALL)
    env = BatchEnv(4, seed=0)
    for _ in range(30):
        obs = env.observe()
        a, logp, v = model.act(torch.as_tensor(obs["features"]),
                               torch.as_tensor(obs["cards"], dtype=torch.long),
                               torch.as_tensor(obs["action_mask"]))
        assert all(obs["action_mask"][s][a[s]] for s in range(env.n_slots))
        assert torch.isfinite(logp).all() and torch.isfinite(v).all()
        env.step(a.numpy())


def test_rollout_closes_transitions_and_carries_the_open_one():
    torch.manual_seed(0)
    model = ActorCritic.for_env(**SMALL)
    env = BatchEnv(3, seed=5, controlled=(0, 3, 6))  # self-play: slots act out of step
    col = RolloutCollector(env, model, gamma=1.0, lam=1.0)
    n = 0
    for _ in range(12):
        batch = col.collect(64)
        if batch is None:
            continue
        n += batch["action"].shape[0]
        assert np.isfinite(batch["advantage"]).all()
        assert np.allclose(batch["ret"], batch["advantage"] + batch["value"])
        assert all(batch["mask"][i][batch["action"][i]] for i in range(len(batch["action"])))
    # At most one open transition per slot is carried over.
    assert all(len(t) <= 1 for t in col.traj)
    assert n > 0


def test_checkpoint_round_trip(tmp_path):
    model = ActorCritic.for_env(**SMALL)
    save_checkpoint(tmp_path / "m.pt", model, iter=3)
    loaded, ckpt = load_checkpoint(tmp_path / "m.pt")
    assert ckpt["iter"] == 3 and ckpt["env"]["n_cards"] == taverngym.N_CARDS
    for p, q in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(p, q)


def test_checkpoint_from_another_layout_is_refused(tmp_path):
    model = ActorCritic.for_env(**SMALL)
    save_checkpoint(tmp_path / "m.pt", model)
    ckpt = torch.load(tmp_path / "m.pt", weights_only=False)
    ckpt["env"]["n_cards"] += 1
    torch.save(ckpt, tmp_path / "m.pt")
    with pytest.raises(ValueError, match="n_cards"):
        load_checkpoint(tmp_path / "m.pt")


def test_bc_then_ppo_then_eval_run(tmp_path):
    bc.train(bc.BCConfig(run=str(tmp_path / "bc"), games=4, iters=2, steps=16, minibatch=32,
                         env_threads=1, torch_threads=1, **SMALL))
    init = tmp_path / "bc" / "final.pt"
    assert init.exists()
    ppo.train(ppo.PPOConfig(run=str(tmp_path / "ppo"), games=4, iters=3, steps=16,
                            minibatch=32, critic_warmup=1, init=str(init), env_threads=1,
                            torch_threads=1))
    assert (tmp_path / "ppo" / "final.pt").exists()
    lines = (tmp_path / "ppo" / "log.jsonl").read_text().splitlines()
    assert len(lines) == 3
    res = evaluate(str(tmp_path / "ppo" / "final.pt"), episodes=2, games=2, env_threads=1,
                   torch_threads=1)
    assert res["episodes"] + res["stopped"] == 2


def test_bc_from_replay_decisions(tmp_path):
    from taverngym import replay
    from taverngym.rl import bc_replay
    from test_replay import tiny_replay

    paths = []
    for i in range(4):
        p = tmp_path / f"g{i}.xml"
        p.write_bytes(tiny_replay())
        paths.append(p)
    d = replay.extract(paths, log=lambda *_: None)
    d.pop("stats")
    np.savez(tmp_path / "d.npz", **d)
    bc_replay.train(bc_replay.ReplayBCConfig(data=str(tmp_path / "d.npz"),
                                             run=str(tmp_path / "bcr"), epochs=2, minibatch=4,
                                             val_frac=0.25, torch_threads=1, **SMALL))
    assert (tmp_path / "bcr" / "final.pt").exists()
    assert (tmp_path / "bcr" / "best.pt").exists()
    model, _ = load_checkpoint(tmp_path / "bcr" / "final.pt")
    assert model.dims["hidden"] == 64


def test_device_auto_and_unavailable_cuda():
    from taverngym.rl.model import resolve_device

    auto = resolve_device("auto")
    assert auto.type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert resolve_device("cpu").type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no CUDA GPU"):
            resolve_device("cuda")


def test_ppo_evaluates_keeps_best_and_resumes(tmp_path):
    run = tmp_path / "ppo"
    common = dict(run=str(run), games=4, steps=16, minibatch=32, env_threads=1,
                  torch_threads=1, eval_every=2, eval_episodes=2, eval_games=2, save_every=2,
                  keep_every=0, anneal_lr=True, device="cpu", **SMALL)
    ppo.train(ppo.PPOConfig(iters=2, **common))
    assert (run / "best.pt").exists() and (run / "latest.pt").exists()
    assert not list(run.glob("iter*.pt"))
    recs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    assert "eval_mean_placement" in recs[1] or "eval_stopped" in recs[1]
    assert recs[1]["lr"] < recs[0]["lr"]
    # Continue the same run to 4 iterations from latest.pt.
    ppo.train(ppo.PPOConfig(iters=4, resume="auto", **common))
    recs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in recs] == [1, 2, 3, 4]
    _, ckpt = load_checkpoint(run / "final.pt")
    assert ckpt["iter"] == 4 and ckpt["optimizer"] is not None


def test_evaluate_keeps_the_training_mode():
    model = ActorCritic.for_env(**SMALL)
    model.train()
    res = evaluate(model, episodes=1, games=1, env_threads=1)
    assert model.training and res["episodes"] + res["stopped"] == 1


def test_bench_reports_throughput():
    from taverngym.rl.bench import bench

    out = bench(games=(2,), env_threads=[1], steps=8, rollouts=1, device="cpu",
                torch_threads=1, log=lambda *_: None)
    assert out[0]["games"] == 2 and out[0]["decisions_per_s"] > 0


def test_trace_replays_to_the_same_game(tmp_path):
    from taverngym.rl.trace import describe, record

    torch.manual_seed(0)
    path = tmp_path / "small.pt"
    save_checkpoint(path, ActorCritic.for_env(**SMALL))
    tr = record(str(path), seed=3)
    assert tr["kind"] == "agent_trace" and tr["finished"]
    ds = tr["decisions"]
    assert ds and all(tr["journal"][d["j"]] == {"op": "step", "p": 0, "action": d["action"]}
                      for d in ds)
    for d in ds:
        assert abs(sum(p for _, p in d["probs"]) - 1) < 1e-3
        assert d["probs"][0][1] >= d["probs"][-1][1]
        assert len(d["probs"]) == d["legal"] and "verb" in d["label"] and "bot" in d
    # The journal alone rebuilds the game.
    import json

    g = taverngym.Game(tr["seed"])
    for op in tr["journal"]:
        g.step(op["p"], op["action"])
    assert list(g.placements()) == tr["placements"]
    view = json.loads(g.view(0))
    assert describe(view, view["actions"]["END"]) == {"verb": "end"}


def test_trace_of_the_bot_has_no_probabilities():
    from taverngym.rl.trace import record

    tr = record("bot", seed=4)
    assert tr["decisions"] and all("probs" not in d and "bot" not in d for d in tr["decisions"])


def test_bc_and_ppo_checkpoints_keep_their_rules(tmp_path):
    from taverngym.rl.model import checkpoint_rules

    rules = {"start_gold": 5}
    bc.train(bc.BCConfig(run=str(tmp_path / "bc"), games=2, iters=1, steps=8, minibatch=16,
                         env_threads=1, torch_threads=1, rules=rules, **SMALL))
    ppo.train(ppo.PPOConfig(run=str(tmp_path / "ppo"), games=2, iters=1, steps=8, minibatch=16,
                            init=str(tmp_path / "bc" / "final.pt"), env_threads=1,
                            torch_threads=1, rules=rules))
    for path in (tmp_path / "bc" / "final.pt", tmp_path / "ppo" / "final.pt"):
        assert checkpoint_rules(load_checkpoint(path)[1]) == (True, rules)


def _rules_checkpoint(path, rules):
    torch.manual_seed(0)
    save_checkpoint(path, ActorCritic.for_env(**SMALL), config={"rules": rules})
    return str(path)


def test_trace_plays_under_the_training_rules(tmp_path):
    import warnings

    from taverngym.rl.model import RulesMismatchWarning
    from taverngym.rl.trace import record

    rules = {"start_gold": 7}
    path = _rules_checkpoint(tmp_path / "m.pt", rules)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RulesMismatchWarning)
        tr = record(path, seed=3)
        same = record(path, seed=3, rules={"start_gold": 7, "buy_cost": 3})
    assert tr["config"] == rules and tr["policy"]["trained_rules"] == rules
    turn1 = [d["gold"] for d in tr["decisions"] if d["turn"] == 1 and d["gold"] is not None]
    assert turn1 and max(turn1) == 7
    assert same["journal"] == tr["journal"]
    # Rules given explicitly win, with a warning; '{}' is the default rules.
    with pytest.warns(RulesMismatchWarning, match="start_gold"):
        other = record(path, seed=3, rules={})
    assert other["config"] == {}
    assert max(d["gold"] for d in other["decisions"] if d["turn"] == 1 and d["gold"]) == 3


def test_trace_of_a_checkpoint_without_rules_uses_the_defaults(tmp_path):
    import warnings

    from taverngym.rl.trace import record

    path = tmp_path / "m.pt"
    save_checkpoint(path, ActorCritic.for_env(**SMALL))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tr = record(str(path), seed=3, rules={"start_gold": 4})
    assert tr["config"] == {"start_gold": 4} and "trained_rules" not in tr["policy"]
    assert record(str(path), seed=3)["config"] is None


def test_eval_plays_under_the_training_rules(tmp_path, monkeypatch):
    from taverngym.rl.model import RulesMismatchWarning

    seen = []

    class Spy(BatchEnv):
        def __init__(self, *a, config=None, **kw):
            seen.append(config)
            super().__init__(*a, config=config, **kw)

    monkeypatch.setattr(taverngym, "BatchEnv", Spy)
    rules = {"start_gold": 6}
    path = _rules_checkpoint(tmp_path / "m.pt", rules)
    kw = {"episodes": 1, "games": 1, "env_threads": 1, "torch_threads": 1, "device": "cpu"}
    evaluate(path, **kw)
    with pytest.warns(RulesMismatchWarning):
        evaluate(path, rules={"start_gold": 4}, **kw)
    assert seen == [rules, {"start_gold": 4}]


def test_plot_reads_a_resumed_log_and_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    from taverngym.rl.plot import plot, read_log, series

    run = tmp_path / "ppo"
    run.mkdir()
    lines = [{"iter": i, "mean_placement": 5.0, "pi_loss": 0.0, "rollout_s": 1.0,
              "update_s": 0.5} for i in (1, 2, 3)]
    lines += [{"iter": 3, "mean_placement": 4.0, "eval_mean_placement": 4.4, "pi_loss": 0.0}]
    (run / "log.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n{\"iter\": 4,")
    recs = read_log(run)
    assert [r["iter"] for r in recs] == [1, 2, 3] and recs[-1]["mean_placement"] == 4.0
    assert recs[0]["iter_s"] == 1.5
    _, y = series(recs, "mean_placement", smooth=2)
    assert list(y) == [5.0, 5.0, 4.5]
    out = plot([str(run)])
    assert out == run / "plot.png" and out.stat().st_size > 0
