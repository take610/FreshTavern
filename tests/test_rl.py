"""The reinforcement-learning package (`taverngym.rl`); skipped without PyTorch."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import taverngym
from taverngym import BatchEnv, Game
from taverngym.rl import bc, ppo
from taverngym.rl.evaluate import evaluate
from taverngym.rl.growth import BOARD_AT, growth, snapshot_stats, table, warband_stats
from taverngym.rl.model import ActorCritic, load_checkpoint, save_checkpoint
from taverngym.rl.opponents import BoardSchedule, PastPolicies, load_boards
from taverngym.rl.rollout import EpisodeStats, RolloutCollector, _Step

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


def test_a_stalled_run_ends_with_its_stacks_on_file(tmp_path):
    import subprocess
    import sys

    code = """
import sys, time
from taverngym.rl.ppo import stall_exit
with stall_exit(sys.argv[1], 1.0) as alive:
    for _ in range(4):
        time.sleep(0.5)
        alive()
    print("alive", flush=True)
    if sys.argv[2] == "hang":
        time.sleep(60)
time.sleep(1.5)  # no timer is left after the block
"""
    def run(what):
        return subprocess.run([sys.executable, "-c", code, str(tmp_path), what],
                              capture_output=True, text=True, timeout=50)

    out = run("end")
    assert (out.returncode, out.stdout) == (0, "alive\n"), out.stderr
    assert (tmp_path / "stall.txt").read_text() == ""
    out = run("hang")
    assert (out.returncode, out.stdout) == (1, "alive\n"), out.stderr
    assert "Timeout" in (tmp_path / "stall.txt").read_text()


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
    # The training limits on wasted actions are part of the rules they trained under.
    trained = {**rules, "turn_action_caps": bc.BCConfig().turn_action_caps,
               "freeze_presses_per_turn": 1}
    for path in (tmp_path / "bc" / "final.pt", tmp_path / "ppo" / "final.pt"):
        assert checkpoint_rules(load_checkpoint(path)[1]) == (True, trained)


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


def test_action_kinds_and_stats():
    from taverngym.rl.actions import KIND_NAMES, ActionStats, action_kinds, penalized

    L = dict(taverngym.layout())
    acts = [L["A_END"], L["A_FREEZE"], L["A_MOVE"], L["A_MOVE"] + 3, L["A_BUY"], L["A_CHOOSE"],
            L["A_END"]]
    kinds = [KIND_NAMES[k] for k in action_kinds(acts)]
    assert kinds == ["end", "freeze", "move", "move", "buy", "choose", "end"]
    assert penalized(acts).tolist() == [False, True, True, True, True, False, False]
    st = ActionStats()
    st.add(acts)
    s = st.summary()
    assert s["moves_per_turn"] == 1.0 and s["freezes_per_turn"] == 0.5
    assert s["actions_per_turn"] == 3.0  # the choice is left out
    assert abs(sum(v for k, v in s.items() if k.startswith("act_")) - 1) < 1e-9
    assert ActionStats().summary() == {}


def test_opening_stats_count_games_per_turn():
    from taverngym.rl.opening import OpeningStats, table

    L = dict(taverngym.layout())
    st = OpeningStats(turns=2)
    st.add(0, 1, 1, L["A_BUY"])
    st.add(0, 1, 1, None)
    st.add(0, 2, 1, L["A_UPGRADE"])
    st.add(1, 2, 1, L["A_BUY"], minion=False)
    st.add(1, 2, 1, L["A_BUY"] + 1)
    st.add(1, 3, 1, L["A_BUY"])  # past the last turn
    s = st.summary()
    assert s[1]["games"] == 1 and s[1]["minions_bought"] == 1 and s[1]["tier"] == 1
    assert s[2]["upgrade_rate"] == 0.5 and s[2]["tier"] == 1.5
    assert s[2]["two_buys_rate"] == 0.5 and s[2]["two_minions_rate"] == 0
    assert len(table(s).splitlines()) == 3


def test_opening_of_the_scripted_bot():
    from taverngym.rl.opening import policy_opening

    s = policy_opening("bot", episodes=8, turns=3)
    assert set(s) == {1, 2, 3} and all(r["games"] == 8 for r in s.values())
    assert s[1]["upgrade_rate"] == 0 and s[3]["upgrade_rate"] == 1


def test_training_rules_fill_in_what_rules_do_not_set():
    from taverngym.rl.actions import training_rules

    assert training_rules(None, [], 0) is None
    r = training_rules({"turn_action_caps": [5], "hand_size": 9}, [10, 20], 1)
    assert r == {"turn_action_caps": [5], "hand_size": 9, "freeze_presses_per_turn": 1}
    assert training_rules(None, [10, 20], 1) == {"turn_action_caps": [10, 20],
                                                 "freeze_presses_per_turn": 1}


def test_training_limits_bound_moves_and_freezes():
    """A uniform policy under the limits: one Freeze press and at most the cap per turn."""
    from taverngym.rl.actions import KIND_NAMES, action_kinds, training_rules

    caps = [6, 8]
    env = BatchEnv(4, seed=2, config=training_rules(None, caps, 1))
    rng = np.random.default_rng(0)
    per_turn = [[0, 0] for _ in range(env.n_slots)]  # actions, freezes in the current turn
    freeze, end, choose = (KIND_NAMES.index(k) for k in ("freeze", "end", "choose"))
    for _ in range(600):
        obs = env.observe()
        acts = np.zeros(env.n_slots, dtype=np.int64)
        for s in np.flatnonzero(obs["ready"]):
            acts[s] = rng.choice(np.flatnonzero(obs["action_mask"][s]))
            k = action_kinds([acts[s]])[0]
            if k == end:
                per_turn[s] = [0, 0]
                continue
            if k != choose:
                per_turn[s][0] += 1
            per_turn[s][1] += k == freeze
            assert per_turn[s][1] <= 1
            assert per_turn[s][0] <= caps[-1]
        _, _, info = env.step(acts)
        assert not info["rejected"].any()


def test_step_penalty_goes_to_padding_actions_only():
    from taverngym.rl.actions import penalized

    torch.manual_seed(0)
    model = ActorCritic.for_env(**SMALL)
    env = BatchEnv(4, seed=1)
    col = RolloutCollector(env, model, step_penalty=0.01)
    seen = set()
    for _ in range(40):
        col._act_ready()
        for t in col.traj:
            if t:
                assert t[-1].reward == pytest.approx(-0.01 if penalized([t[-1].action])[0]
                                                     else 0.0)
                seen.add(t[-1].reward != 0)
        actions = np.array([t[-1].action if t else 0 for t in col.traj])
        env.step(actions)
        col.obs = env.observe()
    assert seen == {True, False}


def test_move_penalty_is_charged_on_top_for_moves():
    from taverngym.rl.actions import action_costs

    L = dict(taverngym.layout())
    acts = [L["A_END"], L["A_CHOOSE"], L["A_BUY"], L["A_MOVE"], L["N_ACTIONS"] - 1]
    assert action_costs(acts, 0.001, 0.005) == pytest.approx([0, 0, 0.001, 0.006, 0.006])
    assert not action_costs(acts).any()

    torch.manual_seed(0)
    env = BatchEnv(4, seed=1)
    col = RolloutCollector(env, ActorCritic.for_env(**SMALL), move_penalty=0.01)
    moved = 0
    for _ in range(80):
        actions, _, a, _ = col._act_ready()
        for t in col.traj:
            if t:
                move = t[-1].action >= L["A_MOVE"]
                moved += move
                assert t[-1].reward == pytest.approx(-0.01 if move else 0.0)
        env.step(actions)
        col.obs = env.observe()
    assert moved


def test_ppo_logs_action_kinds_and_saves_the_rules(tmp_path):
    run = tmp_path / "ppo"
    ppo.train(ppo.PPOConfig(run=str(run), games=4, iters=1, steps=32, minibatch=32,
                            env_threads=1, torch_threads=1, eval_every=1, eval_episodes=1,
                            eval_games=1, device="cpu", turn_action_caps=[7], **SMALL))
    rec = json.loads((run / "log.jsonl").read_text().splitlines()[0])
    assert {"moves_per_turn", "freezes_per_turn", "act_move", "eval_act_move"} <= rec.keys()
    _, ckpt = load_checkpoint(run / "final.pt")
    assert ckpt["rules"] == {"turn_action_caps": [7], "freeze_presses_per_turn": 1}
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["effective_rules"] == ckpt["rules"] and cfg["step_penalty"] == 0.001


def test_cli_turn_action_caps_without_a_value_removes_the_cap():
    import argparse

    from taverngym.rl.__main__ import _add_config_args

    p = argparse.ArgumentParser()
    _add_config_args(p, ppo.PPOConfig)
    assert p.parse_args(["--turn-action-caps"]).turn_action_caps == []
    assert p.parse_args(["--turn-action-caps", "10", "20"]).turn_action_caps == [10, 20]
    assert p.parse_args([]).turn_action_caps == ppo.PPOConfig().turn_action_caps


def test_actions_report_of_a_replay_extraction(tmp_path):
    from taverngym.rl.actions import report

    L = dict(taverngym.layout())
    np.savez(tmp_path / "d.npz", action=np.array([L["A_MOVE"], L["A_END"], L["A_BUY"],
                                                   L["A_END"]]))
    r = report(tmp_path / "d.npz")
    assert r["decisions"] == 4 and r["moves_per_turn"] == 0.5


def _collected(model, games=4, steps=48):
    return RolloutCollector(BatchEnv(games, seed=3), model, gamma=1.0, lam=1.0).collect(steps)


def test_ppo_kl_term_holds_the_policy_near_the_reference():
    torch.manual_seed(0)
    ref = ActorCritic.for_env(**SMALL)
    batch = _collected(ref)
    n = len(batch["action"])
    batch["advantage"] = np.random.default_rng(0).normal(size=n).astype(np.float32)

    def drift(coef):
        torch.manual_seed(1)
        model = ActorCritic.for_env(**SMALL)
        model.load_state_dict(ref.state_dict())
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        cfg = ppo.PPOConfig(epochs=4, minibatch=64, target_kl=None, bc_kl=coef)
        first = ppo.ppo_update(model, opt, batch, cfg, ref=ref, bc_coef=coef)
        again = ppo.ppo_update(model, opt, batch, cfg, ref=ref, bc_coef=coef)
        assert first["bc_kl"] == pytest.approx(0, abs=1e-6)  # measured before the update
        assert first["bc_kl_coef"] == coef
        return again["bc_kl"]

    free, held = drift(0.0), drift(5.0)
    assert 0 < held < free / 2


def test_kl_from_reference_ignores_illegal_actions():
    mask = torch.tensor([[True, True, False]])
    low = torch.finfo(torch.float32).min
    p = torch.log_softmax(torch.tensor([[0.0, 0.0, low]]), -1)
    q = torch.log_softmax(torch.tensor([[np.log(3.0), 0.0, low]], dtype=torch.float32), -1)
    want = 0.5 * np.log(0.5 / 0.75) + 0.5 * np.log(0.5 / 0.25)
    assert ppo.kl_from_reference(p, q, mask).item() == pytest.approx(want, abs=1e-6)
    assert ppo.kl_from_reference(p, p, mask).item() == 0


def test_ppo_kl_term_can_be_kept_to_the_first_turns():
    torch.manual_seed(0)
    ref, model = ActorCritic.for_env(**SMALL), ActorCritic.for_env(**SMALL)
    with torch.no_grad():
        model.pi.bias[0] += 3.0  # another policy than the reference
    batch = _collected(ref, steps=128)
    turn = np.rint(batch["features"][:, 0] * 20)
    assert turn.min() <= 1 < turn.max()
    t = {k: torch.as_tensor(v) for k, v in batch.items()}
    t["cards"] = t["cards"].long()
    div = ppo.kl_from_reference(ppo.policy_logp(ref, t), ppo.policy_logp(model, t), t["mask"])
    opt = torch.optim.Adam(model.parameters(), lr=0.0)
    for turns, keep in ((1, turn <= 1), (0, turn >= 0)):
        cfg = ppo.PPOConfig(epochs=1, bc_kl=1.0, bc_kl_turns=turns)
        out = ppo.ppo_update(model, opt, batch, cfg, ref=ref, bc_coef=1.0)
        assert out["bc_kl"] == pytest.approx(div[torch.as_tensor(keep)].mean().item(), rel=1e-4)


def test_ppo_run_with_the_kl_term_decays_and_resumes(tmp_path):
    save_checkpoint(tmp_path / "ref.pt", ActorCritic.for_env(**SMALL))
    common = dict(run=str(tmp_path / "ppo"), games=4, steps=16, minibatch=32, env_threads=1,
                  torch_threads=1, critic_warmup=1, bc_kl=0.5, bc_kl_decay=4, device="cpu")
    with pytest.raises(ValueError, match="--bc-ref or --init"):
        ppo.train(ppo.PPOConfig(iters=1, **common))
    ppo.train(ppo.PPOConfig(iters=2, init=str(tmp_path / "ref.pt"), **common))
    ppo.train(ppo.PPOConfig(iters=5, resume="auto", bc_ref=str(tmp_path / "ref.pt"), **common))
    recs = [json.loads(x) for x in (tmp_path / "ppo" / "log.jsonl").read_text().splitlines()]
    assert [r["bc_kl_coef"] for r in recs] == [0.0, 0.375, 0.25, 0.125, 0.0]
    assert all(np.isfinite(r["bc_kl"]) for r in recs)
    assert recs[0]["bc_kl"] == pytest.approx(0, abs=1e-6) and recs[-1]["bc_kl"] > 0


def boards_file(tmp_path):
    big = [{"id": "BG25_001", "atk": 500, "hp": 500}] * 7
    rec = {"placement": 1, "turns": [{"turn": 1, "tier": 3, "health": 30, "gold": 0, "board": big}]}
    path = tmp_path / "boards.json"
    path.write_text(json.dumps({"train": [rec], "eval": [rec, rec]}))
    return path


def practice_file(tmp_path):
    """One human game with a start on turn 8, two opponents left."""
    def card(n):
        return {"id": "BG25_001", "atk": n, "hp": n}

    opponents = [{"health": 10, "alive": True}] * 2 + [
        {"health": 0, "alive": False, "placement": p} for p in range(4, 9)]
    start = {"turn": 8, "tier": 4, "health": 30, "gold": 9, "board": [card(20)],
             "hand": [card(3)], "shop": [card(2)], "opponents": opponents}
    turn = {"turn": 8, "tier": 4, "health": 30, "gold": 0, "board": [card(30)]}
    rec = {"placement": 1, "turns": [turn], "starts": [start], "lobby_types": []}
    path = tmp_path / "practice.json"
    path.write_text(json.dumps({"train": [rec], "eval": [rec]}))
    return path


def test_evaluate_against_human_boards(tmp_path):
    path = boards_file(tmp_path)
    assert len(load_boards(path, "eval")) == 2
    kw = dict(episodes=8, games=8, env_threads=1)
    hard = evaluate("bot", recordings=load_boards(path, "eval"), **kw)
    assert hard["mean_placement"] >= 6 and hard["mean_placement"] > evaluate(
        "bot", **kw)["mean_placement"]
    path.write_text(json.dumps({"train": [], "eval": []}))
    with pytest.raises(ValueError, match="train"):
        load_boards(path, "train")


def test_board_schedule_follows_the_mean_placement():
    s = BoardSchedule(level=0.1, target=4.5, window=4, step=0.05)
    assert not s.update([1, 1, 1])  # too few games to judge
    assert s.update([1]) and s.level == pytest.approx(0.15)
    assert not s.update([4, 5, 4, 5])
    for _ in range(5):
        s.update([8, 8, 8, 8])
    assert s.level == 0.0
    fixed = BoardSchedule(level=0.4, target=0, window=1)
    assert not fixed.update([1, 1]) and fixed.level == 0.4
    with pytest.raises(ValueError):
        BoardSchedule(level=2)


def test_past_policies_play_their_seats_only(tmp_path):
    torch.manual_seed(0)
    model = ActorCritic.for_env(**SMALL)
    for name in ("a", "b"):
        save_checkpoint(tmp_path / f"{name}.pt", ActorCritic.for_env(**SMALL))
    env = BatchEnv(4, seed=1, controlled=(0, 6, 7))
    env.set_learners([0])
    slots = [i for i in range(env.n_slots) if i % 3]
    past = PastPolicies([tmp_path / "a.pt", tmp_path / "b.pt"], env, slots)
    obs = env.observe()
    actions = np.full(env.n_slots, -1)
    past.act(obs, actions)
    ready = np.flatnonzero(obs["ready"])
    assert all(actions[s] == -1 for s in ready if s % 3 == 0)
    assert all(obs["action_mask"][s][actions[s]] for s in ready if s % 3)
    stats = EpisodeStats()
    col = RolloutCollector(env, model, past=past)
    for _ in range(12):
        col.collect(100, stats)
        assert all(not t for s, t in enumerate(col.traj) if s % 3)
    # Only the learner's episodes are counted: one per game that started again.
    assert sum(env.episode_index(i) for i in range(4)) == len(stats.placements) > 0
    assert past.episode == [env.episode_index(i) for i in range(4)]


def test_ppo_with_human_boards_and_past_policies(tmp_path):
    save_checkpoint(tmp_path / "old.pt", ActorCritic.for_env(**SMALL))
    run = tmp_path / "ppo"
    common = dict(run=str(run), games=4, steps=16, minibatch=32, env_threads=1,
                  torch_threads=1, eval_every=2, eval_episodes=2, eval_games=2, save_every=2,
                  keep_every=0, device="cpu", boards=str(boards_file(tmp_path)),
                  past_policies=[str(tmp_path / "old.pt")], **SMALL)
    ppo.train(ppo.PPOConfig(iters=2, boards_share=0.3, **common))
    recs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    assert recs[0]["boards_level"] == 0.3 and "eval_boards_episodes" in recs[1]
    assert load_checkpoint(run / "final.pt")[1]["boards_level"] == 0.3
    # A resumed run goes on from the level it had reached, not from --boards-share.
    ppo.train(ppo.PPOConfig(iters=3, resume="auto", **common))
    recs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    assert recs[2]["boards_level"] == 0.3
    with pytest.raises(ValueError, match="past-seats"):
        ppo.train(ppo.PPOConfig(iters=3, **{**common, "past_seats": 8}))


def test_practice_games_are_counted_apart(tmp_path):
    path = practice_file(tmp_path)
    run = tmp_path / "ppo"
    common = dict(run=str(run), games=4, steps=64, minibatch=32, env_threads=1,
                  torch_threads=1, eval_every=2, eval_episodes=2, eval_games=2, iters=2,
                  device="cpu", practice_share=1.0, **SMALL)
    with pytest.raises(ValueError, match="boards"):
        ppo.train(ppo.PPOConfig(**common))
    ppo.train(ppo.PPOConfig(boards=str(path), practice_turns=[7, 8], **common))
    recs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    assert recs[1]["episodes"] == 0 and recs[1]["practice_episodes"] > 0
    assert recs[1]["eval_practice_episodes"] == 2
    # From turn 8 with two opponents left, no place below the third is possible.
    res = evaluate("bot", episodes=8, games=8, env_threads=1, practice=(8, 8),
                   recordings=load_boards(path, "eval"))
    assert 1 <= res["mean_placement"] <= 3


def test_growth_compares_with_the_human(tmp_path):
    recs = load_boards(practice_file(tmp_path), "eval")
    rows = growth("bot", recs, turns=[8], samples=2)
    assert [(r["turn"], r["positions"], r["start"], r["human"]) for r in rows] == [(8, 1, 40, 20)]
    # The bot plays the minion in its hand.
    assert rows[0]["policy"] > 0 and "gold_left" in table(rows)
    model = ActorCritic.for_env(**SMALL)
    assert growth(model, recs, turns=[8], samples=2)[0]["positions"] == 1
    with pytest.raises(ValueError, match="starts"):
        growth("bot", recs, turns=[5])


def test_growth_reward_pays_the_change_of_the_warband():
    torch.manual_seed(0)
    model = ActorCritic.for_env(**SMALL)
    col = RolloutCollector(BatchEnv(1, seed=3), model, growth_reward=0.5)
    before, cards = np.zeros_like(col.obs["features"][0]), col.obs["cards"][0]
    before[0] = 5 / 20  # turn 5
    after = before.copy()
    before[BOARD_AT + 1:BOARD_AT + 3] = 0.1, 0.2  # 1/2
    after[BOARD_AT + 1:BOARD_AT + 3] = 0.3, 0.4  # 3/4
    step = _Step(before, cards, None, 0, 0.0, 0.0, reward=-0.001)
    col.traj[0] = [step]
    col._close(0, after, cards, 0.25)
    assert step.next_value == 0.25
    assert step.reward == pytest.approx(-0.001 + 0.5 * np.log(8 / 4), abs=1e-5)
    col._close(0, before, cards, 1.0)  # already closed: counted once
    assert step.next_value == 0.25
    # Nothing before the turn it counts from, nor without the option.
    col.growth_from = 7
    for turn, paid in ((6, False), (7, True)):
        before[0] = turn / 20
        step = _Step(before, cards, None, 0, 0.0, 0.0)
        col.traj[0] = [step]
        col._close(0, after, cards, 0.25)
        assert (step.reward > 0) == paid
    col.growth_reward = 0.0
    step = _Step(before, cards, None, 0, 0.0, 0.0)
    col.traj[0] = [step]
    col._close(0, after, cards, 0.25)
    assert step.reward == 0.0


def test_the_hand_counts_when_the_warband_fights_with_it():
    def stats(board, golden=False):
        card = {"atk": 6, "hp": 6, "golden": golden}
        snap = {"turn": 9, "health": 30, "tier": 6, "gold": 0,
                "board": [{"id": board, **card}],
                "hand": [{"id": "BG26_137", "atk": 100, "hp": 200},  # a Murloc
                         {"id": "BG25_001", "atk": 300, "hp": 300}, {"id": "BG28_810"}]}
        f, c = Game.from_snapshot(json.dumps(snap), 1, None).observe(0)
        seen = warband_stats(np.frombuffer(f, "<f4"), np.frombuffer(c, "<i4"))
        assert seen == pytest.approx(snapshot_stats(snap), rel=1e-5)
        return round(seen)

    assert stats("BG25_001") == 12  # nothing takes from the hand
    assert stats("BG26_354") == 12 + 900  # Choral Mrrrglr
    assert stats("BG26_354_G", True) == 12 + 1800
    assert stats("BG27_556") == 12 + 300  # Diremuck Forager: the Murloc only


TOKENS = {"arch": "tokens", "hidden": 32, "layers": 1}


def _observations(steps=60):
    env = BatchEnv(4, seed=5)
    obs = env.observe()
    for _ in range(steps):
        env.step(np.maximum(env.bot_actions(), 0))
        obs = env.observe()
    return (torch.as_tensor(obs["features"]), torch.as_tensor(obs["cards"], dtype=torch.long),
            torch.as_tensor(obs["action_mask"]))


def test_token_policy_reads_the_layout(tmp_path):
    from taverngym import layout
    from taverngym.rl.model import new_model

    torch.manual_seed(0)
    lay = dict(layout())
    model = new_model(ppo.PPOConfig(**TOKENS)).eval()
    f, c, m = _observations()
    everything = torch.ones_like(m)
    logits, value = model(f, c, everything)
    assert logits.shape == m.shape and value.shape == (len(f),)
    assert (model(f, c, m)[0][~m] < -1e30).all()
    # Each action is scored from its own card: swapping two Tavern cards (without the slots'
    # own vectors) swaps their scores and leaves the others alone.
    with torch.no_grad():
        model.slot.weight.zero_()
        logits = model(f, c, everything)[0]
        at = model.n_glob + lay["N_BOARD"] * lay["MINION_F"] + lay["N_HAND"] * lay["ITEM_F"]
        w, card = lay["ITEM_F"], 19 + lay["N_BOARD"] + lay["N_HAND"]
        f2, c2 = f.clone(), c.clone()
        f2[:, at:at + w], f2[:, at + w:at + 2 * w] = f[:, at + w:at + 2 * w], f[:, at:at + w]
        c2[:, card], c2[:, card + 1] = c[:, card + 1], c[:, card]
        assert (c[:, card] > 0).any() and (c2 != c).any()
        swapped = model(f2, c2, everything)[0]
    order = torch.arange(m.shape[1])
    buy = lay["A_BUY"]
    order[buy], order[buy + 1] = buy + 1, buy
    assert torch.allclose(swapped, logits[:, order], atol=1e-5)
    # Empty slots are left out as the batch allows: alone, an observation scores the same.
    with torch.no_grad():
        alone = torch.cat([model(f[i:i + 1], c[i:i + 1], m[i:i + 1])[0] for i in range(len(f))])
        assert torch.allclose(alone, model(f, c, m)[0], atol=1e-5)
    # A checkpoint brings its architecture and the attributes of the cards.
    save_checkpoint(tmp_path / "t.pt", model)
    again = load_checkpoint(tmp_path / "t.pt")[0].eval()
    assert torch.equal(again(f, c, m)[0], model(f, c, m)[0])
    with pytest.raises(ValueError, match="arch"):
        new_model(ppo.PPOConfig(arch="nope"))


def test_token_policy_trains_with_ppo(tmp_path):
    common = dict(run=str(tmp_path / "p"), games=2, steps=16, minibatch=16, env_threads=1,
                  torch_threads=1, device="cpu")
    ppo.train(ppo.PPOConfig(iters=1, critic_warmup=1, **common, **TOKENS))
    ppo.train(ppo.PPOConfig(iters=2, resume="auto", bc_kl=0.1, amp=True,
                            bc_ref=str(tmp_path / "p" / "final.pt"), **common))
    assert load_checkpoint(tmp_path / "p" / "final.pt")[0].dims["arch"] == "tokens"


def test_imitation_learns_which_card_fits_the_warband(tmp_path):
    from taverngym import layout
    from taverngym.rl import bc_replay
    from taverngym.rl.fit import OFFERS, FitTask, buy_logits, fit_accuracy, fit_loss

    # Late positions of bot games stand in for the replays.
    env, rows = BatchEnv(8, seed=2), []
    for _ in range(260):
        obs, a = env.observe(), np.maximum(env.bot_actions(), 0)
        for s in np.flatnonzero(obs["ready"]):
            rows.append((obs["features"][s], obs["cards"][s], obs["action_mask"][s], a[s], s))
        env.step(a)
    f, c, m, a, g = (np.stack(x) for x in zip(*rows))
    d = {"features": f, "cards": c, "mask": m, "action": a.astype(np.int64), "game": g,
         "placement": np.ones(len(a), np.uint8)}
    task = FitTask(d, np.arange(len(a)))
    qf, qc, y = task.batch(64)
    lay, shop = dict(layout()), slice(task.shop_c, task.shop_c + OFFERS)
    assert (qc[:, shop] > 0).all() and ((0 <= y) & (y < OFFERS)).all()
    assert all(len(set(r.tolist())) == OFFERS for r in qc[:, shop])
    # The slots of the features and of the card list agree, and the minion left the warband.
    board = qf[:, task.board_f:task.board_f + 7 * lay["MINION_F"]].reshape(len(y), 7, -1)
    assert ((board[..., 0] > 0) == (qc[:, task.board_c:task.board_c + 7] > 0)).all()
    assert (qc[:, task.board_c + 6] == 0).all()
    assert np.array_equal(d["features"], f) and np.array_equal(d["cards"], c)
    _, qc, y = task.batch(64, same_tribe=1.0)
    for offers, k in zip(qc[:, shop].numpy(), y):
        tribe = task.races[offers[k]]
        assert all(task.races[o] & tribe if tribe else task.races[o] == 0 for o in offers)

    np.savez(tmp_path / "d.npz", **d)
    model = bc_replay.train(bc_replay.ReplayBCConfig(
        data=str(tmp_path / "d.npz"), run=str(tmp_path / "r"), epochs=1, val_frac=0.25, fit=0.5,
        torch_threads=1, device="cpu", **TOKENS))
    rec = json.loads((tmp_path / "r" / "log.jsonl").read_text())
    assert 0 <= rec["fit_acc"] <= 1 and 0 <= rec["fit_same_tribe_acc"] <= 1
    assert 0 <= fit_accuracy(model, task, n=32) <= 1
    model.zero_grad()
    fit_loss(model, task.batch(16)).backward()
    assert model.pair and model.pair_board.weight.grad.abs().sum() > 0
    # The score of a purchase follows the warband.
    qf, qc, _ = task.batch(8)
    other = qc.clone()
    other[:, task.board_c:task.board_c + 7] = 0
    assert not torch.allclose(model._pairs(qc), model._pairs(other))
    assert buy_logits(model, qf, qc).shape == (len(qf), OFFERS)


def test_shaping_adds_up_to_the_first_potential():
    from taverngym.rl.shaping import potential

    torch.manual_seed(0)
    model = ActorCritic.for_env(**SMALL)

    def play(**kw):
        torch.manual_seed(1)
        col = RolloutCollector(BatchEnv(2, seed=3), model, gamma=1.0, lam=1.0, **kw)
        first = [potential(col.obs["features"][s], col.obs["cards"][s]) for s in range(2)]
        # One batch holds whole games only when nothing is drained before their end.
        rewards, done, drain = {}, set(), col._drain
        col._drain = lambda: {}
        while len(done) < 2:
            col.collect(1)
            for s in set(range(2)) - done:
                k = next((i for i, t in enumerate(col.traj[s]) if t.done), None)
                if k is not None:
                    rewards[s] = [t.reward for t in col.traj[s][:k + 1]]
                    done.add(s)
        assert drain()["action"].size
        return first, rewards

    first, plain = play()
    _, shaped = play(shaping=0.5)
    for s in range(2):
        assert len(plain[s]) == len(shaped[s])
        assert sum(shaped[s]) - sum(plain[s]) == pytest.approx(-0.5 * first[s], abs=1e-4)
        assert np.count_nonzero(shaped[s]) > np.count_nonzero(plain[s])


def test_potential_and_gold_left_over():
    from taverngym.rl.shaping import TARGET_STATS, potential

    def phi(**kw):
        snap = {"turn": 9, "health": 20, "tier": 4, "gold": 0, "hand": [],
                "board": [{"id": "BG25_001", "atk": 300, "hp": 306}], **kw}
        f, c = Game.from_snapshot(json.dumps(snap), 1, None).observe(0)
        return potential(np.frombuffer(f, "<f4"), np.frombuffer(c, "<i4"))

    here = phi()
    assert here == pytest.approx(0.6 * 20 / 40 + 0.15 * 4 / 6, abs=1e-3)  # at the turn's target
    assert phi(health=30) > here and phi(tier=5) > here and phi(turn=10) < here
    assert phi(gold=9) == pytest.approx(here) and TARGET_STATS == sorted(TARGET_STATS)
    assert phi(hand=[{"id": "BG25_001", "atk": 1, "hp": 1}]) == pytest.approx(here + 0.01)

    class EndTurn(ActorCritic):
        def act(self, f, c, m, greedy=False):
            a = torch.where(m[:, 0], 0, m.int().argmax(1))
            return a, torch.zeros(len(f)), torch.zeros(len(f))

    col = RolloutCollector(BatchEnv(1, seed=3), EndTurn.for_env(**SMALL), gold_penalty=0.01)
    b = col.collect(20)
    end = b["action"] == 0
    gold = b["features"][:, 7] * 10
    assert end.any() and (gold[end] > 0).any()
    col = RolloutCollector(BatchEnv(1, seed=3), EndTurn.for_env(**SMALL), gold_penalty=0.01,
                           gamma=0.0, lam=0.0)  # each return is its own reward
    b = col.collect(20)
    end = b["action"] == 0
    end &= b["ret"] > -0.5  # not the last of a game, which brings the placement
    assert end.sum() > 5 and np.allclose(b["ret"][end], -0.1 * b["features"][end, 7], atol=1e-6)
    assert np.allclose(b["ret"][b["action"] != 0], 0)


def human_turn_file(tmp_path, n=60):
    """`n` turns of each of three turn numbers, all with a Tier of 6 and nothing else."""
    from taverngym.rl.gail import TURN_FEATURES

    x = np.zeros((3 * n, len(TURN_FEATURES)), dtype=np.float32)
    x[:, 0] = 1
    path = tmp_path / "turns.npz"
    np.savez(path, x=x, turn=np.repeat([1, 2, 3], n), names=np.array(TURN_FEATURES))
    return str(path)


def test_turn_tracker_counts_the_turn():
    from taverngym.rl.gail import TURN_FEATURES, TurnTracker

    at = {k: i for i, k in enumerate(TURN_FEATURES)}
    lay = dict(taverngym.layout())
    tracker, slot = TurnTracker(2), np.array([1])

    def see(turn, gold, action):
        f = np.zeros((1, lay["OBS_FLOATS"]), dtype=np.float32)
        f[0, 0], f[0, 7] = turn / 20, gold / 10
        x, t, new = tracker.see(slot, f)
        tracker.act(slot, np.array([action]))
        assert t[0] == turn
        return x[0], new[0]

    assert see(4, 6, lay["A_REFRESH"])[1]
    assert not see(4, 5, lay["A_BUY"] + 2)[1]
    see(4, 2, lay["A_SELL"] + 6)
    x, _ = see(4, 3, lay["A_END"])
    assert x[at["gold_spent"]] == pytest.approx(0.4) and x[at["gold_earned"]] == pytest.approx(0.1)
    assert x[at["gold_left"]] == pytest.approx(0.3)
    assert [round(float(x[at[k]]), 3) for k in ("refreshes", "buys", "sells", "upgrades", "plays")
            ] == [0.1, 0.1, 0.1, 0, 0]
    x, new = see(5, 7, lay["A_END"])
    assert new and x[at["gold_earned"]] == x[at["refreshes"]] == 0


def test_gail_learns_what_tells_the_human(tmp_path):
    from taverngym.rl.gail import Gail

    torch.manual_seed(0)
    gail = Gail.load(human_turn_file(tmp_path), lr=1e-2, penalty=0.01)
    x = np.zeros((300, gail.human[1].shape[1]), dtype=np.float32)
    turns = [(v, 1 + i % 5) for i, v in enumerate(x)]
    assert gail.update(turns[:10]) == {} and not gail.ready
    for _ in range(20):
        log = gail.update(turns)
    assert log["gail_acc"] > 0.9
    human = x.copy()
    human[:, 0] = 1
    turn = np.array([t for _, t in turns])
    assert (gail.score(human, turn) > gail.usual(turn)).all()
    assert gail.score(x, turn) == pytest.approx(gail.usual(turn), abs=1e-5)
    other = Gail.load(human_turn_file(tmp_path))
    other.restore(gail.state())
    assert (other.score(x, turn) == gail.score(x, turn)).all() and other.ready


@pytest.mark.parametrize("steps", [[60], [7] * 8 + [4]])
def test_gail_pays_a_turn_its_score(tmp_path, monkeypatch, steps):
    """Wherever the rollouts end, the rewards of a turn add up to its score less the usual."""
    from taverngym.rl.gail import Gail

    torch.manual_seed(0)
    gail = Gail.load(human_turn_file(tmp_path))
    gail.ready, gail.mean[:] = True, 0.3
    drained, drain = [], RolloutCollector._drain

    def spy(self):
        before = [list(t) for t in self.traj]
        out = drain(self)
        for old, left in zip(before, self.traj):
            drained.extend(s.reward for s in old[:len(old) - len(left)])
        return out

    monkeypatch.setattr(RolloutCollector, "_drain", spy)

    def play(weight):
        drained.clear()
        # With this seed no hero dies during its own turn, which `due` below does not count.
        torch.manual_seed(2)
        col = RolloutCollector(BatchEnv(2, seed=3), ActorCritic.for_env(**SMALL), gail=gail,
                               gail_weight=weight)
        for n in steps:
            col.collect(n)
        return sum(drained) + sum(s.reward for t in col.traj for s in t), col

    (plain, _), (paid, col) = play(0.0), play(1.0)
    x, turn = np.stack([t[0] for t in col.turns]), np.array([t[1] for t in col.turns])
    due = float((gail.score(x, turn) - gail.usual(turn)).sum())
    # The turns still open are paid up to where they are.
    for s in range(col.env.n_slots):
        now = round(float(col.obs["features"][s][0]) * 20)
        if col.obs["ready"][s] and now == col.tracker.turn[s]:
            due += col.score[s] - gail.usual(now)
    assert len(turn) > 3 and paid - plain == pytest.approx(due, abs=1e-3)


def test_ppo_with_gail(tmp_path):
    turns = human_turn_file(tmp_path)
    small = dict(games=16, steps=128, minibatch=512, hidden=32, layers=1, card_dim=8,
                 save_every=1, device="cpu", gail=0.1, gail_human=turns)
    ppo.train(ppo.PPOConfig(run=str(tmp_path / "g"), iters=3, **small))
    ppo.train(ppo.PPOConfig(run=str(tmp_path / "g"), iters=4, resume="auto", **small))
    log = [json.loads(x) for x in (tmp_path / "g" / "log.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in log] == [1, 2, 3, 4] and "gail_acc" in log[2]
    with pytest.raises(ValueError, match="gail-human"):
        ppo.train(ppo.PPOConfig(run=str(tmp_path / "h"), iters=1, **{**small, "gail_human": None}))


def test_turn_tracker_counts_buys_of_the_warbands_type():
    from taverngym.rl.gail import TURN_FEATURES, TurnTracker

    lay = dict(taverngym.layout())
    # Two Demons and an all-type minion; on offer: a Demon, an Undead, an all-type minion.
    snap = {"turn": 8, "health": 30, "tier": 4, "gold": 9,
            "board": [{"id": "BGS_004"}, {"id": "BGS_004"}, {"id": "BG36_640"}],
            "shop": [{"id": "BGS_004"}, {"id": "BG_ICC_026t"}, {"id": "BG36_640"}]}
    g = taverngym.Game.from_snapshot(json.dumps(snap), 1)
    f = np.frombuffer(g.observe(0)[0], "<f4")[None]
    tracker, slot = TurnTracker(1), np.array([0])
    for action in (lay["A_BUY"], lay["A_BUY"] + 1, lay["A_BUY"] + 2, lay["A_ACTIVATE"], 0):
        x = tracker.see(slot, f)[0][0]
        tracker.act(slot, np.array([action]))
    got = dict(zip(TURN_FEATURES, x.round(3).tolist()))
    assert got["tribe_buys"] == pytest.approx(0.4) and got["activates"] == pytest.approx(0.2)
    assert got["buys"] == pytest.approx(0.3)


def test_improve_compares_actions_and_learns_from_them(tmp_path, capsys):
    from taverngym.rl import improve

    # Scores of three actions; the policy likes the first one, the second is the best.
    scores = np.array([[0.0, 0.0], [2.0, 4.0], [-1.0, 1.0]])
    probs = np.array([0.6, 0.2, 0.2])
    row = improve.advantages(np.array([5, 9, 0]), scores, probs, 12)
    assert np.allclose(row[[5, 9, 0]], [-0.6, 2.4, -0.6]) and row[[1, 2, 3]].sum() == 0
    assert improve.headroom(scores, probs) == pytest.approx(3.0)

    # Gold that is left at the end of the turn counts for nothing.
    class Rich(torch.nn.Module):  # a critic that likes Gold
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, f, c, m):
            return m.float(), f[:, improve.F_GOLD] * self.w + f[:, 0]

    env = BatchEnv(4, seed=0)
    env.step(env.observe()["action_mask"].argmax(1))  # choose a hero
    o = env.observe()
    f, c, m = o["features"], o["cards"], o["action_mask"]
    gold = f[:, improve.F_GOLD].copy()
    assert gold.max() == pytest.approx(0.3)  # 3 Gold on turn 1
    assert improve.turn_end_value(Rich(), f, c, m) == pytest.approx(f[:, 0])
    assert np.array_equal(f[:, improve.F_GOLD], gold)

    init = tmp_path / "init.pt"
    save_checkpoint(init, ActorCritic.for_env(**SMALL), rules={"timewarp_enabled": True})
    cfg = improve.ImproveConfig(
        run=str(tmp_path / "run"), init=str(init), rounds=1, labels=24, label_batch=8, games=8,
        from_turn=2, candidates=3, min_prob=0.0, rollouts=2, epochs=2, minibatch=8,
        eval_episodes=2, env_threads=2, torch_threads=1, device="cpu")
    improve.train(cfg)
    cfg.rounds, cfg.resume, cfg.eval_every = 2, "auto", 0
    improve.train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert [r["round"] for r in recs] == [1, 2]
    assert all(r["labels"] >= 24 and np.isfinite(r["gain"]) for r in recs)
    assert "eval_mean_placement" in recs[0]
    _, ckpt = load_checkpoint(tmp_path / "run" / "final.pt")
    assert ckpt["round"] == 2 and ckpt["rules"]["timewarp_enabled"]

    # A network from `improve` is no critic; the one that run had goes on judging.
    assert "WARNING" not in capsys.readouterr().out
    cfg.run, cfg.init, cfg.resume, cfg.rounds = str(tmp_path / "on"), str(
        tmp_path / "run" / "final.pt"), None, 0
    improve.train(cfg)
    assert "WARNING: the critic" in capsys.readouterr().out
    cfg.critic = str(init)
    improve.train(cfg)
    assert "WARNING" not in capsys.readouterr().out


def test_critic_learns_how_games_end(tmp_path, capsys):
    from taverngym.rl import critic, improve

    init, out = tmp_path / "init.pt", tmp_path / "new" / "critic.pt"
    save_checkpoint(init, ActorCritic.for_env(**SMALL), rules={"timewarp_enabled": True},
                    config={"gail": 0.2})
    cfg = critic.CriticConfig(
        policy=str(init), critic=str(init), boards=str(boards_file(tmp_path)), out=str(out),
        episodes=12, eval_episodes=4, games=4, epochs=3, minibatch=16, lr=3e-3, env_threads=2,
        torch_threads=1, device="cpu")
    log = critic.train(cfg)
    assert [x["epoch"] for x in log] == [0, 1, 2, 3] and log[-1]["mse"] < log[0]["mse"]
    ckpt = torch.load(out, weights_only=False)
    assert ckpt["config"] == {"gail": 0.2} and ckpt["rules"] == {"timewarp_enabled": True}

    model = load_checkpoint(init)[0].eval()
    f, c, m, y, turn = critic.play(model, None, None, 8, cfg, 3)
    f = f[np.arange(len(y))]
    assert (f[:, improve.F_GOLD] == 0).all() and np.allclose(f[:, 0] * 20, turn)
    assert m[:, improve.A_END].all() and (turn >= 1).all() and (turn == 1).sum() == 8 and (abs(y) <= 1).all()

    # Games that begin in the middle, from a human position.
    cfg.practice_share, cfg.practice_turns = 1.0, [8, 8]
    turn = critic.play(model, load_boards(practice_file(tmp_path), "train"), None, 8, cfg, 3)[4]
    assert turn.min() == 8


def test_improve_scores_late_warbands_by_duels(tmp_path):
    from taverngym import N_ACTIONS
    from taverngym._core import Pool
    from taverngym.rl import improve

    recs = load_boards(boards_file(tmp_path), "train")
    env = BatchEnv(2, seed=0)
    for _ in range(60):
        env.step(env.bot_actions())
    duels = improve.Duels(recs, 3)
    rng = np.random.default_rng(0)
    assert len(duels.draw(99, rng)) == 3
    pool = Pool([env.game(0), env.game(1)], [0, 1], [1, 2], [N_ACTIONS] * 2)
    picks = np.zeros((2, 3), int)
    won = duels.fight(pool, [0, 1], picks, np.arange(1, 7).reshape(2, 3))
    assert won.shape == (2,) and (abs(won) <= 1).all()

    init = tmp_path / "init.pt"
    save_checkpoint(init, ActorCritic.for_env(**SMALL))
    cfg = improve.ImproveConfig(
        run=str(tmp_path / "run"), init=str(init), boards=str(boards_file(tmp_path)), rounds=1,
        labels=16, label_batch=8, games=8, from_turn=2, practice_share=0.0, candidates=3,
        min_prob=0.0, rollouts=2, epochs=1, minibatch=8, eval_every=0, env_threads=2,
        torch_threads=1, duels=2, duel_turn=2, device="cpu")
    improve.train(cfg)
    rec = json.loads((tmp_path / "run" / "log.jsonl").read_text())
    assert rec["labels"] >= 16 and np.isfinite(rec["gain"])

    # Two more turns before the score; upgrading the Tavern is always tried.
    cfg.run, cfg.horizon = str(tmp_path / "far"), 2
    model = load_checkpoint(init)[0].eval()
    env = BatchEnv(4, seed=1, controlled=(0,))
    o = env.observe()
    while not o["action_mask"][:, improve.A_UPGRADE].any():
        env.step(env.bot_actions())
        o = env.observe()
    at = np.flatnonzero(o["action_mask"][:, improve.A_UPGRADE])
    obs = tuple(o[k][at] for k in ("features", "cards", "action_mask"))
    games = [env.game(int(i)) for i in at]
    foe = improve.Duels(recs, 8)
    cfg.far_rollouts = 3
    for got in improve.compare_all(model, model, games, obs, cfg, rng, duels, foe):
        assert improve.A_UPGRADE in got[0] and np.isfinite(got[1]).all() and got[1].shape[1] == 3
    improve.train(cfg)
    rec = json.loads((tmp_path / "far" / "log.jsonl").read_text())
    assert rec["labels"] >= 16 and np.isfinite(rec["gain"])


def test_a_low_temperature_nears_the_likeliest_action():
    torch.manual_seed(0)
    model = ActorCritic.for_env(**SMALL)
    f = torch.zeros(64, taverngym.OBS_FLOATS)
    c = torch.zeros(64, taverngym.OBS_CARDS, dtype=torch.long)
    m = torch.ones(64, taverngym.N_ACTIONS, dtype=torch.bool)
    cold = model.act(f, c, m, temperature=1e-6)[0]
    assert (cold == model.act(f, c, m, greedy=True)[0]).all()
    assert len(model.act(f, c, m)[0].unique()) > 10


def test_sell_values_follow_the_observation_and_old_networks_load(tmp_path):
    from taverngym.rl.sell import sell_values, with_sell_values
    from taverngym.rl.tokens import TokenActorCritic

    env, n = BatchEnv(8, seed=3), dict(taverngym.layout())["SELL_F"]
    for _ in range(300):
        o = env.observe()
        f, c, m = o["features"], o["cards"], o["action_mask"]
        assert np.allclose(sell_values(f, c), f[:, -n:])
        env.step(env.bot_actions())
    assert f[:, -n:].any() and np.array_equal(with_sell_values(f[:, :-n], c), f)
    f[:, 28], c[:, 19] = 1, 1 + next(i for i, x in enumerate(json.loads(taverngym.catalog_json()))
                                     if x["id"] == "BG24_018")
    assert (sell_values(f, c)[:, 0] == 1).all()  # 5 Gold after a loss

    torch.manual_seed(0)
    new = TokenActorCritic.for_env(hidden=32, layers=1, pair=True)
    old = TokenActorCritic(**{**{k: v for k, v in new.dims.items() if k != "arch"},
                              "obs_floats": taverngym.OBS_FLOATS - n})
    old.load_state_dict({k: v for k, v in new.state_dict().items() if k != "sell.weight"})
    path = tmp_path / "old.pt"
    save_checkpoint(path, old)
    ckpt = torch.load(path, weights_only=False)
    ckpt["env"]["obs_floats"] -= n
    torch.save(ckpt, path)
    got, _ = load_checkpoint(path)
    assert got.dims["obs_floats"] == taverngym.OBS_FLOATS
    x = torch.as_tensor(f), torch.as_tensor(c).long(), torch.as_tensor(m)
    want = old(x[0][:, :-n], *x[1:])
    assert all(torch.allclose(a, b) for a, b in zip(got(*x), want))
    with torch.no_grad():
        got.sell.weight.normal_()  # and from here on it can use them
    lost = x[0].clone()
    lost[:, -n] = 1.0  # the first minion of the warband sells for 5
    assert not torch.allclose(got(lost, *x[1:])[1], got(*x)[1])


def test_digits_and_the_next_opponent_only():
    from taverngym.rl.tokens import N_DIGITS, TokenActorCritic, digits

    f = torch.zeros(1, taverngym.OBS_FLOATS)
    f[0, 0], f[0, 5], f[0, 6], f[0, 7], f[0, 10], f[0, 28] = 11 / 20, 40 / 40, 5 / 20, 3.7, 4 / 6, 1
    d = digits(f)[0]
    assert d.shape == (N_DIGITS,)
    # 11 = 23, 40 = 220, 5 = 11 and 37 = 211 in base 4, the lowest digit first
    want = [3, 2, 0, 0, 2, 2, 1, 1, 0, 1, 1, 2, 0]
    assert (torch.expm1(d[:13] * np.log(4)).round().int().tolist()) == want
    assert d[13:].tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 1]

    env, g = BatchEnv(8, seed=3), dict(taverngym.layout())
    for _ in range(400):
        env.step(env.bot_actions())
    o = env.observe()
    x = [torch.as_tensor(o["features"]), torch.as_tensor(o["cards"]).long(),
         torch.as_tensor(o["action_mask"])]
    torch.manual_seed(0)
    model = TokenActorCritic.for_env(hidden=32, layers=1, pair=True, inputs="digits")
    base = model(*x)
    opp = g["N_OPP"] * (g["OPP_F"] + g["N_BOARD"] * g["MINION_F"])
    at = taverngym.OBS_FLOATS - g["SELL_F"] - opp
    pub = x[0][:, at:at + g["N_OPP"] * g["OPP_F"]].reshape(len(x[0]), g["N_OPP"], -1)
    assert (pub[..., 8].sum(1) <= 1).all() and pub[..., 8].any()

    def tiers(which):  # another Tavern Tier for these opponents
        p = pub.clone()
        p[..., 4] += which.float()
        y = x[0].clone()
        y[:, at:at + g["N_OPP"] * g["OPP_F"]] = p.flatten(1)
        return model(y, *x[1:])

    assert all(torch.equal(a, b) for a, b in zip(tiers(pub[..., 8] == 0), base))
    assert not torch.allclose(tiers(pub[..., 8] > 0)[1], base[1])
    (base[0].exp().sum() + base[1].sum()).backward()
    assert model.digits.weight.grad.any() and model.card_digits.weight.grad.any()
