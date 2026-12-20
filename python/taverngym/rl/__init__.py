"""Reinforcement learning on TavernGym (needs PyTorch: `pip install ".[rl]"`).

- `model.ActorCritic`: card embeddings + MLP trunk, masked policy head and value head.
- `bc`: behaviour cloning from the scripted bot (DAgger), a warm start for PPO.
- `bc_replay`: behaviour cloning from replay decisions (`taverngym.replay`).
- `ppo`: PPO with action masking on `BatchEnv` (learner vs bots, or self-play).
- `evaluate`: mean placement against the scripted bots on fixed seeds.
- `trace`: one game of a policy, decision by decision, for Tavern Workbench.

Command line: `python -m taverngym.rl {bc,bc-replay,ppo,eval,trace} --help`. See docs/RL.md.
"""
