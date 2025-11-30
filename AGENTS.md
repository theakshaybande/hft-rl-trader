# Codex Agent Instructions for hft-rl-trader

You are assisting with a **high-frequency trading reinforcement learning project**.

## Context

- Language: **Python** (with potential future C++ extensions)
- Domain: simplified **limit order book** trading and RL agents
- Repo goals:
  - Clean, production-friendly code that a quant / HFT firm would respect
  - Clear separation of concerns: env, agents, scripts, tests
  - No Jupyter-only magic; scripts should be runnable from CLI

## Expectations

- Prefer **vectorised NumPy/PyTorch ops** over slow Python loops.
- Keep modules small and cohesive.
- Write docstrings and minimal type hints for public functions.
- When changing multiple files, group them into logical commits (I will run `git commit`).

## What you may NOT do

- Do not hard-code API keys or secrets.
- Do not add heavyweight dependencies without justification.
- Do not touch git remotes or credentials.

## Initial Tasks

1. Flesh out `src/hft_rl/envs/orderbook_env.py` as a Gymnasium-style Env:
   - Discrete or small continuous action space for quoting / inventory decisions.
   - Observations include best bid/ask, mid-price, inventory, recent returns.
   - Deterministic, simple mechanics first; we can add realism later.

2. Implement a baseline DQN agent in `src/hft_rl/agents/dqn_agent.py`:
   - PyTorch network
   - replay buffer
   - epsilon-greedy policy

3. Implement `scripts/train_dqn.py`:
   - Training loop
   - Periodic evaluation
   - Save model checkpoints

Ask me before making radical architecture changes.
