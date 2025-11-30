# HFT-RL Trader

Experimental playground for **reinforcement learning agents** trading on a
simplified **limit order book (LOB)**.

## Goals

- Simulate a stylised HFT environment (order book, mid-price, spread, fees)
- Train RL agents (DQN to start) on:
  - Inventory management
  - Quote placement (bid/ask)
  - PnL / risk-adjusted reward
- Keep everything **clean, testable and realistic enough** to show employers.

## Project Structure

```text
src/hft_rl/
  envs/orderbook_env.py   # Gymnasium-compatible LOB environment
  agents/dqn_agent.py     # Simple PyTorch DQN agent
scripts/train_dqn.py      # Training entrypoint
AGENTS.md                 # Instructions for OpenAI Codex
```

## Quickstart

1. Create a virtual environment and install dependencies: `python -m venv .venv && .venv/Scripts/activate && pip install -r requirements.txt`
2. Run the training script: `python scripts/train_dqn.py`
