import numpy as np
import torch

from hft_rl.envs.orderbook_env import OrderBookEnv
from hft_rl.agents.dqn_agent import DQNAgent, DQNConfig


def train(num_episodes: int = 200):
    env = OrderBookEnv()
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    agent = DQNAgent(obs_dim, n_actions, DQNConfig())
    returns = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        ep_return = 0.0

        while not done:
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.replay.add(obs, action, reward, next_obs, done)
            agent.total_steps += 1
            loss = agent.update()

            ep_return += reward
            obs = next_obs

        returns.append(ep_return)
        mean_last_20 = np.mean(returns[-20:])

        print(
            f"Episode {ep+1}/{num_episodes} | "
            f"Return: {ep_return:.3f} | "
            f"Mean last 20: {mean_last_20:.3f}"
        )

    torch.save(agent.q_net.state_dict(), "dqn_orderbook.pt")
    print("Saved model to dqn_orderbook.pt")


if __name__ == "__main__":
    train()
