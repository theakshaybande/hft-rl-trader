import numpy as np
import gymnasium as gym
from gymnasium import spaces


class OrderBookEnv(gym.Env):
    """
    Simplified limit order book environment for RL experiments.

    State (example):
        - best bid price
        - best ask price
        - mid-price return over last N steps
        - inventory
        - cash / unrealized PnL

    Action (example):
        0: flat (no order)
        1: quote bid
        2: quote ask
        3: quote both sides (market making)

    Reward (example):
        change in PnL - inventory_penalty * |inventory|
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        max_inventory: int = 10,
        inventory_penalty: float = 0.01,
        fee_per_trade: float = 0.0001,
        episode_length: int = 1_000,
    ):
        super().__init__()

        self.max_inventory = max_inventory
        self.inventory_penalty = inventory_penalty
        self.fee_per_trade = fee_per_trade
        self.episode_length = episode_length

        # Actions: flat / bid / ask / both
        self.action_space = spaces.Discrete(4)

        # Observation space (placeholder: we’ll let Codex refine)
        # [mid_price, inventory, last_return]
        obs_low = np.array([0.0, -max_inventory, -np.inf], dtype=np.float32)
        obs_high = np.array([np.inf, max_inventory, np.inf], dtype=np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)

        self._t = 0
        self._mid_price = 100.0
        self._inventory = 0
        self._cash = 0.0
        self._last_return = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        self._mid_price = 100.0
        self._inventory = 0
        self._cash = 0.0
        self._last_return = 0.0

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        # Toy price dynamics for now – we’ll ask Codex to improve this.
        noise = self.np_random.normal(0, 0.01)
        old_price = self._mid_price
        self._mid_price = max(0.01, self._mid_price * (1 + noise))
        self._last_return = (self._mid_price - old_price) / old_price

        # TODO: implement fills & inventory dynamics properly
        trade_pnl = 0.0
        fee = 0.0

        # Placeholder: no real trades yet
        pnl_before = self._pnl()
        pnl_after = self._pnl()
        pnl_change = pnl_after - pnl_before

        inv_penalty = self.inventory_penalty * abs(self._inventory)
        reward = pnl_change - inv_penalty - fee

        self._t += 1
        terminated = self._t >= self.episode_length
        truncated = False

        obs = self._get_obs()
        info = {"pnl": pnl_after}

        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        return np.array(
            [self._mid_price, self._inventory, self._last_return],
            dtype=np.float32,
        )

    def _pnl(self):
        return self._cash + self._inventory * self._mid_price

    def render(self):
        print(
            f"t={self._t}, mid={self._mid_price:.4f}, inv={self._inventory}, "
            f"pnl={self._pnl():.4f}"
        )
