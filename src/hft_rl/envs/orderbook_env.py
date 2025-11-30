
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class OrderBookEnv(gym.Env):
    """
    Simplified limit order book environment with probabilistic fills.

    Observations:
        best bid, best ask, mid-price, current inventory, last mid-price return.

    Actions:
        0: flat (no quotes)
        1: quote bid
        2: quote ask
        3: quote both sides

    Reward:
        change in marked-to-market PnL minus an inventory penalty.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        max_inventory: int = 10,
        inventory_penalty: float = 0.01,
        fee_per_trade: float = 0.0001,
        episode_length: int = 1_000,
        mid_price_init: float = 100.0,
        base_spread: float = 0.02,
        spread_volatility: float = 0.15,
        price_drift: float = 0.0,
        price_volatility: float = 0.001,
        tick_size: float = 0.01,
        fill_prob_at_touch: float = 0.25,
        fill_sensitivity: float = 25.0,
        lot_size: float = 1.0,
    ) -> None:
        super().__init__()

        self.max_inventory = max_inventory
        self.inventory_penalty = inventory_penalty
        self.fee_per_trade = fee_per_trade
        self.episode_length = episode_length
        self.mid_price_init = mid_price_init
        self.base_spread = base_spread
        self.spread_volatility = spread_volatility
        self.price_drift = price_drift
        self.price_volatility = price_volatility
        self.tick_size = tick_size
        self.fill_prob_at_touch = fill_prob_at_touch
        self.fill_sensitivity = fill_sensitivity
        self.lot_size = lot_size

        # Actions: flat / bid / ask / both
        self.action_space = spaces.Discrete(4)

        # Observation: best bid, best ask, mid-price, inventory, last return
        obs_low = np.array(
            [0.0, 0.0, 0.0, -max_inventory, -np.inf], dtype=np.float32
        )
        obs_high = np.array(
            [np.inf, np.inf, np.inf, max_inventory, np.inf], dtype=np.float32
        )
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)

        self._t = 0
        self._mid_price = self.mid_price_init
        self._inventory = 0.0
        self._cash = 0.0
        self._last_return = 0.0
        self._half_spread = 0.5 * self.base_spread
        self._best_bid = self._mid_price - self._half_spread
        self._best_ask = self._mid_price + self._half_spread

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._t = 0
        self._mid_price = self.mid_price_init
        self._inventory = 0.0
        self._cash = 0.0
        self._last_return = 0.0
        self._update_quotes()

        return self._get_obs(), {}

    def step(self, action: int):
        price_ret = float(self.np_random.normal(self.price_drift, self.price_volatility))
        old_price = self._mid_price
        self._mid_price = max(self.tick_size, self._mid_price * (1 + price_ret))
        self._last_return = (self._mid_price - old_price) / old_price
        self._update_quotes()

        pnl_before = self._pnl()
        fees_paid = 0.0

        bid_allowed = action in (1, 3) and self._inventory < self.max_inventory
        ask_allowed = action in (2, 3) and self._inventory > -self.max_inventory

        bid_filled = False
        ask_filled = False

        if bid_allowed:
            bid_filled, bid_fee = self._maybe_fill(side="bid")
            fees_paid += bid_fee
        if ask_allowed:
            ask_filled, ask_fee = self._maybe_fill(side="ask")
            fees_paid += ask_fee

        pnl_after = self._pnl()
        pnl_change = pnl_after - pnl_before

        inv_penalty = self.inventory_penalty * (abs(self._inventory) / self.max_inventory)
        reward = pnl_change - inv_penalty

        self._t += 1
        terminated = self._t >= self.episode_length
        truncated = False

        obs = self._get_obs()
        info = {
            "pnl": pnl_after,
            "fees_paid": fees_paid,
            "best_bid": self._best_bid,
            "best_ask": self._best_ask,
            "bid_filled": bid_filled,
            "ask_filled": ask_filled,
            "inventory": self._inventory,
        }
        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [
                self._best_bid,
                self._best_ask,
                self._mid_price,
                self._inventory,
                self._last_return,
            ],
            dtype=np.float32,
        )

    def _pnl(self) -> float:
        return float(self._cash + self._inventory * self._mid_price)

    def _update_quotes(self) -> None:
        spread_shock = self.np_random.normal(0.0, self.spread_volatility)
        self._half_spread = max(
            self.tick_size, 0.5 * self.base_spread * (1.0 + spread_shock)
        )
        self._best_bid = max(self.tick_size, self._mid_price - self._half_spread)
        self._best_ask = self._mid_price + self._half_spread

    def _fill_probability(self) -> float:
        decay_term = max(0.0, self._half_spread - self.tick_size)
        prob = self.fill_prob_at_touch * np.exp(-self.fill_sensitivity * decay_term)
        return float(np.clip(prob, 0.0, 1.0))

    def _maybe_fill(self, side: str) -> tuple[bool, float]:
        prob = self._fill_probability()
        filled = bool(self.np_random.random() < prob)
        fee_paid = 0.0

        if not filled:
            return filled, fee_paid

        fill_price = self._best_bid if side == "bid" else self._best_ask
        trade_value = fill_price * self.lot_size
        fee_paid = self.fee_per_trade * trade_value

        if side == "bid":
            self._inventory += self.lot_size
            self._cash -= trade_value
        else:
            self._inventory -= self.lot_size
            self._cash += trade_value

        self._cash -= fee_paid
        return filled, fee_paid

    def render(self):
        print(
            f"t={self._t}, mid={self._mid_price:.4f}, bid={self._best_bid:.4f}, "
            f"ask={self._best_ask:.4f}, inv={self._inventory:.2f}, pnl={self._pnl():.4f}"
        )
