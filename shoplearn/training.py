from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self):
        for name in ("fee", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not self.half_life > 0:
            raise ValueError("half-life must be positive")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")


class Session:
    def __init__(self, settings):
        self.settings = settings
        self.env = InventoryEnv(ShopParams(order_fixed_cost=settings.fee))
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        self.env.reset(seed=env_seed)
        self.agent = np.random.default_rng(agent_seed)
        self.mask = legal_mask(self.env.params)
        self.q = np.where(self.mask, 0.0, -np.inf)
        self.visits = np.zeros(self.mask.shape, dtype=np.int64)
        self.days = 0

    def train(self, days):
        state = self.env.get_state()["stock"]
        for _ in range(days):
            action = epsilon_greedy(self.q, state, self.settings.epsilon, self.mask, self.agent)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = self.settings.alpha / (1.0 + self.visits[state, action] / self.settings.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, self.mask)
            state = next_state
            if terminated or truncated:
                state, _ = self.env.reset()
        self.days += days
