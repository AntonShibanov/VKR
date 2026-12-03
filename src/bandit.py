# src/bandit.py
"""Linear contextual bandit with Thompson sampling (disjoint arms, reward-based).

This is NOT an implementation of AQD's LinTS-Delta: there is no LightGBM prior,
no residual target and no resource regulator. Treat it as a generic LinTS baseline.
"""
import numpy as np


class LinTSRouter:
    """Disjoint-arm linear Thompson sampling router."""

    def __init__(self, n_actions: int = 2, dim: int = 11, alpha: float = 1.0, seed: int = 0) -> None:
        self.n_actions = n_actions                                       # number of engines
        self.rng = np.random.default_rng(seed)                           # sampling generator
        self.A = [alpha * np.eye(dim) for _ in range(n_actions)]         # precision matrix per arm (prior alpha * I)
        self.b = [np.zeros(dim) for _ in range(n_actions)]               # reward-weighted feature sum per arm
        self._last_x: np.ndarray | None = None                           # context seen at decision time

    def route(self, query, env, valid_actions):
        """Pick an arm by sampling weights from each arm's posterior."""
        x = env.state_vector(query)                                      # context BEFORE env.step()
        self._last_x = x                                                 # remembered for update()
        scores = {}
        for a in valid_actions:
            A_inv = np.linalg.inv(self.A[a])
            mu = A_inv @ self.b[a]
            theta = self.rng.multivariate_normal(mu, A_inv)
            scores[a] = float(x @ theta)
        return max(scores, key=scores.get)

    def update(self, query, env, action, reward):
        """Update the chosen arm using the context from route(), not the post-step state."""
        if self._last_x is None:
            raise RuntimeError("update() called before route()")
        x = self._last_x                                                 # decision-time context
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x