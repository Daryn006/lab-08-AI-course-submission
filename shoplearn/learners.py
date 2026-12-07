import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    future = np.einsum("ast,t->sa", p_next, v)
    return np.where(mask, reward + gamma * future, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[q[state, legal].argmax()])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    future = q[next_state, mask[next_state]].max()
    q[state, action] += alpha * (reward + gamma * future - q[state, action])
