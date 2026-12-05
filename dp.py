"""
dp.py - Planning by Dynamic Programming (Task 3).
Both algorithms use the KNOWN model env.P (transition probabilities and rewards).
"""
import numpy as np


def q_values(env, V, gamma, s):
    """Q(s,a) = sum_s' P(s'|s,a) [ R + gamma * V(s') ] for all actions."""
    q = np.zeros(env.n_actions)
    for a in range(env.n_actions):
        for p, s2, r, done, _ in env.P[(s, a)]:
            q[a] += p * (r + (0.0 if done else gamma * V[s2]))
    return q


def greedy_policy_from_v(env, V, gamma):
    policy = -np.ones(env.n_states, dtype=int)
    for s in env.decision_states:
        policy[s] = int(np.argmax(q_values(env, V, gamma, s)))
    return policy


def value_iteration(env, gamma=0.95, theta=1e-8, snapshots=(1, 5, 10)):
    """Repeatedly apply the Bellman optimality backup until values stop changing."""
    V = np.zeros(env.n_states)
    snaps, it = {}, 0
    while True:
        V_new = V.copy()
        delta = 0.0
        for s in env.decision_states:
            V_new[s] = q_values(env, V, gamma, s).max()
            delta = max(delta, abs(V_new[s] - V[s]))
        V = V_new
        it += 1
        if it in snapshots:
            snaps[it] = (V.copy(), greedy_policy_from_v(env, V, gamma))
        if delta < theta:
            break
    policy = greedy_policy_from_v(env, V, gamma)
    snaps[it] = (V.copy(), policy.copy())
    return V, policy, it, snaps


def policy_evaluation(env, policy, gamma, V=None, theta=1e-8):
    V = np.zeros(env.n_states) if V is None else V.copy()
    while True:
        delta = 0.0
        for s in env.decision_states:
            a = policy[s]
            v = sum(p * (r + (0.0 if done else gamma * V[s2]))
                    for p, s2, r, done, _ in env.P[(s, a)])
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < theta:
            return V


def policy_iteration(env, gamma=0.95, theta=1e-8):
    """Alternate full policy evaluation and greedy policy improvement."""
    policy = -np.ones(env.n_states, dtype=int)
    for s in env.decision_states:
        policy[s] = 0                                  # start with "always Up"
    V = np.zeros(env.n_states)
    snaps, it = {}, 0
    while True:
        V = policy_evaluation(env, policy, gamma, V, theta)
        stable = True
        for s in env.decision_states:
            q = q_values(env, V, gamma, s)
            best = int(np.argmax(q))
            if q[best] > q[policy[s]] + 1e-9:          # only switch on strict improvement
                policy[s] = best
                stable = False
        it += 1
        snaps[it] = (V.copy(), policy.copy())
        if stable:
            return V, policy, it, snaps
