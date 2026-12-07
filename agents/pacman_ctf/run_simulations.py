"""MCTS simulations from the current state."""

import copy
from collections import defaultdict

import numpy as np
import torch

from model import ACTIONS
from observation_builder import Team, build_observation, with_prev_action

TEAMS = ("blue", "red")
C_PUCT = 1.25


def key(x):
    """Hashable key of a builder observation (agent 0's, from build_observation)."""
    return x.tobytes()


def evaluate(model, x0, m0, m1):
    """One batch: agent 0, then agent 1 given each a0 (previous action channel set to a0).
    x0: agent 0's builder observation. m0, m1: action masks of agent 0 and agent 1.
    Returns P (6, 5): row 0 = P(a0), row 1 + a0 = P(a1 | a0); and agent 0's value.
    """
    xs = np.stack([x0] + [with_prev_action(x0, a0) for a0 in range(ACTIONS)])
    ms = np.stack([m0] + [m1] * ACTIONS)
    device = next(model.parameters()).device
    with torch.no_grad():
        logits, values = model(torch.as_tensor(xs, device=device), torch.as_tensor(ms, device=device))
    return torch.softmax(logits, -1).cpu().numpy(), values[0].item()


def compute_action(p, mask, w, n, c=C_PUCT):
    """PUCT action: argmax over valid actions of Q + U.
    p: (5,) prior of the acting agent. mask: (5,), 1 for valid actions.
    w, n: (5,) W and N of this agent's actions at the node.
    """
    # Q = W / N; 0 where N = 0.
    q = np.divide(w, n, out=np.zeros_like(w), where=n > 0)
    u = c * p * np.sqrt(n.sum()) / (1 + n)
    s = np.where(mask, q + u, -np.inf)
    # Argmax with random tie-breaking.
    return int(np.random.choice(np.flatnonzero(s == s.max())))


def run_simulations(model, env, obs, masks, total_food, max_time, num_simulations=800):
    """model: the network (model.Net). env: a copy of the environment at the current state.
    obs: current builder (transformed) observations from build_observation (or build_initial_observation
    at the role step), not the env's, keyed by agent.
    masks: current action masks, keyed by agent. total_food, max_time: as in build_observation.
    num_simulations: number of simulations to run.
    """
    # One graph per team; a node is the team's agent 0 builder observation.
    # W, N keyed by key(observation): a 5 x 5 array over joint actions (a0, a1); missing nodes are all 0.
    W = {t: defaultdict(lambda: np.zeros((ACTIONS, ACTIONS))) for t in TEAMS}
    N = {t: defaultdict(lambda: np.zeros((ACTIONS, ACTIONS))) for t in TEAMS}
    # Cache per node: (P, value) from evaluate, computed once when the node is added.
    cache = {t: {} for t in TEAMS}

    def add(t, x0, m):
        """Adds a team's node (if new) and returns its cached (P, value)."""
        k = key(x0)
        if k not in N[t]:
            W[t][k], N[t][k] = np.zeros((ACTIONS, ACTIONS)), np.zeros((ACTIONS, ACTIONS))
            cache[t][k] = evaluate(model, x0, m[f"{t}_0"], m[f"{t}_1"])
        return cache[t][k]

    # The root starts in both graphs.
    for t in TEAMS:
        add(t, obs[f"{t}_0"], masks)

    for _ in range(num_simulations):
        sim_env = copy.deepcopy(env)
        x, m = {t: obs[f"{t}_0"] for t in TEAMS}, masks
        # (team, node key, a0, a1) visited in this simulation, for the backup.
        path = []
        done = False
        # Descend while the current node is in both graphs (membership checked on N: no defaultdict insert).
        while not done and all(key(x[t]) in N[t] for t in TEAMS):
            actions = {}
            for t in TEAMS:
                k = key(x[t])
                p, _ = cache[t][k]
                # Agent 0: prior P(a0); W, N of a0 summed over a1.
                a0 = compute_action(p[0], m[f"{t}_0"], W[t][k].sum(1), N[t][k].sum(1))
                # Agent 1: prior P(a1 | a0); W, N of row a0.
                a1 = compute_action(p[1 + a0], m[f"{t}_1"], W[t][k][a0], N[t][k][a0])
                actions[f"{t}_0"], actions[f"{t}_1"] = a0, a1
                path.append((t, k, a0, a1))
            # Joint action through the env, then the new builder observations of each team's agent 0.
            env_obs, rewards, terms, truncs, infos = sim_env.step(actions)
            done = any(terms.values()) or any(truncs.values())
            if not done:
                x = {t: build_observation(env_obs[f"{t}_0"], Team[t.upper()], total_food, max_time)
                     for t in TEAMS}
                m = {a: infos[a]["action_mask"] for a in infos}

        # Value v from blue's view: the game result if over (end_reward_only), else the network's value of
        # blue agent 0's observation. Red's value is -v.
        if done:
            v = rewards["blue_0"]
        else:
            # Add the new node to both graphs (kept as is if a team already has it).
            _, v = add("blue", x["blue"], m)
            add("red", x["red"], m)
        # Backup: update W with v (blue) or -v (red), and N, along the path.
        for t, k, a0, a1 in path:
            W[t][k][a0, a1] += v if t == "blue" else -v
            N[t][k][a0, a1] += 1

    # Root outputs. pi: root visit counts as a distribution (counts sum to num_simulations).
    # P: network policy after masking. V: network value of blue agent 0's observation.
    # actions: joint action; a0 sampled from agent 0's pi, a1 from agent 1's pi given a0.
    pi, P, actions = {}, {}, {}
    for t in TEAMS:
        k = key(obs[f"{t}_0"])
        n, (p, _) = N[t][k], cache[t][k]
        # Agent 0: visits over a0, summed over a1.
        pi[f"{t}_0"] = n.sum(1) / n.sum()
        a0 = int(np.random.choice(ACTIONS, p=pi[f"{t}_0"]))
        # Agent 1: visits over a1 in row a0.
        pi[f"{t}_1"] = n[a0] / n[a0].sum()
        a1 = int(np.random.choice(ACTIONS, p=pi[f"{t}_1"]))
        actions[f"{t}_0"], actions[f"{t}_1"] = a0, a1
        P[f"{t}_0"], P[f"{t}_1"] = p[0], p[1 + a0]
    V = cache["blue"][key(obs["blue_0"])][1]
    return pi, P, V, actions
