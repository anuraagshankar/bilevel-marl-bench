"""MCTS simulations from the current state."""

import copy
from collections import defaultdict

import numpy as np
import torch

from model import ACTIONS
from observation_builder import Team, build_observation, with_prev_action
from utils import MinMaxScaler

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


def compute_action(p, mask, w, n, scaler, c=C_PUCT):
    """PUCT action: argmax over valid actions of Q + U.
    p: (5,) prior of the acting agent. mask: (5,), 1 for valid actions.
    w, n: (5,) W and N of this agent's actions at the node. scaler: the team's MinMaxScaler.
    """
    # Q = W / N, rescaled by the scaler; 0 where N = 0 (also after rescaling, as in MuZero).
    q = np.divide(w, n, out=np.zeros_like(w), where=n > 0)
    q = np.where(n > 0, scaler.normalize(q), 0)
    u = c * p * np.sqrt(n.sum()) / (1 + n)
    s = np.where(mask, q + u, -np.inf)
    # Argmax with random tie-breaking.
    return int(np.random.choice(np.flatnonzero(s == s.max())))


def random_actions(masks, teams):
    """Uniformly random legal actions for the agents of the teams not in teams."""
    return {a: int(np.random.choice(np.flatnonzero(m))) for a, m in masks.items() if a.rsplit("_", 1)[0] not in teams}


def sample(p):
    """An action drawn from p (renormalized: float32 softmax output may not sum to exactly 1)."""
    p = np.asarray(p, dtype=np.float64)
    return int(np.random.choice(len(p), p=p / p.sum()))


def opponent_actions(opponent, x, masks, teams, cache=None):
    """Actions of the teams not in teams. opponent None: uniformly random legal moves. Otherwise a frozen network
    (model.Net) whose policy alone plays them (no search): a0 sampled from P(a0), a1 from P(a1 | a0).
    x: builder observations of those teams' agent 0, keyed by team (only needed with opponent).
    cache: optional dict of the opponent's P by observation key, reused across calls.
    """
    if opponent is None:
        return random_actions(masks, teams)
    actions = {}
    for t in TEAMS:
        if t in teams:
            continue
        k = key(x[t])
        p = cache.get(k) if cache is not None else None
        if p is None:
            p = evaluate(opponent, x[t], masks[f"{t}_0"], masks[f"{t}_1"])[0]
            if cache is not None:
                cache[k] = p
        actions[f"{t}_0"] = a0 = sample(p[0])
        actions[f"{t}_1"] = sample(p[1 + a0])
    return actions


def run_simulations(model, env, obs, masks, total_food, max_time, num_simulations=800, teams=TEAMS, gamma=1.0,
                    normalize_q=False, opponent=None):
    """model: the network (model.Net), or one per searching team: {team: network}; then each team's tree uses its
    own network's priors and values. env: a copy of the environment at the current state.
    obs: current builder (transformed) observations from build_observation (or build_initial_observation
    at the role step), not the env's, keyed by agent; only the agents of teams are needed.
    masks: current action masks, keyed by agent. total_food, max_time: as in build_observation.
    num_simulations: number of simulations to run.
    teams: the teams that search. The other team plays uniformly random legal actions, in the simulations and
    in the returned joint action; the network never sees its observations.
    opponent: None (random, as above), or a frozen network (model.Net) that plays the other team with its policy
    alone, in the simulations and in the returned joint action; obs then also holds that team's agent 0.
    gamma: discount per step (joint move): a value or reward d steps below a node counts gamma^d there.
    normalize_q: rescale Q to [0, 1] in PUCT by the smallest and largest Q in the team's tree (MinMaxScaler).
    """
    # One graph per team; a node is the team's agent 0 builder observation.
    # W, N keyed by key(observation): a 5 x 5 array over joint actions (a0, a1); missing nodes are all 0.
    W = {t: defaultdict(lambda: np.zeros((ACTIONS, ACTIONS))) for t in teams}
    N = {t: defaultdict(lambda: np.zeros((ACTIONS, ACTIONS))) for t in teams}
    # Cache per node: (P, value) from evaluate, computed once when the node is added.
    cache = {t: {} for t in teams}
    nets = model if isinstance(model, dict) else {t: model for t in teams}
    # Per team; only updated with normalize_q, otherwise it leaves Q unchanged.
    scaler = {t: MinMaxScaler() for t in teams}
    # Teams whose builder observations are tracked: the searching teams, and the opponent's if it is a network.
    observed = TEAMS if opponent is not None else teams
    # The opponent network's P by observation key, shared by all simulations of this move.
    opponent_cache = {}

    def add(t, x0, m):
        """Adds a team's node (if new) and returns its cached (P, value)."""
        k = key(x0)
        if k not in N[t]:
            W[t][k], N[t][k] = np.zeros((ACTIONS, ACTIONS)), np.zeros((ACTIONS, ACTIONS))
            cache[t][k] = evaluate(nets[t], x0, m[f"{t}_0"], m[f"{t}_1"])
        return cache[t][k]

    # The root starts in every searching team's graph.
    for t in teams:
        add(t, obs[f"{t}_0"], masks)

    for _ in range(num_simulations):
        sim_env = copy.deepcopy(env)
        x, m = {t: obs[f"{t}_0"] for t in observed}, masks
        # (step, team, node key, a0, a1) visited in this simulation, for the backup.
        path = []
        done, depth = False, 0
        # Descend while the current node is in every graph (membership checked on N: no defaultdict insert).
        while not done and all(key(x[t]) in N[t] for t in teams):
            actions = opponent_actions(opponent, x, m, teams, opponent_cache)
            for t in teams:
                k = key(x[t])
                p, _ = cache[t][k]
                # Agent 0: prior P(a0); W, N of a0 summed over a1.
                a0 = compute_action(p[0], m[f"{t}_0"], W[t][k].sum(1), N[t][k].sum(1), scaler[t])
                # Agent 1: prior P(a1 | a0); W, N of row a0.
                a1 = compute_action(p[1 + a0], m[f"{t}_1"], W[t][k][a0], N[t][k][a0], scaler[t])
                actions[f"{t}_0"], actions[f"{t}_1"] = a0, a1
                path.append((depth, t, k, a0, a1))
            depth += 1
            # Joint action through the env, then the new builder observations of each team's agent 0.
            env_obs, rewards, terms, truncs, infos = sim_env.step(actions)
            done = any(terms.values()) or any(truncs.values())
            if not done:
                x = {t: build_observation(env_obs[f"{t}_0"], Team[t.upper()], total_food, max_time)
                     for t in observed}
                m = {a: infos[a]["action_mask"] for a in infos}

        # Value v[t] from each team's view, at the last step's node: the game result if over (end_reward_only),
        # else gamma times the network's value of the new node, one step below. One network: blue's value for both
        # trees (red's is -blue's); one network per team: each tree its own network's value.
        sign = {"blue": 1, "red": -1}
        if done:
            v = {t: sign[t] * rewards["blue_0"] for t in teams}
        else:
            # Add the new node to every graph (kept as is if a team already has it).
            values = {t: add(t, x[t], m)[1] for t in teams}
            if isinstance(model, dict):
                v = {t: gamma * values[t] for t in teams}
            else:
                blue = values["blue"] if "blue" in values else -values["red"]
                v = {t: gamma * (sign[t] * blue) for t in teams}
        # Backup: update W with the team's v, discounted by gamma per step above the last, and N.
        for d, t, k, a0, a1 in path:
            W[t][k][a0, a1] += gamma ** (depth - 1 - d) * v[t]
            N[t][k][a0, a1] += 1
            if normalize_q:  # The two Q values PUCT reads here: agent 0's (a0, over a1) and (a0, a1).
                scaler[t].update(W[t][k][a0].sum() / N[t][k][a0].sum(), W[t][k][a0, a1] / N[t][k][a0, a1])

    # Root outputs. pi: root visit counts as a distribution (counts sum to num_simulations).
    # P: network policy after masking. V: network value of the root, blue's view, from the first team's network.
    # actions: joint action; a0 sampled from agent 0's pi, a1 from agent 1's pi given a0; the opponent's (random
    # or the frozen network's policy) for the other team.
    root = {t: obs[f"{t}_0"] for t in observed}
    pi, P, actions = {}, {}, opponent_actions(opponent, root, masks, teams, opponent_cache)
    for t in teams:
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

    # From the first team's network (the trained one when the other team searches with a frozen network); red's
    # value is the negative of blue's.
    t = teams[0]
    V = sign[t] * cache[t][key(obs[f"{t}_0"])][1]
    return pi, P, V, actions
