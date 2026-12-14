"""MCTS simulations from the current state."""

import copy
from collections import defaultdict

import numpy as np
import torch

from model import ACTIONS
from observation_builder import Team, build_observation
from utils import MinMaxScaler

TEAMS = ("blue", "red")
C_PUCT = 1.25


def key(x):
    """Hashable key of a builder observation (agent 0's, from build_observation)."""
    return x.tobytes()


def evaluate(model, x0, m0, m1):
    """One pass for the team's two agents.
    x0: the team's builder observation (agent 0's). m0, m1: action masks of agent 0 and agent 1.
    Returns P (2, 5): row 0 = P(a0), row 1 = P(a1); and the team's value.
    """
    device = next(model.parameters()).device
    with torch.no_grad():
        logits, values = model(torch.as_tensor(x0[None], device=device),
                               torch.as_tensor(np.stack([m0, m1])[None], device=device))
    return torch.softmax(logits, -1)[0].cpu().numpy(), values[0].item()


def compute_action(p, mask, w, n, scaler, c=C_PUCT):
    """PUCT action: argmax over valid actions of Q + U.
    p: prior over the actions. mask: 1 for valid actions.
    w, n: W and N of the actions at the node. scaler: the team's MinMaxScaler.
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
    """An action sampled from p (normalized in float64: float32 sums can be off for np.random.choice)."""
    p = np.asarray(p, dtype=np.float64)
    return int(np.random.choice(len(p), p=p / p.sum()))


def run_simulations(model, env, obs, masks, total_food, max_time, num_simulations=800, teams=TEAMS, gamma=1.0,
                    normalize_q=False, opponent=None, opponent_search=True):
    """model: the network (model.Net). env: a copy of the environment at the current state.
    obs: current builder (transformed) observations from build_observation (or build_initial_observation
    at the role step), not the env's, keyed by agent; only agent 0 of teams (and of the other team, given
    opponent) are needed.
    masks: current action masks, keyed by agent. total_food, max_time: as in build_observation.
    num_simulations: number of simulations to run.
    teams: the teams that search with model. Without opponent, the other team plays uniformly random legal
    actions, in the simulations and in the returned joint action; the network never sees its observations.
    opponent: a network for the other team (teams: one team). With opponent_search, the other team searches too,
    in the same simulations, with its own graph and this network; without, it samples its actions from this
    network's policy.
    gamma: discount per step (joint move): a value or reward d steps below a node counts gamma^d there.
    normalize_q: rescale Q to [0, 1] in PUCT by the smallest and largest Q in the team's tree (MinMaxScaler).
    Returns pi, P (teams' agents only), V and the joint action.
    """
    # Network per searching team.
    others = tuple(t for t in TEAMS if t not in teams)
    models = {t: model for t in teams}
    if opponent is not None:
        assert len(teams) == 1, "with an opponent network, teams is the one team that uses model"
        if opponent_search:
            models |= {t: opponent for t in others}
    searching = tuple(models)
    # Teams whose observations are built: the other team's too, given opponent.
    observed = TEAMS if opponent is not None else teams
    # Opponent's policy per node (without opponent_search).
    policy = {}

    def other_actions(x, m):
        """Actions of the teams that do not search: sampled from opponent's policy, else uniformly random."""
        actions = random_actions(m, searching)
        if opponent is not None and not opponent_search:
            for t in others:
                k = key(x[t])
                if k not in policy:
                    policy[k] = evaluate(opponent, x[t], m[f"{t}_0"], m[f"{t}_1"])[0]
                actions[f"{t}_0"] = sample(policy[k][0])
                actions[f"{t}_1"] = sample(policy[k][1])
        return actions
    # One graph per team; a node is the team's agent 0 builder observation.
    # W, N keyed by key(observation): a 5 x 5 array over joint actions (a0, a1); missing nodes are all 0.
    W = {t: defaultdict(lambda: np.zeros((ACTIONS, ACTIONS))) for t in searching}
    N = {t: defaultdict(lambda: np.zeros((ACTIONS, ACTIONS))) for t in searching}
    # Cache per node: (P, value) from evaluate, computed once when the node is added.
    cache = {t: {} for t in searching}
    # Per team; only updated with normalize_q, otherwise it leaves Q unchanged.
    scaler = {t: MinMaxScaler() for t in searching}

    def add(t, x0, m):
        """Adds a team's node (if new) and returns its cached (P, value)."""
        k = key(x0)
        if k not in N[t]:
            W[t][k], N[t][k] = np.zeros((ACTIONS, ACTIONS)), np.zeros((ACTIONS, ACTIONS))
            cache[t][k] = evaluate(models[t], x0, m[f"{t}_0"], m[f"{t}_1"])
        return cache[t][k]

    # The root starts in every searching team's graph.
    for t in searching:
        add(t, obs[f"{t}_0"], masks)

    for _ in range(num_simulations):
        sim_env = copy.deepcopy(env)
        x, m = {t: obs[f"{t}_0"] for t in observed}, masks
        # (step, team, node key, a0, a1) visited in this simulation, for the backup.
        path = []
        done, depth = False, 0
        # Descend while the current node is in every graph (membership checked on N: no defaultdict insert).
        while not done and all(key(x[t]) in N[t] for t in searching):
            actions = other_actions(x, m)
            for t in searching:
                k = key(x[t])
                p, _ = cache[t][k]
                # Flat over the 25 joint actions: prior P(a0) P(a1), valid if both actions are.
                j = compute_action(np.outer(p[0], p[1]).ravel(), np.outer(m[f"{t}_0"], m[f"{t}_1"]).ravel(),
                                   W[t][k].ravel(), N[t][k].ravel(), scaler[t])
                a0, a1 = divmod(j, ACTIONS)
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

        # Value v[t] from team t's view, at the last step's node: the game result if over (end_reward_only),
        # else gamma times its network's value of the new node, one step below.
        if done:
            v = {t: rewards[f"{t}_0"] for t in searching}
        else:
            # Add the new node to every graph (kept as is if a team already has it).
            v = {t: gamma * add(t, x[t], m)[1] for t in searching}
        # Backup: update W with the team's v, discounted by gamma per step above the last, and N.
        for d, t, k, a0, a1 in path:
            W[t][k][a0, a1] += gamma ** (depth - 1 - d) * v[t]
            N[t][k][a0, a1] += 1
            if normalize_q:  # The Q value PUCT reads here: (a0, a1)'s.
                scaler[t].update(W[t][k][a0, a1] / N[t][k][a0, a1])

    # Root outputs. pi: root visit counts as a distribution (counts sum to num_simulations).
    # P: network policy after masking. V: network value of the root, blue's view.
    # actions: joint action sampled from the joint visit counts; random for the other team, or from the
    # opponent's search or policy.
    pi, P, actions = {}, {}, other_actions({t: obs[f"{t}_0"] for t in observed}, masks)
    for t in searching:
        k = key(obs[f"{t}_0"])
        n, (p, _) = N[t][k], cache[t][k]
        # Per agent: its visits, summed over the other agent's actions.
        pi[f"{t}_0"], pi[f"{t}_1"] = n.sum(1) / n.sum(), n.sum(0) / n.sum()
        a0, a1 = divmod(sample(n.ravel()), ACTIONS)
        actions[f"{t}_0"], actions[f"{t}_1"] = a0, a1
        P[f"{t}_0"], P[f"{t}_1"] = p[0], p[1]

    # Outputs of the teams that use model only.
    pi = {a: p for a, p in pi.items() if a.rsplit("_", 1)[0] in teams}
    P = {a: p for a, p in P.items() if a.rsplit("_", 1)[0] in teams}
    # For consistency, value is taken as value of blue; red is assumed to be negative of it. If blue is not being trained on, need to take value from red instead
    V = cache["blue"][key(obs["blue_0"])][1] if "blue" in teams else -cache["red"][key(obs["red_0"])][1]
    return pi, P, V, actions
