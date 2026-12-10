"""Numbers to tell whether the agent learns."""

import numpy as np


def entropy(p):
    p = np.asarray(p, dtype=np.float64)
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def kl(pi, P):
    """KL(pi‖P): how far the network's policy P is from the search's target pi (0 when it fits)."""
    pi, P = np.asarray(pi, dtype=np.float64), np.asarray(P, dtype=np.float64)
    m = pi > 0
    return float((pi[m] * np.log(pi[m] / np.maximum(P[m], 1e-12))).sum())


def episode_stats(experience, env):
    """Result, length, search and network entropies, value vs result. From the view of the first searching team
    (blue in self-play)."""
    agents0 = [a for a in experience[0]["pi"] if a.endswith("_0")]
    team = agents0[0].rsplit("_", 1)[0]
    sign = 1 if team == "blue" else -1  # V and the game's score are from blue's and red's view.
    z = int(experience[-1]["z"][f"{team}_0"])  # The last step's z is undiscounted.
    V = sign * np.array([s["V"] for s in experience])
    return {
        "team": team, "z": z, "score": -sign * env.unwrapped.state.get_score(), "steps": len(experience),
        "H_pi": np.mean([entropy(s["pi"][a]) for s in experience for a in agents0]),  # Search policy.
        "H_P": np.mean([entropy(s["P"][a]) for s in experience for a in agents0]),  # Network policy.
        "KL": np.mean([kl(s["pi"][a], s["P"][a]) for s in experience for a in agents0]),  # Policy fit.
        "V_abs": float(np.abs(V).mean()),
        "V_z": float((V * z).mean()),  # > 0 when the value head predicts the result (0 on draws).
    }
