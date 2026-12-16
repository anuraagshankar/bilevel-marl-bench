"""Runs one self-play episode with MCTS and collects the experience."""

from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from bilevel_marl_bench.pacman_ctf import CHANNELS
from model import Net
from observation_builder import Team, build_initial_observation, build_observation
from run_simulations import TEAMS, run_simulations


def run_episode(model, env, num_simulations=800, teams=TEAMS, gamma=1.0, normalize_q=False, opponent=None,
                opponent_search=True, role_noise=0):
    """model: the network (model.Net). env: BilevelEnvWrapper over pacman_ctf with end_reward_only.
    teams: the teams that search with model (see run_simulations); the other team plays random legal actions,
    or, given opponent (a network), plays with it: it searches too, and moves from its search with opponent_search,
    else from its policy.
    Only the teams' agents are in the experience.
    gamma: discount per step. normalize_q: MuZero-style Q rescaling in the search (run_simulations).
    role_noise: share of noise in the teams' priors at the role choice (root_noise in run_simulations).
    Returns the experience: one dict per step (the first is the role choice) with the network input x (one per
    team, keyed by its agent 0) and, keyed by agent, pi and P (searching teams' agents only), mask, and z (the agent's game result:
    +1 win, -1 loss, 0 tie, times gamma^k at the step k steps before the end); and V (network value,
    blue agent 0's view).
    """
    assert env.unwrapped.end_reward_only, "rewards must be the game result: make the env with end_reward_only=True"
    model.eval()
    if opponent is not None:
        opponent.eval()
    max_time = env.unwrapped.max_steps
    obs, infos = env.reset()
    # Food at the start, read from the game state: max over the two sides (some maps are uneven).
    # Only a normalization constant.
    grid = env.unwrapped.observe("red_0")["grid"]
    total_food = max(grid[CHANNELS.index("my_food")].sum(), grid[CHANNELS.index("enemy_food")].sum())

    # Teams that need observations: the opponent's too.
    observed = TEAMS if opponent is not None else teams
    experience = []
    z = {a: 0 for a in env.possible_agents}
    choosing, done = True, False
    while not done:
        # Role step: initial observation; afterwards the env observation carries the roles.
        if choosing:
            x = {f"{t}_0": build_initial_observation(Team[t.upper()]) for t in observed}
        else:
            x = {f"{t}_0": build_observation(obs[f"{t}_0"], Team[t.upper()], total_food, max_time)
                 for t in observed}
        masks = {a: infos[a]["action_mask"] for a in env.agents}
        pi, P, V, actions = run_simulations(model, env, x, masks, total_food, max_time, num_simulations, teams,
                                            gamma, normalize_q, opponent, opponent_search,
                                            role_noise if choosing else 0)
        x = {f"{t}_0": x[f"{t}_0"] for t in teams}  # Training samples: the teams only, one input per team.
        experience.append({"x": x, "mask": masks, "pi": pi, "P": P, "V": V})

        obs, rewards, terms, truncs, infos = env.step(actions)
        for a in rewards:
            z[a] += rewards[a]
        choosing = False
        done = any(terms.values()) or any(truncs.values())

    # Game result back to every step (rewards are already zero-sum, per agent), discounted: the reward comes
    # on the last step, so the step k steps before it gets gamma^k z.
    for i, step in enumerate(experience):
        step["z"] = {a: gamma ** (len(experience) - 1 - i) * r for a, r in z.items()}
    return experience


if __name__ == "__main__":
    max_time = 40  # Sample value for now: 10 rounds.
    env = BilevelEnvWrapper(make("pacman_ctf", map_name="random", end_reward_only=True, max_steps=max_time))
    experience = run_episode(Net(), env, num_simulations=20)
    step = experience[0]
    print("steps:", len(experience), "(first is the role choice)")
    print("x:", {a: v.shape for a, v in step["x"].items()})
    print("pi:", step["pi"], "\nP:", step["P"], "\nV:", step["V"], "\nz:", step["z"])
