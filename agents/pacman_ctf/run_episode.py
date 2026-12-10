"""Runs one self-play episode with MCTS and collects the experience."""

from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from bilevel_marl_bench.pacman_ctf import CHANNELS
from model import Net
from observation_builder import Team, build_initial_observation, build_observation, with_prev_action
from run_simulations import TEAMS, run_simulations


def run_episode(model, env, num_simulations=800, teams=TEAMS, gamma=1.0, normalize_q=False, opponent=None,
                opponent_search=False):
    """model: the network (model.Net). env: BilevelEnvWrapper over pacman_ctf with end_reward_only.
    teams: the teams that search (see run_simulations); the other team plays random legal actions.
    gamma: discount per step. normalize_q: MuZero-style Q rescaling in the search (run_simulations).
    opponent: None, or a frozen network that plays the other team with its policy alone (run_simulations); with
    opponent_search, it searches too (its own tree, priors and values), in the same simulations. Either way only
    teams' steps are in the experience.
    Returns the experience: one dict per step (the first is the role choice) with, keyed by agent,
    the network input x, pi and P (searching teams' agents only), mask, and z (the agent's game result:
    +1 win, -1 loss, 0 tie, times gamma^k at the step k steps before the end); and V (network value,
    blue agent 0's view).
    """
    assert env.unwrapped.end_reward_only, "rewards must be the game result: make the env with end_reward_only=True"
    model.eval()
    max_time = env.unwrapped.max_steps
    obs, infos = env.reset()
    # Food at the start, read from the game state: max over the two sides (some maps are uneven).
    # Only a normalization constant.
    grid = env.unwrapped.observe("red_0")["grid"]
    total_food = max(grid[CHANNELS.index("my_food")].sum(), grid[CHANNELS.index("enemy_food")].sum())

    experience = []
    z = {a: 0 for a in env.possible_agents}
    # The opponent network's team, whose observations it needs (never trained on, so not in the experience).
    others = tuple(t for t in TEAMS if t not in teams) if opponent is not None else ()
    if others and opponent_search:  # Both teams search, each with its network; the trained team first (V's).
        search = dict(model=({t: model for t in teams} | {t: opponent for t in others}), teams=teams + others,
                      opponent=None)
    else:
        search = dict(model=model, teams=teams, opponent=opponent)
    choosing, done = True, False
    while not done:
        # Role step: initial observation; afterwards the env observation carries the roles.
        if choosing:
            builder = lambda t: build_initial_observation(Team[t.upper()])
        else:
            builder = lambda t: build_observation(obs[f"{t}_0"], Team[t.upper()], total_food, max_time)
        x = {f"{t}_0": builder(t) for t in teams}
        masks = {a: infos[a]["action_mask"] for a in env.agents}
        pi, P, V, actions = run_simulations(search["model"], env, x | {f"{t}_0": builder(t) for t in others}, masks,
                                            total_food, max_time, num_simulations, search["teams"], gamma,
                                            normalize_q, search["opponent"])
        # Only the trained teams' targets (the searching opponent's are dropped).
        pi = {a: p for a, p in pi.items() if a.rsplit("_", 1)[0] in teams}
        P = {a: p for a, p in P.items() if a.rsplit("_", 1)[0] in teams}
        # Agent 1's input: agent 0's observation with the previous action channels set to the played a0.
        for t in teams:
            x[f"{t}_1"] = with_prev_action(x[f"{t}_0"], actions[f"{t}_0"])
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
