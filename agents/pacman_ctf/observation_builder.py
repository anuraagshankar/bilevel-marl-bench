"""Builds the network input from the env's observations."""

from enum import IntEnum

import numpy as np

from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from bilevel_marl_bench.pacman_ctf import CHANNELS, ROLES, SCARED_TIME
from model import ACTIONS, CHANNELS as NUM_CHANNELS, HEIGHT, WIDTH


class Team(IntEnum):
    BLUE = 0
    RED = 1


def plane(value):
    """A HEIGHT x WIDTH grid filled with value."""
    return np.full((HEIGHT, WIDTH), value, dtype=np.float32)


def pad(grid, value=0):
    """Places the map at the top left of a HEIGHT x WIDTH grid filled with value."""
    out = plane(value)
    out[:grid.shape[0], :grid.shape[1]] = grid
    return out


def build_initial_observation(team):
    """Before the role choice: every channel all team color."""
    return np.full((NUM_CHANNELS, HEIGHT, WIDTH), team, dtype=np.float32)


def build_observation(obs, team, total_food, max_time, prev_action=None):
    """obs: the env's observation of the team's agent 0. team: Team.
    total_food: food on each side at the start of the game. max_time: the env's max_steps.
    prev_action: agent 0's action index when building for agent 1, None for agent 0.
    Returns (channels, HEIGHT, WIDTH).
    """
    g = dict(zip(CHANNELS, obs["grid"]))
    v = obs["vector"]
    channels = [
        # 1. Team color: all 0 if blue, all 1 if red.
        plane(team),
        # 2. Walls; padded cells are walls.
        pad(g["walls"], 1),
        # 3. Food my team tries to eat.
        pad(g["enemy_food"]),
        # 4. Food opponents try to eat.
        pad(g["my_food"]),
        # 5. Capsules we try to eat.
        pad(g["enemy_capsules"]),
        # 6. Capsules they try to eat.
        pad(g["my_capsules"]),
        # 7. Agent 0 position.
        pad(g["self"]),
        # 8. Agent 1 position.
        pad(g["teammates"]),
        # 9. Enemy positions if visible, else 0.
        pad(g["enemies"]),
        # 10. Score: my team's score / F (vector[0] is already from my team's view).
        plane(v[0] / total_food),
        # 11. Time left: timeleft / max time (vector[1]).
        plane(v[1] / max_time),
        # 12-15: 4 channels each, ordered agent 0, agent 1, opponent 1, opponent 2.
        # 12. is_pacman (vector[6:10]).
        *[plane(x) for x in v[6:10]],
        # 13. Scared timer / SCARED_TIME (vector[10:14]).
        *[plane(x / SCARED_TIME) for x in v[10:14]],
        # 14. Num carrying / F (vector[14:18]).
        *[plane(x / total_food) for x in v[14:18]],
        # 15. Num returned / F (vector[18:22]).
        *[plane(x / total_food) for x in v[18:22]],
        # 16. Role one-hot (vector[22:32]): 5 channels for agent 0, 5 for agent 1.
        *[plane(x) for x in v[22:22 + 2 * len(ROLES)]],
        # 17. Play area: 1 inside the map, 0 in padding.
        pad(np.ones_like(g["walls"])),
        # 18. Previous agent's action one-hot: all 0 for agent 0.
        *[plane(prev_action == i) for i in range(ACTIONS)],
    ]
    return np.stack(channels)


def with_prev_action(x, action):
    """Agent 1's input: agent 0's observation x with the previous action channels set to action's one-hot."""
    x = x.copy()
    x[-ACTIONS:] = 0  # Needed for the initial observation, where every channel is the team color.
    x[-ACTIONS + action] = 1
    return x


if __name__ == "__main__":
    max_time = 100  # Sample value for now.
    env = BilevelEnvWrapper(make("pacman_ctf", map_name="random", end_reward_only=True, max_steps=max_time))
    obs, infos = env.reset(seed=0)
    teams = {"red": Team.RED, "blue": Team.BLUE}
    sample = lambda mask: int(np.random.choice(np.flatnonzero(mask)))

    # Role choice: each agent samples a role from the initial observation; the env obs carries the roles after.
    x = {t: build_initial_observation(team) for t, team in teams.items()}
    choice = {a: sample(infos[a]["action_mask"]) for a in env.agents}
    roles = {t: (choice[f"{t}_0"], choice[f"{t}_1"]) for t in teams}
    obs, _, _, _, infos = env.step(choice)
    # Max over the two sides (some maps are uneven).
    grid = obs["red_0"]["grid"]
    total_food = max(grid[CHANNELS.index("my_food")].sum(), grid[CHANNELS.index("enemy_food")].sum())
    print("roles:", {t: [ROLES[r] for r in rs] for t, rs in roles.items()}, "F:", total_food)

    for step in range(2):
        actions = {}
        for t, team in teams.items():
            # Agent 0, then agent 1 given agent 0's action.
            x0 = build_observation(obs[f"{t}_0"], team, total_food, max_time)
            actions[f"{t}_0"] = sample(infos[f"{t}_0"]["action_mask"])
            x1 = build_observation(obs[f"{t}_0"], team, total_food, max_time, actions[f"{t}_0"])
            actions[f"{t}_1"] = sample(infos[f"{t}_1"]["action_mask"])
        obs, _, _, _, infos = env.step(actions)
        print(f"step {step}: inputs {x0.shape}, actions {actions}")
