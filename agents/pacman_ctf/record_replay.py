"""Plays one game between two checkpoints and saves it as a replay file (JSON) for replay.py.

    python record_replay.py --blue <ckpt> --red <ckpt> [--blue-simulations 400] [--seed 0] --out replays/game.json

Blue searches with --blue-simulations (0: its network policy alone); red plays its network policy alone (sampled, no
search), as in training. Map, max steps, discount and Q rescaling come from the config (MCTS_CONFIG or
mcts_config.yaml).

The game's only randomness that changes what happens is which team moves first, drawn by the global random module
at the role step; the replay seeds it the same way there, so the recorded joint actions reproduce the game.
"""

import argparse
import contextlib
import io
import json
import random
from pathlib import Path

import numpy as np

from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from bilevel_marl_bench.pacman_ctf import CHANNELS
from observation_builder import Team, build_initial_observation, build_observation
from run_simulations import TEAMS, evaluate, opponent_actions, run_simulations, sample
from train import CONFIG, load_frozen


def snapshot(env):
    """Final state for checking a replay: score and agent positions."""
    state = env.unwrapped.state
    return {"score": state.get_score(),
            "positions": [list(s.get_position()) if s.configuration else None for s in state.data.agent_states]}


def record(blue, red, blue_simulations, seed):
    game, search = CONFIG["game"], CONFIG["search"]
    random.seed(seed)
    np.random.seed(seed)
    env = BilevelEnvWrapper(make("pacman_ctf", map_name=game["maps"][0], end_reward_only=True,
                                 max_steps=game["max_steps"]))
    obs, infos = env.reset()
    grid = env.unwrapped.observe("red_0")["grid"]
    total_food = max(grid[CHANNELS.index("my_food")].sum(), grid[CHANNELS.index("enemy_food")].sum())
    blue_net, red_net = load_frozen(blue), load_frozen(red, "cpu")
    steps, choosing, done = [], True, False
    while not done:
        x = {t: build_initial_observation(Team[t.upper()]) if choosing
             else build_observation(obs[f"{t}_0"], Team[t.upper()], total_food, game["max_steps"]) for t in TEAMS}
        masks = {a: infos[a]["action_mask"] for a in env.agents}
        if blue_simulations:
            _, _, _, actions = run_simulations(blue_net, env, {f"{t}_0": x[t] for t in TEAMS}, masks, total_food,
                                               game["max_steps"], blue_simulations, ("blue",), search["gamma"],
                                               search["normalize_q"], red_net)
        else:
            P, _ = evaluate(blue_net, x["blue"], masks["blue_0"], masks["blue_1"])
            actions = opponent_actions(red_net, x, masks, ("blue",))
            actions["blue_0"] = a0 = sample(P[0])
            actions["blue_1"] = sample(P[1 + a0])
        steps.append({a: int(actions[a]) for a in env.possible_agents})
        if choosing:
            random.seed(seed)  # Fixes who moves first (drawn at the role step); replay.py does the same.
        with contextlib.redirect_stdout(io.StringIO()):  # The game prints a line when it ends.
            obs, _, terms, truncs, infos = env.step(actions)
        if choosing:
            first_mover = env.unwrapped.agents[0]
        choosing = False
        done = any(terms.values()) or any(truncs.values())
    score = env.unwrapped.state.get_score()  # Positive: red ahead.
    return {
        "env": {"name": "pacman_ctf", "map_name": game["maps"][0], "max_steps": game["max_steps"],
                "end_reward_only": True},
        "seed": seed,
        "players": {"blue": {"checkpoint": blue, "simulations": blue_simulations},
                    "red": {"checkpoint": red, "simulations": 0}},
        "winner": "red" if score > 0 else "blue" if score < 0 else "tie",
        "first_mover": first_mover,
        "final": snapshot(env),
        "steps": steps,  # Joint actions, one dict per step; the first step picks roles (indices into role_names).
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blue", required=True)
    parser.add_argument("--red", required=True)
    parser.add_argument("--blue-simulations", type=int, default=400, help="0: blue's network policy alone")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    replay = record(args.blue, args.red, args.blue_simulations, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(replay))
    print(f"{args.out}: {replay['winner']} wins, score {replay['final']['score']:+d} (red's view), "
          f"{len(replay['steps'])} steps")


if __name__ == "__main__":
    main()
