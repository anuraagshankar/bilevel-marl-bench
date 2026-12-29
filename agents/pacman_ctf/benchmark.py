"""Evaluates a contest team against other contest teams on the original Pacman contest's engine: agents move one at a
time, see enemies only nearby, and lose if they crash or, with time_limits, take too long.
Settings: benchmark_config.yaml, or the config file given.

    pip install -e ".[pacman-contest]"    # Once, from the repo's root.
    python benchmark.py
    python benchmark.py benchmark_ppo_config.yaml

Prints win/draw/loss and the mean score margin, per opponent, map kind and side.
"""

import contextlib
import io
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

import contest
import numpy as np
from contest.capture import CaptureRules, load_agents
from contest.layout import Layout
from contest.text_display import NullGraphics

from bilevel_marl_bench.pacman_ctf import ACTIONS, ROLES, _random_layout
from maps import inspired_layout
from utils import load_yaml

FOLDER = Path(__file__).parent
MAX_STEPS = 1200  # Moves over the 4 agents, as in the contest.
LAYOUTS = {"random": _random_layout, "inspired": inspired_layout}  # Map kinds: (seed, size) -> a new map.
NAMES = ["red_0", "blue_0", "red_1", "blue_1"]  # The env's agents, by contest index: red's are even.
sys.path.append(contest.__path__[0])  # Teams may also import the contest's modules by their bare names.


def play(task):
    """One game on a new map of a kind in LAYOUTS. Returns a dict: the opponent, our side, the map size, kind and seed,
    our score margin, the moves played (over the 4 agents), whether we moved first and, if a team crashed or ran out of
    time, its output. With replays in config (a folder), the game is also saved there, for replay.py."""
    config, opponent, side, size, seed, kind = task
    layout = Layout(kind, LAYOUTS[kind](seed, size).layout_text)
    random.seed(seed)
    np.random.seed(seed)
    ours = (str(FOLDER / config["agent"]), config["agent_options"])
    theirs = (str(FOLDER / "opponents" / opponent / "my_team.py"), {})
    with contextlib.redirect_stdout(io.StringIO()):
        red = load_agents(True, *(ours if side == "red" else theirs))
        blue = load_agents(False, *(ours if side == "blue" else theirs))
        agents = [red[0], blue[0], red[1], blue[1]]
        game = CaptureRules(quiet=True).new_game(layout, agents, NullGraphics(), MAX_STEPS, mute_agents=True,
                                                 catch_exceptions=True)
        if not config["time_limits"]:
            for limit in ("get_move_warning_time", "get_move_timeout", "get_max_total_time"):
                setattr(game.rules, limit, lambda: 3600)
        game.run()
    score = game.state.data.score  # Positive: red ahead. A team that crashed or ran out of time loses by 1.
    error = "".join(o.getvalue()[-2000:] for o in game.agent_output) if game.agent_crashed else None
    result = {"opponent": opponent, "side": side, "size": list(size), "map": kind, "seed": seed,
              "margin": score if side == "red" else -score, "moves": len(game.move_history),
              "we_first": (game.starting_index % 2 == 0) == (side == "red"), "error": error}  # Red: even indices.
    if config.get("replays"):
        folder = FOLDER / config["replays"]
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"vs_{opponent}_{side}_{size[0]}x{size[1]}_{kind}_{seed}.json", "w") as f:
            json.dump(replay(game, agents, layout, config, result), f)
    return result


def replay(game, agents, layout, config, result):
    """The game as replay.py reads it: the env's settings, the map, and the joint actions of each round from the first
    mover's, after the role choice: our team's roles if it is a train_ppo.py network (contest_agent_ppo.py), else
    free."""
    side, other = result["side"], "blue" if result["side"] == "red" else "red"
    team = getattr(agents[NAMES.index(f"{side}_0")], "team", None)
    chosen = team.game._roles if hasattr(team, "game") else {}  # The roles in its copy of the env.
    roles = {a: ROLES.index(chosen[a]) if a.startswith(side) and a in chosen else 0 for a in NAMES}
    moves = [(NAMES[i], ACTIONS.index(a)) for i, a in game.move_history]
    steps = [roles] + [dict(moves[k:k + 4]) for k in range(0, len(moves), 4)]
    # A game that ends mid-round gets Stop for the rest of the round, which the env ignores once the game is over.
    steps[-1] = {a: steps[-1].get(a, ACTIONS.index("Stop")) for a in NAMES}
    score, ours = game.state.data.score, {"agent": config["agent"], **config["agent_options"]}
    return {"env": {"name": "pacman_ctf", "map_name": result["map"], "max_steps": MAX_STEPS, "end_reward_only": True},
            "layout": layout.layout_text, "seed": result["seed"],
            "players": {side: ours, other: {"team": result["opponent"]}},
            "winner": "red" if score > 0 else "blue" if score < 0 else "nobody",
            "first_mover": NAMES[game.move_history[0][0]],
            "final": {"score": score, "positions": [list(s.get_position()) if s.configuration else None
                                                    for s in game.state.data.agent_states]},
            "steps": steps}


def main():
    config = load_yaml(sys.argv[1] if len(sys.argv) > 1 else FOLDER / "benchmark_config.yaml")
    sizes = config["map_sizes"]
    tasks = [(config, opponent, side, size, 1000 * i + game, kind) for opponent in config["opponents"]
             for side in ("red", "blue") for kind in config["maps"] for i, size in enumerate(sizes)
             for game in range(config["games"])]
    results = []
    # A new process per game: teams may keep data of the last game in their modules.
    with mp.get_context("spawn").Pool(config["workers"], maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(play, tasks):
            results.append((r["opponent"], r["map"], r["side"], r["margin"]))
            if r["error"] is not None:
                print(f"{'our team' if r['margin'] < 0 else r['opponent']} crashed or ran out of time:\n{r['error']}",
                      file=sys.stderr)
    print(f"{config['agent']} {config['agent_options']}")
    for opponent in config["opponents"]:
        for kind in config["maps"]:
            for sides in (("red",), ("blue",), ("red", "blue")):
                m = np.array([m for o, k, s, m in results if o == opponent and k == kind and s in sides])
                print(f"vs {opponent} on {kind} maps as {' and '.join(sides)}: win {np.mean(m > 0):.0%}, "
                      f"draw {np.mean(m == 0):.0%}, loss {np.mean(m < 0):.0%}, mean margin {m.mean():+.2f} "
                      f"over {len(m)} games")


if __name__ == "__main__":
    main()
