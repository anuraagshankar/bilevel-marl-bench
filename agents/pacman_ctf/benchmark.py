"""Evaluates a contest team against other contest teams on the original Pacman contest's engine: agents move one at a
time, see enemies only nearby, and lose if they crash or, with time_limits, take too long.
Settings: benchmark_config.yaml, or the config file given.

    pip install -e ".[pacman-contest]"    # Once, from the repo's root.
    python benchmark.py
    python benchmark.py benchmark_ppo_config.yaml

Prints win/draw/loss and the mean score margin, per opponent and side.
"""

import contextlib
import io
import multiprocessing as mp
import random
import sys
from pathlib import Path

import contest
import numpy as np
from contest.capture import CaptureRules, load_agents
from contest.layout import Layout
from contest.text_display import NullGraphics

from bilevel_marl_bench.pacman_ctf import _random_layout
from utils import load_yaml

FOLDER = Path(__file__).parent
MAX_STEPS = 1200  # Moves over the 4 agents, as in the contest.
sys.path.append(contest.__path__[0])  # Teams may also import the contest's modules by their bare names.


def play(task):
    """One game. Returns a dict: the opponent, our side, the map size and seed, our score margin, the moves played (over
    the 4 agents), whether we moved first and, if a team crashed or ran out of time, its output."""
    config, opponent, side, size, seed = task
    layout = Layout("random", _random_layout(seed, size).layout_text)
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
    return {"opponent": opponent, "side": side, "size": list(size), "seed": seed,
            "margin": score if side == "red" else -score, "moves": len(game.move_history),
            "we_first": (game.starting_index % 2 == 0) == (side == "red"), "error": error}  # Red: even indices.


def main():
    config = load_yaml(sys.argv[1] if len(sys.argv) > 1 else FOLDER / "benchmark_config.yaml")
    sizes = config["map_sizes"]
    tasks = [(config, opponent, side, size, 1000 * i + game) for opponent in config["opponents"]
             for side in ("red", "blue") for i, size in enumerate(sizes) for game in range(config["games"])]
    results = []
    # A new process per game: teams may keep data of the last game in their modules.
    with mp.get_context("spawn").Pool(config["workers"], maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(play, tasks):
            results.append((r["opponent"], r["side"], r["margin"]))
            if r["error"] is not None:
                print(f"{'our team' if r['margin'] < 0 else r['opponent']} crashed or ran out of time:\n{r['error']}",
                      file=sys.stderr)
    print(f"{config['agent']} {config['agent_options']}")
    for opponent in config["opponents"]:
        for sides in (("red",), ("blue",), ("red", "blue")):
            m = np.array([m for o, s, m in results if o == opponent and s in sides])
            print(f"vs {opponent} as {' and '.join(sides)}: win {np.mean(m > 0):.0%}, draw {np.mean(m == 0):.0%}, "
                  f"loss {np.mean(m < 0):.0%}, mean margin {m.mean():+.2f} over {len(m)} games")


if __name__ == "__main__":
    main()
