"""Replays a game saved by record_replay.py or benchmark.py (replays in its config), rendered in a window.

    python replay.py replays/game.json [--frame-time 0.03] [--no-render]

Needs only bilevel_marl_bench (no networks): it steps the env through the recorded joint actions. At the end it
checks the final score and positions against the recording. A replay with its map's layout (random and inspired maps)
is played on that layout; one without, on the preset map it names.
"""

import argparse
import json
import random

from bilevel_marl_bench import make, pacman_ctf
from bilevel_marl_bench._internal.pacman_ctf.layout import Layout
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay")
    parser.add_argument("--frame-time", type=float, default=pacman_ctf.FRAME_TIME, help="seconds per move")
    parser.add_argument("--no-render", action="store_true", help="only check the replay")
    args = parser.parse_args()
    replay = json.load(open(args.replay))
    pacman_ctf.FRAME_TIME = args.frame_time
    settings = {k: v for k, v in replay["env"].items() if k != "name"}
    layout = replay.get("layout")
    if layout:  # Made as a random map's env, then given the layout.
        settings |= {"map_name": "random", "map_size": (len(layout[0]), len(layout))}
    env = make(replay["env"]["name"], render_mode=None if args.no_render else "human", **settings)
    if layout:  # Not "random" from now on: the env would make a new maze at each reset.
        game = env.unwrapped
        game.layout, game.map_name = Layout("recorded", layout), "recorded"
        game._set_zones()
    env = BilevelEnvWrapper(env)
    # The team that moves first is drawn at reset: pick a seed that draws the recorded one.
    start = env.possible_agents.index(replay["first_mover"])
    env.reset(seed=next(s for s in range(1000) if random.Random(s).randint(0, 1) == start))
    assert env.unwrapped.agents[0] == replay["first_mover"], "the wrong team moves first"
    for actions in replay["steps"]:
        env.step(actions)
    state = env.unwrapped.state
    final = {"score": state.get_score(),
             "positions": [list(s.get_position()) if s.configuration else None for s in state.data.agent_states]}
    print(f"{replay['winner']} wins, score {final['score']:+d} (red's view), {len(replay['steps'])} steps; "
          f"blue {replay['players']['blue']}, red {replay['players']['red']}")
    if final != replay["final"]:
        print(f"WARNING: replay ended differently from the recording: {final} vs {replay['final']}")
    env.close()


if __name__ == "__main__":
    main()
