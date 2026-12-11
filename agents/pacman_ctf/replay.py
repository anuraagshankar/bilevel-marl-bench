"""Replays a game saved by record_replay.py, rendered in a window.

    python replay.py replays/game.json [--frame-time 0.03] [--no-render]

Needs only bilevel_marl_bench (no networks): it steps the env through the recorded joint actions. At the end it
checks the final score and positions against the recording.
"""

import argparse
import json
import random

from bilevel_marl_bench import make, pacman_ctf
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
    env = BilevelEnvWrapper(make(replay["env"]["name"], render_mode=None if args.no_render else "human", **settings))
    env.reset()
    for i, actions in enumerate(replay["steps"]):
        if i == 0:
            random.seed(replay["seed"])  # Who moves first is drawn at the role step, seeded as when recorded.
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
