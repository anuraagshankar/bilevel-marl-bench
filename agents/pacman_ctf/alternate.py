"""Alternating training: one team searches and learns against the other team frozen (searching with its frozen
network, or with --no-opponent-search its network policy alone; never trained), then the roles swap. Each team has its own network; a phase starts the training team from
its latest weights and freezes the other team at its latest weights. Each phase is a train.py run with a generated
config (the other settings from mcts_config.yaml), in one folder for the whole alternation.

    python alternate.py checkpoints/<run>/<weights>.pt [--phases 6] [--first blue] [--games 160]
        [--window 30] [--win 0.7] [--after 150] [--floor 0.5] [--max-episodes 300]

A phase ends (train.py's training.stop) once the training team wins `win` of its last `window` training games (with
search, against the frozen team); or past `after` episodes once it wins at least `floor`; or at `max-episodes`.

After each phase, the trained network plays (network policy alone) the frozen one and random moves; results go to
alternate.log in the folder.
"""

import argparse
import copy
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from utils import file_logger, load_yaml

HERE = Path(__file__).parent


def evaluate(phase_config, checkpoint, games, opponent=None):
    """evaluate.py on checkpoint (its run's config: the phase's team), against opponent or random. Returns its lines."""
    cmd = [sys.executable, "evaluate.py", str(checkpoint), "--games", str(games)]
    if opponent:
        cmd += ["--opponent", str(HERE / opponent)]
    out = subprocess.run(cmd, cwd=HERE, env=os.environ | {"MCTS_CONFIG": str(phase_config)}, capture_output=True,
                         text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("start", help="starting weights of both teams, relative to this folder")
    parser.add_argument("--phases", type=int, default=6)
    parser.add_argument("--window", type=int, default=30, help="episodes in the rolling win rate")
    parser.add_argument("--win", type=float, default=0.7, help="end the phase once the win rate reaches this")
    parser.add_argument("--after", type=int, default=150, help="past this many episodes, end the phase once...")
    parser.add_argument("--floor", type=float, default=0.5, help="...the win rate is at least this")
    parser.add_argument("--max-episodes", type=int, default=300, help="hard cap per phase")
    parser.add_argument("--first", choices=["blue", "red"], default="blue", help="team trained in phase 1")
    parser.add_argument("--games", type=int, default=160, help="evaluation games after each phase")
    parser.add_argument("--no-opponent-search", action="store_true", help="the frozen team plays its policy alone")
    args = parser.parse_args()

    base = load_yaml(HERE / "mcts_config.yaml")
    root = HERE / base["checkpoints"]["dir"] / f"{time.strftime('%Y-%m-%d-%H-%M-%S')}-alternating"
    root.mkdir(parents=True)
    log = file_logger("alternate", root / "alternate.log", "%(asctime)s  %(message)s")
    stop = {"window": args.window, "win": args.win, "after": args.after, "floor": args.floor}
    log.info(f"start {args.start}, {args.phases} phases, {args.first} first; stop {stop}, at most "
             f"{args.max_episodes} episodes")
    weights = {"blue": args.start, "red": args.start}  # Latest weights per team, relative to this folder.
    team = args.first
    for phase in range(1, args.phases + 1):
        other = "red" if team == "blue" else "blue"
        config = copy.deepcopy(base)
        config["search"].update(teams=[team], opponent=weights[other], opponent_search=not args.no_opponent_search)
        config["training"].update(episodes=args.max_episodes, init=weights[team], stop=stop)
        config["checkpoints"]["dir"] = str(root.relative_to(HERE))
        path = root / f"phase_{phase}_{team}.yaml"
        with open(path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        log.info(f"phase {phase}: {team} trains from {weights[team]}, {other} frozen at {weights[other]}")

        before = set(root.iterdir())
        with open(root / f"stdout_phase_{phase}_{team}.log", "w") as out:
            subprocess.run([sys.executable, "train.py"], cwd=HERE, env=os.environ | {"MCTS_CONFIG": str(path)},
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        (run,) = [p for p in set(root.iterdir()) - before if p.is_dir()]
        run = run.rename(root / f"phase_{phase}_{team}")
        weights[team] = str((run / "final.pt").relative_to(HERE))
        ends = [line for line in (run / "train.log").read_text().splitlines()
                if "early stop" in line or "time budget" in line]
        log.info(f"phase {phase} ended: {ends[-1].split('  ', 1)[1] if ends else 'hard cap'}")

        for line in evaluate(path, run / "final.pt", args.games, weights[other]):
            log.info(f"phase {phase} eval: {line}")
        for line in evaluate(path, run / "final.pt", args.games // 2):
            log.info(f"phase {phase} eval: {line}")
        team = other
    log.info(f"done; latest weights {weights}")


if __name__ == "__main__":
    main()
