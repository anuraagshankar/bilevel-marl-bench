"""Alternating training: one team searches and learns against the other team frozen (searching with its frozen
network, or with --no-opponent-search its network policy alone; never trained), then the roles swap. Each team has its
own network; a phase starts the training team from its latest weights and freezes the other team at its latest weights,
or with --pool-every at a pool of its last phase's snapshots (one drawn per episode). Each phase is a train.py run
with a generated config (the other settings from mcts_config.yaml), in one folder for the whole alternation.

    python alternate.py checkpoints/<run>/<weights>.pt [--phases 6] [--first blue] [--games 160]
        [--window 30] [--win 0.7] [--after 150] [--floor 0.5] [--max-episodes 300]
    python alternate.py random --phases 3 --budget 150 --pool-every 25 --crossplay 80

start: both teams' starting weights, or random: one new network (--seed) for both, saved as init.pt in the folder.

A phase ends (train.py's training.stop) once the training team wins `win` of its last `window` training games (with
search, against the frozen team); or past `after` episodes once it wins at least `floor`; or at `max-episodes`. With
--budget, every phase runs exactly that many episodes instead.

After each phase, the trained network plays (network policy alone) the frozen one (unless a pool) and random moves;
with --crossplay, every blue snapshot so far plays every red one (crossplay.py; the start weights included). Results
go to alternate.log in the folder.
"""

import argparse
import copy
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

from model import Net
from utils import file_logger, load_yaml, save

HERE = Path(__file__).parent


def rel(path):
    """path relative to this folder, as the configs take it."""
    return os.path.relpath(path, HERE)


def evaluate(phase_config, checkpoint, games, opponent=None):
    """evaluate.py on checkpoint (its run's config: the phase's team), against opponent or random. Returns its lines."""
    cmd = [sys.executable, "evaluate.py", str(checkpoint), "--games", str(games)]
    if opponent:
        cmd += ["--opponent", str(HERE / opponent)]
    out = subprocess.run(cmd, cwd=HERE, env=os.environ | {"MCTS_CONFIG": str(phase_config)}, capture_output=True,
                         text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def crossplay(phase_config, blues, reds, games, out):
    """crossplay.py: every blue checkpoint against every red one. Returns its lines."""
    cmd = [sys.executable, "crossplay.py", "--blue", *blues, "--red", *reds, "--games", str(games), "--out", str(out)]
    out = subprocess.run(cmd, cwd=HERE, env=os.environ | {"MCTS_CONFIG": str(phase_config)}, capture_output=True,
                         text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("start", help="starting weights of both teams, relative to this folder; random: new ones")
    parser.add_argument("--seed", type=int, default=0, help="initialization of the random start")
    parser.add_argument("--budget", type=int, help="fixed episodes per phase (no early stop)")
    parser.add_argument("--pool-every", type=int, default=0,
                        help="snapshot every this many episodes; the frozen team is drawn from its last phase's")
    parser.add_argument("--crossplay", type=int, default=0, help="games per pair of the cross-play after each phase")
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

    base = load_yaml(os.environ.get("MCTS_CONFIG", HERE / "mcts_config.yaml"))  # MCTS_CONFIG: another base config.
    root = HERE / base["checkpoints"]["dir"] / f"{time.strftime('%Y-%m-%d-%H-%M-%S')}-alternating"
    root.mkdir(parents=True)
    log = file_logger("alternate", root / "alternate.log", "%(asctime)s  %(message)s")
    if args.start == "random":
        torch.manual_seed(args.seed)
        save(Net().state_dict(), root / "init.pt")
        args.start = rel(root / "init.pt")
    stop = None if args.budget else {"window": args.window, "win": args.win, "after": args.after, "floor": args.floor}
    episodes = args.budget or args.max_episodes
    log.info(f"start {args.start}, {args.phases} phases, {args.first} first; "
             + (f"{episodes} episodes per phase" if args.budget else f"stop {stop}, at most {episodes} episodes")
             + (f"; pool: the frozen team's last phase, snapshots every {args.pool_every}" if args.pool_every else ""))
    weights = {"blue": args.start, "red": args.start}  # Latest weights per team, relative to this folder.
    pools = {"blue": None, "red": None}  # Each team's snapshots of its last phase (with --pool-every).
    snapshots = {"blue": [args.start], "red": [args.start]}  # Every phase's, for the cross-play.
    team = args.first
    for phase in range(1, args.phases + 1):
        other = "red" if team == "blue" else "blue"
        opponent = pools[other] or weights[other]
        config = copy.deepcopy(base)
        config["search"].update(teams=[team], opponent=opponent, opponent_search=not args.no_opponent_search)
        config["training"].update(episodes=episodes, init=weights[team], stop=stop)
        config["checkpoints"]["dir"] = rel(root)
        if args.pool_every:
            config["checkpoints"]["save_every"] = args.pool_every
        path = root / f"phase_{phase}_{team}.yaml"
        with open(path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        frozen = f"a pool of {len(opponent)}: {', '.join(opponent)}" if isinstance(opponent, list) else opponent
        log.info(f"phase {phase}: {team} trains from {weights[team]}, {other} frozen at {frozen}")

        before = set(root.iterdir())
        with open(root / f"stdout_phase_{phase}_{team}.log", "w") as out:
            subprocess.run([sys.executable, "train.py"], cwd=HERE, env=os.environ | {"MCTS_CONFIG": str(path)},
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        (run,) = [p for p in set(root.iterdir()) - before if p.is_dir()]
        run = run.rename(root / f"phase_{phase}_{team}")
        weights[team] = rel(run / "final.pt")
        saved = sorted(run.glob("episode_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        saved = [rel(p) for p in saved if p.stem != "episode_0"]
        snapshots[team] += saved
        if args.pool_every:
            pools[team] = saved
        ends = [line for line in (run / "train.log").read_text().splitlines()
                if "early stop" in line or "time budget" in line]
        log.info(f"phase {phase} ended: {ends[-1].split('  ', 1)[1] if ends else 'hard cap'}")

        if not isinstance(opponent, list):
            for line in evaluate(path, run / "final.pt", args.games, opponent):
                log.info(f"phase {phase} eval: {line}")
        for line in evaluate(path, run / "final.pt", args.games // 2):
            log.info(f"phase {phase} eval: {line}")
        if args.crossplay:
            for line in crossplay(path, snapshots["blue"], snapshots["red"], args.crossplay,
                                  root / f"crossplay_phase_{phase}.json"):
                log.info(f"phase {phase} cross-play: {line}")
        team = other
    log.info(f"done; latest weights {weights}")


if __name__ == "__main__":
    main()
