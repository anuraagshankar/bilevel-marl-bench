"""Plots of a train_ppo.py run, saved in its plots folder:
training_stats.png: the learning curves, from train_log.jsonl.
eval_curves.png: win and loss rates of each checkpoint (update_N.pt, and final.pt) against contest teams, one panel per
opponent, map kind (random or inspired: benchmark.LAYOUTS) and map size, played as in benchmark.py (network policy, no
search), on the same maps for every checkpoint, half as each team. Every game is kept in plots/eval.jsonl, one row
each: a rerun only plays what is not there yet. Rows without a map kind are of random maps.

    python plot_ppo.py checkpoints/<run> [--opponents capman pacman_agent] [--sizes 20x7 20x8] [--maps random inspired]
        [--games 20] [--every 500] [--start 6500]
"""

import argparse
import ast
import json
import multiprocessing as mp
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benchmark import play  # noqa: E402

INK, SECONDARY, GRID, DOT = "#191919", "#666666", "#e6e6e6", "#c8c8c8"
RESULTS = {"win": "#257de0", "loss": "#f47230"}  # Blue and orange: categorical slots 1 and 2.


def style(ax, title, subtitle, xlabel="Update"):
    ax.set_title(title, loc="left", fontsize=13, weight="bold", color=INK, pad=24)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=SECONDARY, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=SECONDARY)
    ax.set_xlabel(xlabel, color=SECONDARY)


def learning_curves(run):
    rows = {}
    for line in open(run / "train_log.jsonl"):
        row = json.loads(line)
        rows[row["update"]] = row  # A resumed run repeats updates: the later ones count.
    updates = np.array(sorted(rows))
    panels = [("Games with a winner", "Share of the update's games not drawn", lambda r: 1 - r["draw"], True),
              ("Game length", "Steps per game: the role choice, then rounds; 301 = time ran out",
               lambda r: r["steps"], False),
              ("Value loss", "Squared error of the predicted result (+1/−1/0)", lambda r: r["value"], False),
              ("Policy loss", "PPO's clipped objective (negated)", lambda r: r["policy"], False),
              ("Policy entropy", "Of the team's joint move (uniform: 3.2)", lambda r: r["entropy"], False),
              ("Opponent prediction loss", "Cross-entropy of the opponents' next moves (uniform: 1.61)",
               lambda r: r["opponent"], False)]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    fig.subplots_adjust(hspace=0.55, wspace=0.25, top=0.85, bottom=0.07, left=0.05, right=0.96)
    fig.text(0.05, 0.95, f"Learning curves, run {run.name}, updates 1–{updates[-1]}", fontsize=16, weight="bold",
             color=INK)
    fig.text(0.05, 0.915, "Grey: each update. Black: mean of the last 50 updates.", fontsize=10, color=SECONDARY)
    for ax, (title, subtitle, get, percent) in zip(axes.flat, panels):
        y = np.array([get(rows[u]) for u in updates])
        mean = np.convolve(y, np.ones(50), "full")[:len(y)] / np.minimum(np.arange(1, len(y) + 1), 50)
        ax.scatter(updates, y, s=4, color=DOT, lw=0)
        ax.plot(updates, mean, color=INK, lw=2)
        ax.text(1.01, mean[-1], f"{mean[-1]:.0%}" if percent else f"{mean[-1]:.3g}", color=INK,
                transform=ax.get_yaxis_transform(), va="center")
        if percent:
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        style(ax, title, subtitle)
    fig.savefig(run / "plots" / "training_stats.png", dpi=110, facecolor="white")


def sessions(run):
    """(update it started from, last update, map sizes) of each training session of the run, from train.log: each
    session starts with its config line. A session that logged no update (it crashed at once) is left out."""
    found, sizes = [], None
    for line in open(run / "train.log"):
        message = line.partition("  ")[2]
        if message.startswith("config: "):
            sizes = ast.literal_eval(message[len("config: "):])["game"]["random_sizes"]
        elif message.startswith("update "):
            update = int(message.split(",")[0].split()[1])
            if sizes is not None:  # The session's first update: it resumed from the one before.
                found.append([update - 1, update, sizes])
                sizes = None
            found[-1][1] = update
    return [tuple(f) for f in found]


def checkpoints(run):
    """(update, path) of the run's checkpoints; final.pt gets latest.pt's update, if it is not saved as update_N. While
    a resumed run trains, final.pt is an earlier session's: left out, as its weights are not latest.pt's."""
    found = {int(p.stem.split("_")[1]): p for p in run.glob("update_*.pt")}
    if (run / "final.pt").exists():
        latest, final = (torch.load(run / f, map_location="cpu") for f in ("latest.pt", "final.pt"))
        if all(torch.equal(v, latest["model"][k]) for k, v in final.items()):
            found.setdefault(latest["update"], run / "final.pt")
    return sorted(found.items())


def evaluate(run, opponents, sizes, kinds, games, workers, every, start):
    """Plays the games plots/eval.jsonl does not hold yet and adds them, one row per game (as benchmark.play returns
    it, with the update), so any other plot can be drawn from the file. A game's map seed comes from its size and
    number, so each checkpoint plays the same maps, whatever other sizes or how many games are asked for. Returns the
    rows of these opponents, sizes, map kinds and games, and of the checkpoints every keeps. every: only the checkpoints
    of updates divisible by it, and final.pt. start: plays none of the updates below it (their rows are still
    returned)."""
    log = run / "plots" / "eval.jsonl"
    rows = [json.loads(line) for line in open(log)] if log.exists() else []
    for r in rows:
        r.setdefault("map", "random")  # Rows from before map kinds.
    key = lambda r: (r["update"], r["opponent"], r["side"], tuple(r["size"]), r["seed"], r["map"])
    done = {key(r) for r in rows}
    seeds = lambda size: [100000 * size[0] + 1000 * size[1] + g for g in range(games)]
    wanted = [(o, side, size, seed, kind) for o in opponents for side in ("red", "blue") for size in sizes
              for seed in seeds(size) for kind in kinds]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:  # A new process per game, as benchmark.py.
        found = checkpoints(run)
        final = next((update for update, path in found if path.name == "final.pt"), None)
        for update, path in found:
            if update < start or update % every and update != final:
                continue
            config = {"agent": "contest_agent_ppo.py", "agent_options": {"checkpoint": str(path.resolve())},
                      "time_limits": False}
            tasks = [(config, *w) for w in wanted if key(dict(zip(("opponent", "side", "size", "seed", "map"), w),
                                                                    update=update)) not in done]
            with open(log, "a") as f:
                for r in pool.imap_unordered(play, tasks):
                    row = {"update": update, **r}
                    rows.append(row)
                    f.write(json.dumps(row) + "\n")
            if tasks:
                print(f"update {update}: played {len(tasks)} games", flush=True)
    wanted = {(o, side, tuple(size), seed, kind) for o, side, size, seed, kind in wanted}
    return [r for r in rows if (r["opponent"], r["side"], tuple(r["size"]), r["seed"], r["map"]) in wanted
            and (r["update"] % every == 0 or r["update"] == final)]


def eval_curves(run, rows, opponents, sizes, kinds):
    panels = [(o, kind) for o in opponents for kind in kinds]  # One row of panels each.
    fig, axes = plt.subplots(len(panels), len(sizes), figsize=(8 * len(sizes), 5 * len(panels) + 1.5), squeeze=False)
    fig.subplots_adjust(top=1 - 1.65 / fig.get_figheight(), bottom=0.07, left=0.06, right=0.94, wspace=0.2, hspace=0.45)
    fig.text(0.06, 1 - 0.45 / fig.get_figheight(), f"Checkpoints against contest teams, run {run.name}", fontsize=16,
             weight="bold", color=INK)
    fig.text(0.06, 1 - 0.75 / fig.get_figheight(), "Each point: one checkpoint's games against one opponent on one "
             "map size, half as each team, on the same maps for every checkpoint; network policy, no search",
             fontsize=10, color=SECONDARY)
    parts = sessions(run)
    trained = "; ".join(f"{a}–{b}: " + (", ".join(f"{w}x{h}" for w, h in s) if s else "all sizes")
                        for a, b, s in parts)
    fig.text(0.06, 1 - 1.0 / fig.get_figheight(),
             f"Dashed lines: training resumed. Maps trained on, by update: {trained}", fontsize=10, color=SECONDARY)
    for row_axes, (opponent, kind) in zip(axes, panels):
        for ax, size in zip(row_axes, sizes):
            margins = {}
            for x in rows:
                if x["opponent"] == opponent and x["size"] == size and x["map"] == kind:
                    margins.setdefault(x["update"], []).append(x["margin"])
            updates = sorted(margins)
            for result, color in RESULTS.items():
                y = [np.mean(np.sign(margins[u]) == (1 if result == "win" else -1)) for u in updates]
                ax.plot(updates, y, color=color, lw=2, marker="o", ms=4)
                if updates:
                    ax.text(updates[-1], y[-1], f"  {result} {y[-1]:.0%}", color=INK, va="center", fontsize=10)
            for start, _, _ in parts[1:]:
                ax.axvline(start, color=SECONDARY, ls="--", lw=1)
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            counts = sorted({len(m) for m in margins.values()})
            played = f"{counts[0]}–{counts[-1]}" if len(counts) > 1 else counts[0] if counts else 0
            style(ax, f"vs {opponent}, {size[0]}x{size[1]} {kind}",
                  f"Share of games won and lost ({played} per point); the rest are draws")
    fig.savefig(run / "plots" / "eval_curves.png", dpi=110, facecolor="white")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="the run's folder")
    parser.add_argument("--opponents", nargs="+", default=["capman", "pacman_agent"], help="folders in opponents/")
    parser.add_argument("--sizes", nargs="+", default=["20x7", "20x8"], help="random map sizes, width x height")
    parser.add_argument("--maps", nargs="+", default=["random"], choices=["random", "inspired"], help="map kinds")
    parser.add_argument("--games", type=int, default=20, help="per map size, map kind and team")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--every", type=int, default=1, help="play only the checkpoints of every N updates (and final)")
    parser.add_argument("--start", type=int, default=0, help="play no checkpoint of an earlier update")
    args = parser.parse_args()
    run = Path(args.run)
    (run / "plots").mkdir(exist_ok=True)
    sizes = [list(map(int, s.split("x"))) for s in args.sizes]
    learning_curves(run)
    rows = evaluate(run, args.opponents, sizes, args.maps, args.games, args.workers, args.every, args.start)
    eval_curves(run, rows, args.opponents, sizes, args.maps)


if __name__ == "__main__":
    main()
