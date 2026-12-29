"""PPO with GAE: worker processes play episodes in parallel with the latest weights; the main process computes the
advantages, takes the gradient steps and publishes the new weights for the next episodes.
The current network plays both teams, and both teams' steps are trained on. With previous_opponents it plays one team
(blue in even episodes, red in odd ones) against one of the last checkpoints, and only its own steps are trained on.
Parameters: ppo_config.yaml.

    python train_ppo.py                                         # Fresh run.
    python train_ppo.py --resume checkpoints/<run>/latest.pt    # Continue a run in its folder.
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence

CONFIG_PATH = Path(__file__).parent / "ppo_config.yaml"
os.environ["PACMAN_CONFIG"] = str(CONFIG_PATH)  # maps reads input_size from it.

from bilevel_marl_bench.pacman_ctf import CHANNELS as ENV_CHANNELS, ROLES, SCARED_TIME  # noqa: E402
from maps import make_env  # noqa: E402
from transformer import ACTIONS, AGENT, AGENTS, GAME, OUTPUT_TOKENS, Net  # noqa: E402
from utils import file_logger, load_yaml, prepare_run, save  # noqa: E402

CONFIG = load_yaml(CONFIG_PATH)
TEAMS = ("blue", "red")
# Blue sees the board rotated by 180 degrees, so that every team's home is on the left, as red's is. Its moves turn with
# it: north <-> south, east <-> west (ACTIONS in the env), stop stays. The same swap goes both ways.
ROTATED = np.array([1, 0, 3, 2, 4])
# What a cell token holds, 0 or 1 each, before opponents 0 and 1; self and teammates are the team's agents 0 and 1.
CELL_CHANNELS = ("enemy_food", "my_food", "enemy_capsules", "my_capsules", "self", "teammates")
DISTANCE_SCALE = 20  # Divides the noisy distances; the same on every map.


def turn(actions, team, choosing):
    """Moves from team's view to the env's, or back. Role choices don't turn."""
    return ROTATED[actions] if team == "blue" and not choosing else actions


def team_input(game, obs, infos, team, choosing, total_food, cells):
    """The team's network input (Net.forward), from its agents' observations. game: the unwrapped env. cells: the map's
    open cells. At the role choice the env hides the game: no cells, and every unit input is 0."""
    other = TEAMS[1 - TEAMS.index(team)]
    distances = np.stack([obs[f"{team}_{i}"]["vector"][4:6] for i in range(AGENTS)], 1)  # (opponent, our agent).
    obs = obs[f"{team}_0"]
    mask = np.stack([infos[f"{team}_{i}"]["action_mask"] for i in range(AGENTS)]).astype(np.float32)
    units = np.zeros((OUTPUT_TOKENS, AGENT), np.float32)
    if choosing:
        cells = cells[:0]
    else:
        v = obs["vector"]
        # Agent 0, agent 1, opponent 0, opponent 1: is_pacman, scared timer, food carried, food returned.
        units[:4, :4] = v[6:22].reshape(4, 4).T / [1, SCARED_TIME, total_food, total_food]
        units[AGENTS:4, 4:6] = distances / DISTANCE_SCALE
        units[:AGENTS, 4:] = v[22:].reshape(AGENTS, len(ROLES))  # One-hot.
        units[4, :GAME] = v[0] / total_food, v[1] / game.max_steps  # Score (my team's view), time left.
    # The env's enemies channel doesn't say which opponent is where. Their positions do, as in the contest: used only
    # where that channel shows an opponent, so not for the ones out of sight.
    seen = obs["grid"][ENV_CHANNELS.index("enemies")]
    opponents = np.zeros((AGENTS, *seen.shape), seen.dtype)
    for i in range(AGENTS):
        col, y = game.state.get_agent_position(game.possible_agents.index(f"{other}_{i}"))
        row = len(seen) - 1 - y
        opponents[i, row, col] = seen[row, col]
    grid = np.concatenate([obs["grid"][[ENV_CHANNELS.index(c) for c in CELL_CHANNELS]], opponents])
    x = grid[:, cells[:, 0], cells[:, 1]].T.astype(np.float32)
    if team == "blue":
        cells, mask = np.array(seen.shape) - 1 - cells, mask[:, ROTATED]  # All roles are valid: no effect on them.
    return {"x": x, "cells": cells, "units": units, "mask": mask}


def act(model, inputs):
    """Samples teams' actions from the network's policy, in one forward pass. inputs: one per team (team_input).
    Returns, per team: actions (2,), their joint log-probability and the value."""
    with torch.no_grad():
        logits, values = model(**{k: torch.as_tensor(np.stack([i[k] for i in inputs])) for k in inputs[0]})
    dist = Categorical(logits=logits[:, :AGENTS])
    actions = dist.sample()
    return actions.numpy(), dist.log_prob(actions).sum(-1).numpy(), values.numpy()


def play_episode(model, opponent, env, team):
    """One episode: team plays with model, the other team with opponent. Returns the steps of each team that plays with
    model: team's, then the other's if opponent is model. A step (the first is the role choice): the team's input,
    actions, logp, value, reward, its opponents' actions, the labels of the opponent heads (all in its view), and the
    map's size (height, width)."""
    teams = (team, TEAMS[1 - TEAMS.index(team)])
    game = env.unwrapped
    obs, infos = env.reset()
    # Food at the start, read from the game state: max over the two sides (some maps are uneven).
    grid = game.observe("red_0")["grid"]
    total_food = max(grid[ENV_CHANNELS.index("my_food")].sum(), grid[ENV_CHANNELS.index("enemy_food")].sum())
    cells = np.argwhere(grid[ENV_CHANNELS.index("walls")] == 0)  # Rows and columns of the open cells, (N, 2).
    episodes = [[], []] if opponent is model else [[]]
    choosing, done = True, False
    while not done:
        inputs = [team_input(game, obs, infos, t, choosing, total_food, cells) for t in teams]
        if opponent is model:  # The current network: both teams in one forward pass.
            actions, logp, value = act(model, inputs)
        else:
            actions, logp, value = (np.concatenate(r) for r in zip(act(model, inputs[:1]), act(opponent, inputs[1:])))
        moves = [turn(a, t, choosing) for a, t in zip(actions, teams)]  # The env's.
        joint = {f"{t}_{i}": int(moves[k][i]) for k, t in enumerate(teams) for i in range(AGENTS)}
        obs, rewards, terms, truncs, infos = env.step(joint)
        for k, steps in enumerate(episodes):
            steps.append(inputs[k] | {"actions": actions[k], "logp": float(logp[k]), "value": float(value[k]),
                                      "reward": rewards[f"{teams[k]}_0"],
                                      "opponent_actions": turn(moves[1 - k], teams[k], choosing),
                                      "size": grid.shape[1:]})
        choosing = False
        done = any(terms.values()) or any(truncs.values())
    return episodes


def gae(steps, gamma, lam):
    """Advantages and returns (the value targets) of an episode's steps; the value after the last step is 0."""
    adv, last, next_value = np.zeros(len(steps), np.float32), 0.0, 0.0
    for t in reversed(range(len(steps))):
        delta = steps[t]["reward"] + gamma * next_value - steps[t]["value"]
        last = delta + gamma * lam * last
        adv[t], next_value = last, steps[t]["value"]
    return adv, adv + np.array([s["value"] for s in steps], np.float32)


def init_worker(config, live):
    """Worker setup. The config is passed in: spawned workers re-import this module, which reads the config file,
    not the values the main process may have changed. live: the run's published weights (publish)."""
    global _config, _live, _version, _model, _opponent, _opponent_path
    torch.set_num_threads(1)
    torch.manual_seed(int.from_bytes(os.urandom(4)))  # torch's default seed is the same in every process.
    _config, _live, _version, _opponent_path = config, live, None, None
    _model, _opponent = Net(), Net()


def play(episode):
    """Worker: one episode on a map from the config, with the latest published weights. episode: its index; team is
    blue if even, red if odd. Returns play_episode's steps and the stats, from team's view."""
    global _version, _opponents, _opponent_path
    version = os.stat(_live).st_mtime_ns
    if version != _version:
        live = torch.load(_live, map_location="cpu")
        _model.load_state_dict(live["model"])
        _opponents, _version = live["opponents"], version
    opponent, name = _model, "current"
    if _opponents:
        path = random.choice(_opponents)
        if path != _opponent_path:
            _opponent.load_state_dict(torch.load(path, map_location="cpu"))
            _opponent_path = path
        opponent, name = _opponent, Path(path).stem
    game = _config["game"]
    env, map_name = make_env(random.choice(game["maps"]), game["max_steps"], random_sizes=game["random_sizes"],
                             preset_parts=game["preset_parts"])
    team, start = TEAMS[episode % 2], time.time()
    episodes = play_episode(_model, opponent, env, team)
    steps = episodes[0]
    return episodes, {"episode": episode, "team": team, "opponent": name, "map": map_name,
                      "result": sum(s["reward"] for s in steps), "steps": len(steps),
                      "secs": round(time.time() - start, 1)}


def collate(episodes, ppo):
    """The update's samples as arrays (x and cells: lists of arrays, as the maps differ in open cells), with the
    advantages normalized over them."""
    steps = [s for ep in episodes for s in ep]
    adv, ret = (np.concatenate(a) for a in zip(*(gae(ep, ppo["gamma"], ppo["lambda"]) for ep in episodes)))
    return {"x": [s["x"] for s in steps], "cells": [s["cells"] for s in steps],
            "units": np.stack([s["units"] for s in steps]), "mask": np.stack([s["mask"] for s in steps]),
            "actions": np.stack([s["actions"] for s in steps]),
            "logp": np.array([s["logp"] for s in steps], np.float32),
            "opponent_actions": np.stack([s["opponent_actions"] for s in steps]),
            "size": np.array([s["size"] for s in steps]),
            "adv": (adv - adv.mean()) / (adv.std() + 1e-8), "ret": ret}


def minibatch(data, idx, device):
    """The samples idx as tensors; x and cells are padded to the longest sample (cells with -1: see Net.forward)."""
    pad = lambda k, value: pad_sequence([torch.as_tensor(data[k][i]) for i in idx], True, value)
    b = {k: torch.as_tensor(v[idx]) for k, v in data.items() if k not in ("x", "cells", "size")}
    return {k: v.to(device) for k, v in (b | {"x": pad("x", 0), "cells": pad("cells", -1)}).items()}


def loss_fn(model, b, ppo):
    """PPO's clipped loss on the team's joint action (the sum of its agents' log-probabilities), value loss, entropy
    bonus, KL(uniform ‖ pi) and the opponent heads' cross-entropy."""
    logits, value = model(b["x"], b["cells"], b["units"], b["mask"])
    log_p = torch.log_softmax(logits[:, :AGENTS], -1)
    logp = log_p.gather(-1, b["actions"][..., None]).squeeze(-1).sum(-1)
    ratio = (logp - b["logp"]).exp()
    clipped = ratio.clamp(1 - ppo["clip"], 1 + ppo["clip"])
    policy = -torch.min(ratio * b["adv"], clipped * b["adv"]).mean()
    value_loss = ((b["ret"] - value) ** 2).mean()
    # Invalid actions: log p = -inf; set it to 0 there to avoid 0 * -inf = NaN.
    valid = b["mask"] > 0
    log_p = log_p.masked_fill(~valid, 0)
    entropy = -(log_p.exp() * log_p).sum((-2, -1)).mean()
    n = valid.sum(-1).float()
    uniform = (-log_p.sum(-1) / n - n.log()).sum(-1).mean()
    opponent = F.cross_entropy(logits[:, AGENTS:].reshape(-1, ACTIONS), b["opponent_actions"].reshape(-1))
    loss = (policy + ppo["value_coef"] * value_loss - ppo["entropy_coef"] * entropy
            + ppo["uniform_coef"] * uniform + ppo["opponent_coef"] * opponent)
    return loss, {"policy": policy.item(), "value": value_loss.item(), "entropy": entropy.item(),
                  "uniform": uniform.item(), "opponent": opponent.item()}


def learn(model, opt, data, ppo, device):
    """PPO epochs over the update's samples, in minibatches of one map size each (less filler), in random order.
    Returns the mean losses."""
    model.train()
    n, losses = len(data["adv"]), []
    for _ in range(ppo["epochs"]):
        # By map size, shuffled within each size, so that a minibatch mixes the games of its size. Not by open cells:
        # mazes of a size differ in them, and a minibatch would hold only a game or two.
        order = np.lexsort((np.random.rand(n), data["size"][:, 1], data["size"][:, 0]))
        batches = [order[i:i + ppo["minibatch"]] for i in range(0, n, ppo["minibatch"])]
        for idx in np.random.permutation(len(batches)):
            loss, parts = loss_fn(model, minibatch(data, batches[idx], device), ppo)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), ppo["max_grad_norm"])
            opt.step()
            losses.append(parts)
    return {k: float(np.mean([l[k] for l in losses])) for k in losses[0]}


def publish(model, run):
    """Writes the weights the workers read (live) with the opponent pool: with previous_opponents, the last
    pool_checkpoints checkpoints (update_N.pt) saved so far; else none, so that the workers play the current
    network."""
    training = CONFIG["training"]
    saved = sorted(run.glob("update_*.pt"), key=lambda f: int(f.stem.split("_")[1]))
    opponents = [str(f) for f in saved[-training["pool_checkpoints"]:]] if training["previous_opponents"] else []
    save({"model": model.state_dict(), "opponents": opponents}, run / CONFIG["checkpoints"]["live"])


def train(resume=None, hours=CONFIG["parallel"]["hours"]):
    """Workers play each update's episodes; this process takes the gradient steps and publishes the new weights.
    resume: a run's latest.pt checkpoint. hours: time budget. Output goes to the run's folder: a new one named by the
    date and time (with a copy of the config file), or the resumed run's."""
    ppo, training, ckpt = CONFIG["ppo"], CONFIG["training"], CONFIG["checkpoints"]
    device = (training["device"] if training["device"] != "auto"
              else "mps" if torch.backends.mps.is_available() else "cpu")
    run = prepare_run(Path(__file__).parent / ckpt["dir"], CONFIG_PATH, CONFIG, resume)
    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=ppo["lr"])
    if resume:
        state = torch.load(resume, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        first = state["update"]
    else:
        first = 0
        save(model.state_dict(), run / "update_0.pt")  # Untrained: the pool's first opponent.
    publish(model, run)
    # Output: train.log (readable) and train_log.jsonl (one line of stats per update) in the run's folder.
    text = file_logger("text", run / "train.log", "%(asctime)s  %(message)s")
    jsonl = file_logger("stats", run / "train_log.jsonl")
    text.info(f"config: {CONFIG}")
    per_update, start, update = training["episodes_per_update"], time.time(), first
    ctx = mp.get_context("spawn")
    with ctx.Pool(CONFIG["parallel"]["workers"], init_worker, (CONFIG, run / ckpt["live"])) as pool:
        for update in range(first + 1, training["updates"] + 1):
            results = pool.map(play, range((update - 1) * per_update, update * per_update))
            episodes, stats = zip(*results)
            losses = learn(model, opt, collate(sum(episodes, []), ppo), ppo, device)
            if update % ckpt["save_every"] == 0:
                save(model.state_dict(), run / f"update_{update}.pt")
                save({"model": model.state_dict(), "opt": opt.state_dict(), "update": update}, run / "latest.pt")
            publish(model, run)
            # Results: the view of each episode's team (play).
            result = np.array([s["result"] for s in stats])
            summary = {"update": update, "win": float(np.mean(result > 0)), "draw": float(np.mean(result == 0)),
                       "loss": float(np.mean(result < 0)), "steps": float(np.mean([s["steps"] for s in stats])),
                       **losses, "hours": round((time.time() - start) / 3600, 3)}
            jsonl.info(json.dumps(summary | {"episodes": stats}))
            text.info(", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items()))
            if time.time() - start > hours * 3600:
                text.info(f"time budget of {hours} h reached after update {update}")
                break
    save(model.state_dict(), run / "final.pt")
    save({"model": model.state_dict(), "opt": opt.state_dict(), "update": update}, run / "latest.pt")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", help="checkpoint saved as latest.pt (model, optimizer, update)")
    parser.add_argument("--hours", type=float, default=CONFIG["parallel"]["hours"], help="time budget")
    args = parser.parse_args()
    train(args.resume, args.hours)
