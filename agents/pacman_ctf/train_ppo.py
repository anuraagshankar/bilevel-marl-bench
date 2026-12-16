"""PPO with GAE: worker processes play episodes in parallel with the latest weights; the main process computes the
advantages, takes the gradient steps and publishes the new weights for the next episodes.
In each episode one team learns (blue in even episodes, red in odd ones) against a frozen opponent: the current
network, or with previous_opponents one of the last checkpoints. Only the learning team's steps are trained on.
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

CONFIG_PATH = Path(__file__).parent / "ppo_config.yaml"
os.environ["PACMAN_CONFIG"] = str(CONFIG_PATH)  # observation_builder and maps read input_size from it.

from bilevel_marl_bench.pacman_ctf import CHANNELS as ENV_CHANNELS  # noqa: E402
from maps import make_env  # noqa: E402
from observation_builder import Team, build_initial_observation, build_observation  # noqa: E402
from transformer import ACTIONS, AGENTS, Net  # noqa: E402
from utils import file_logger, load_yaml, prepare_run, save  # noqa: E402

CONFIG = load_yaml(CONFIG_PATH)
TEAMS = ("blue", "red")


def team_input(obs, infos, team, choosing, total_food, max_time):
    """The team's network input: x, keyed by its agent 0, and the action masks (2, 5) of its agents."""
    x = (build_initial_observation(Team[team.upper()]) if choosing
         else build_observation(obs[f"{team}_0"], Team[team.upper()], total_food, max_time))
    mask = np.stack([infos[f"{team}_{i}"]["action_mask"] for i in range(AGENTS)]).astype(np.float32)
    return x, mask


def act(model, xs, masks):
    """Samples teams' actions from the network's policy, in one forward pass. xs, masks: one per team.
    Returns, per team: actions (2,), their joint log-probability and the value."""
    with torch.no_grad():
        logits, values = model(torch.as_tensor(np.stack(xs)), torch.as_tensor(np.stack(masks)))
    dist = Categorical(logits=logits[:, :AGENTS])
    actions = dist.sample()
    return actions.numpy(), dist.log_prob(actions).sum(-1).numpy(), values.numpy()


def play_episode(model, opponent, env, team):
    """One episode: team plays with model, the other team with opponent. Returns the learning team's steps (the
    first is the role choice): x, mask, actions, logp, value, reward, and the opponents' actions, the labels of the
    opponent heads."""
    other = TEAMS[1 - TEAMS.index(team)]
    max_time = env.unwrapped.max_steps
    obs, infos = env.reset()
    # Food at the start, read from the game state: max over the two sides (some maps are uneven).
    grid = env.unwrapped.observe("red_0")["grid"]
    total_food = max(grid[ENV_CHANNELS.index("my_food")].sum(), grid[ENV_CHANNELS.index("enemy_food")].sum())
    steps, choosing, done = [], True, False
    while not done:
        x, mask = team_input(obs, infos, team, choosing, total_food, max_time)
        other_x, other_mask = team_input(obs, infos, other, choosing, total_food, max_time)
        if opponent is model:  # The current network: both teams in one forward pass.
            actions, logp, value = act(model, [x, other_x], [mask, other_mask])
        else:
            actions, logp, value = (np.concatenate(r) for r in
                                    zip(act(model, [x], [mask]), act(opponent, [other_x], [other_mask])))
        (actions, opponent_actions), logp, value = actions, float(logp[0]), float(value[0])
        joint = ({f"{team}_{i}": int(actions[i]) for i in range(AGENTS)}
                 | {f"{other}_{i}": int(opponent_actions[i]) for i in range(AGENTS)})
        obs, rewards, terms, truncs, infos = env.step(joint)
        steps.append({"x": x, "mask": mask, "actions": actions, "logp": logp, "value": value,
                      "reward": rewards[f"{team}_0"], "opponent_actions": opponent_actions})
        choosing = False
        done = any(terms.values()) or any(truncs.values())
    return steps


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
    """Worker: one episode on a map from the config, with the latest published weights. episode: its index; blue
    learns if even, red if odd."""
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
    env, map_name = make_env(random.choice(game["maps"]), game["max_steps"], game.get("random_max_size"))
    team, start = TEAMS[episode % 2], time.time()
    steps = play_episode(_model, opponent, env, team)
    return steps, {"episode": episode, "team": team, "opponent": name, "map": map_name,
                   "result": sum(s["reward"] for s in steps), "steps": len(steps),
                   "secs": round(time.time() - start, 1)}


def collate(episodes, ppo):
    """The update's samples as arrays, with the advantages normalized over them."""
    steps = [s for ep in episodes for s in ep]
    adv, ret = (np.concatenate(a) for a in zip(*(gae(ep, ppo["gamma"], ppo["lambda"]) for ep in episodes)))
    return {"x": np.stack([s["x"] for s in steps]), "mask": np.stack([s["mask"] for s in steps]),
            "actions": np.stack([s["actions"] for s in steps]),
            "logp": np.array([s["logp"] for s in steps], np.float32),
            "opponent_actions": np.stack([s["opponent_actions"] for s in steps]),
            "adv": (adv - adv.mean()) / (adv.std() + 1e-8), "ret": ret}


def loss_fn(model, b, ppo):
    """PPO's clipped loss on the team's joint action (the sum of its agents' log-probabilities), value loss, entropy
    bonus, KL(uniform ‖ pi) and the opponent heads' cross-entropy."""
    logits, value = model(b["x"], b["mask"])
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
    """PPO epochs over the update's samples, in random minibatches. Returns the mean losses."""
    model.train()
    n, losses = len(data["adv"]), []
    for _ in range(ppo["epochs"]):
        perm = np.random.permutation(n)
        for i in range(0, n, ppo["minibatch"]):
            idx = perm[i:i + ppo["minibatch"]]
            b = {k: torch.as_tensor(v[idx]).to(device) for k, v in data.items()}
            loss, parts = loss_fn(model, b, ppo)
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
            losses = learn(model, opt, collate(episodes, ppo), ppo, device)
            if update % ckpt["save_every"] == 0:
                save(model.state_dict(), run / f"update_{update}.pt")
                save({"model": model.state_dict(), "opt": opt.state_dict(), "update": update}, run / "latest.pt")
            publish(model, run)
            # Results: the learning team's view.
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
