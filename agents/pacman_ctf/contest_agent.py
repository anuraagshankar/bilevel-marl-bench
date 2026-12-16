"""The trained network as a team for the original Pacman contest. Each move comes from a search, as in training, from
the current state with the enemies out of sight placed by a probability map (EnemyMap); or, with simulations 0, from
the network's policy alone.
Loaded by the contest (or benchmark.py) through create_team, like the contest's my_team.py."""

import os
from pathlib import Path

import numpy as np
import torch
from contest.capture import SIGHT_RANGE, SONAR_NOISE_RANGE
from contest.capture_agents import CaptureAgent

from bilevel_marl_bench import make
from bilevel_marl_bench._internal.pacman_ctf.capture import GameState
from bilevel_marl_bench._internal.pacman_ctf.game import Configuration
from bilevel_marl_bench._internal.pacman_ctf.layout import Layout
from bilevel_marl_bench.pacman_ctf import ACTIONS, ROLES
from utils import config_copies, load_yaml

STAY = 0.05  # How often an enemy stays on its cell in EnemyMap, relative to each step it can take.


def create_team(first_index, second_index, is_red, checkpoint, simulations=0, num_training=0):
    """checkpoint: an episode_N.pt in its run's folder, relative to this file's folder.
    simulations: per move; 0: no search."""
    team = Team(Path(__file__).parent / checkpoint, "red" if is_red else "blue", simulations)
    return [NetworkAgent(first_index, team, 0), NetworkAgent(second_index, team, 1)]


class EnemyMap:
    """The probability of each enemy being at each cell, from what the contest shows the team."""

    def __init__(self, state, enemies):
        walls = state.get_walls()
        self.cells = np.array([(x, y) for x in range(walls.width) for y in range(walls.height) if not walls[x][y]])
        distance = np.abs(self.cells[:, None] - self.cells).sum(2)
        move = (distance == 1) + STAY * (distance == 0)
        self.move = move / move.sum(1, keepdims=True)  # [from, to]: every step is equally likely.
        self.p = {e: self.at(state.get_initial_agent_position(e)) for e in enemies}
        self.start = {e: p @ self.move for e, p in self.p.items()}  # Once eaten: it may have moved since.

    def at(self, cell):
        return (self.cells == cell).all(1).astype(float)

    def distance(self, cell):
        return np.abs(self.cells - cell).sum(1)

    def update(self, state, index, first):
        """state: agent index's observation, right before its move. first: no agent has moved yet."""
        if not first:  # Since the team's last move, only the enemy before index in the turn order has moved.
            enemy = (index - 1) % state.get_num_agents()
            eaten = state.data._food_eaten or state.data._capsule_eaten  # In the last move: the enemy is there.
            self.p[enemy] = self.at(eaten) if eaten else self.p[enemy] @ self.move
        red = state.is_on_red_team(index)
        team = state.get_red_team_indices() if red else state.get_blue_team_indices()
        hidden = np.all([self.distance(state.get_agent_position(i)) > SIGHT_RANGE for i in team], 0)
        distance, left = self.distance(state.get_agent_position(index)), self.cells[:, 0] < state.get_walls().width // 2
        for e in self.p:
            position = state.get_agent_position(e)
            if position is not None:  # In sight.
                self.p[e] = self.at(position)
                continue
            # Every noise value is equally likely: a noisy distance only rules cells out.
            possible = (hidden & (np.abs(distance - state.get_agent_distances()[e]) <= SONAR_NOISE_RANGE // 2)
                        & (left == (red == state.get_agent_state(e).is_pacman)))
            # Nowhere left: it was eaten and is back at its start. If not there either: anywhere possible.
            p = next(p for p in (self.p[e] * possible, self.start[e] * possible, possible) if p.any())
            self.p[e] = p / p.sum()

    def sample(self, enemy):
        return tuple(int(v) for v in self.cells[np.random.choice(len(self.cells), p=self.p[enemy])])


class Team:
    """What the two agents share: the network, their roles, the enemies' map and a copy of the training env."""

    def __init__(self, checkpoint, color, simulations):
        config = config_copies(checkpoint.parent, "mcts_config")[-1]
        os.environ["PACMAN_CONFIG"] = str(config)  # The network's input size: read when model is imported.
        from model import Net

        torch.set_num_threads(1)
        self.net = Net()
        self.net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.net.eval()
        self.color, self.simulations = color, simulations
        config = load_yaml(config)
        self.max_steps, self.search = config["game"]["max_steps"], config["search"]

    def start(self, state):
        """Picks the roles, as at the first step of a training game."""
        from observation_builder import Team as Color, build_initial_observation

        self.total_food = max(state.get_red_food().count(), state.get_blue_food().count())
        any_role = np.ones(len(ROLES), dtype=np.int8)
        roles = self.policy(build_initial_observation(Color[self.color.upper()]), any_role, any_role)
        self.env = make("pacman_ctf", end_reward_only=True, max_steps=self.max_steps)
        game = self.env.unwrapped
        game.layout = Layout("contest", state.data.layout.layout_text)
        self.env.reset()
        # The enemies' roles are unknown: free, which allows every move.
        game.set_roles({a: "free" for a in game.possible_agents}
                       | {f"{self.color}_{i}": ROLES[r] for i, r in enumerate(roles)})
        enemies = state.get_blue_team_indices() if self.color == "red" else state.get_red_team_indices()
        self.enemies = EnemyMap(state, enemies)

    def set_state(self, state, index):
        """Puts the env at the contest's state, with agent index to move and the enemies at positions from the map."""
        self.enemies.update(state, index, first=state.data.timeleft == self.max_steps)
        game = self.env.unwrapped
        game.state = GameState()
        game.state.initialize(game.layout, len(game.possible_agents))
        new, old = game.state.data, state.data
        new.food.data, new.capsules = old.food.data, list(old.capsules)
        new.score, new.timeleft = old.score, old.timeleft
        for i, (a, b) in enumerate(zip(new.agent_states, old.agent_states)):
            position = self.enemies.sample(i) if i in self.enemies.p else state.get_agent_position(i)
            a.configuration = Configuration(position, a.configuration.direction)
            a.is_pacman, a.scared_timer = b.is_pacman, b.scared_timer
            a.num_carrying, a.num_returned = b.num_carrying, b.num_returned
        game.agents = game.possible_agents[index:] + game.possible_agents[:index]  # The turn order from here.
        game.agent_selection = game.agents[0]
        game._update_infos()

    def action(self, state, index, number):
        """The move of agent index, the team's agent number. state: its observation in the contest."""
        from observation_builder import Team as Color, build_observation
        from run_simulations import TEAMS, run_simulations

        self.set_state(state, index)
        game = self.env.unwrapped
        masks = {a: info["action_mask"] for a, info in game.infos.items()}
        x = {f"{t}_0": build_observation(game.observe(f"{t}_0"), Color[t.upper()], self.total_food, self.max_steps)
             for t in TEAMS}
        if not self.simulations:
            return ACTIONS[self.policy(x[f"{self.color}_0"], *(masks[f"{self.color}_{i}"] for i in range(2)))[number]]
        # The network plays the enemies too. The move: the most visited one.
        pi, *_ = run_simulations(self.net, self.env, x, masks, self.total_food, self.max_steps, self.simulations,
                                 (self.color,), self.search["gamma"], self.search["normalize_q"], self.net)
        return ACTIONS[int(np.argmax(pi[f"{self.color}_{number}"]))]

    def policy(self, x, *masks):
        """An action for each of the two agents, sampled from the network's policy."""
        from run_simulations import evaluate, sample

        return [sample(p) for p in evaluate(self.net, x, *masks)[0]]


class NetworkAgent(CaptureAgent):
    def __init__(self, index, team, number):
        """number: 0 or 1, the agent's place in its team."""
        super().__init__(index)
        self.team, self.number = team, number

    def register_initial_state(self, state):
        if self.number == 0:
            self.team.start(state)

    def choose_action(self, state):
        return self.team.action(state, self.index, self.number)
