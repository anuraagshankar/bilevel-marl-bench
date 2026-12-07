# Bilevel MARL Benchmark

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

Multi-agent environments for testing bilevel strategies. Every environment is a [PettingZoo `ParallelEnv`](https://pettingzoo.farama.org/api/parallel/).

## Environments

| Name | Based on | Changes |
|---|---|---|
| `combined_arms` | [MAgent2](https://magent2.farama.org/environments/combined_arms/) | Melee and ranged counts set per team |
| `battlefield` | [MAgent2](https://magent2.farama.org/environments/battlefield/) | Melee and ranged units, counts set per team |
| `football` | [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator) | Player roles set per team |
| `capture_the_flag` | [Melting Pot](https://github.com/google-deepmind/meltingpot) via [Shimmy](https://shimmy.farama.org/environments/meltingpot/) | Wide and long shooters, counts set per team |
| `king_of_the_hill` | [Melting Pot](https://github.com/google-deepmind/meltingpot) via [Shimmy](https://shimmy.farama.org/environments/meltingpot/) | Wide and long shooters, counts set per team |
| `pacman_ctf` | [Pacman Capture the Flag](https://github.com/aig-upf/pacman-contest) | Roles set per team |

## Installation

```bash
git clone https://github.com/anuraagshankar/bilevel-marl-bench.git
cd bilevel-marl-bench
pip install -e ".[all]"
```

Replace `all` with `magent`, `vmas` or `meltingpot` to install a single backend.

## Usage

```python
from bilevel_marl_bench import make

env = make("combined_arms", render_mode="human")
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

`render_mode`: `"human"` opens a window, `"rgb_array"` returns frames from `env.render()`, `None` (default) disables rendering.

### Combined arms

<p align="center">
  <img src="assets/combined_arms.png" width="360" alt="Combined arms">
</p>

```python
env = make("combined_arms", red_melee=2, red_ranged=3, blue_melee=3, blue_ranged=2)
```

Defaults are 45 melee and 36 ranged per team.

### Battlefield

<p align="center">
  <img src="assets/battlefield.png" width="360" alt="Battlefield">
</p>

```python
env = make("battlefield", red_melee=8, red_ranged=4, blue_melee=4, blue_ranged=8)
```

Combined arms units on battlefield's walled map. Defaults are 6 melee and 6 ranged per team.

### Football

<p align="center">
  <img src="assets/football.png" width="600" alt="Football">
</p>

```python
env = make("football", blue_roles={"gk": 1, "fwd": 2}, red_roles={"gk": 1, "def": 2})
```

Roles are `gk`, `def` and `fwd`. Defaults are one of each per team. Both teams are agents by default; pass `ai_blue_agents=True` or `ai_red_agents=True` to let VMAS's built-in AI control a team.

Players spawn by role: goalkeepers in the D, defenders in the middle third of their half, forwards in the third next to the centre line.

The fan in front of each player is its shooting zone: the player can shoot when the ball is inside it (the fan turns pink).

### Capture the flag

<p align="center">
  <img src="assets/capture_the_flag.png" width="360" alt="Capture the flag">
</p>

```python
env = make("capture_the_flag", red_wide=3, red_long=2, blue_wide=2, blue_long=3)
```

A team scores by bringing the enemy flag to its own base while its own flag is there.

Shooter types are `wide` (3×3 beam, fires every 2 steps) and `long` (6×1 beam, fires every 4 steps). Defaults are 2 of each per team, and both teams must be the same size. Each agent has one fire action, which shoots its own beam.

A beam paints the floor, damages dark grey walls and takes one health point from each opponent it hits. Agents standing on the enemy's colour cannot move until they fire, which repaints their own cell.

### King of the hill

<p align="center">
  <img src="assets/king_of_the_hill.png" width="360" alt="King of the hill">
</p>

```python
env = make("king_of_the_hill", red_wide=3, red_long=2, blue_wide=2, blue_long=3)
```

A team scores every step it holds the hill in the centre (80% painted in its colour). Shooter types and mechanics are as in capture the flag.

Both games take an optional `map_name`: `"default"` (the original map, used if omitted), `"open"` or `"cover"`.

### Pacman capture the flag

<p align="center">
  <img src="assets/pacman_ctf.png" width="480" alt="Pacman capture the flag">
</p>

```python
env = make("pacman_ctf", red_roles={"border": 1, "greedy": 1}, blue_roles={"deep": 1, "capped": 1}, attacker_food=5)
```

A team scores by eating food on the enemy side and bringing it back home. Agents move one at a time, as in the original game; each parallel step moves every agent once.

Roles are:
- `free`: no restrictions, as in the original game (the default).
- `border`: stays in the border zone, the home cells fewest moves from the enemy side (`border_fraction` of them, default 0.25), or on the enemy side.
- `deep`: stays in the deep zone, the rest of the home side.
- `greedy`: cannot return home until it carries `attacker_food` food (default 5, or all the food left).
- `capped`: cannot carry more than `attacker_food` food.

Defenders (`border` and `deep`) never eat food. Moves that break an agent's role become Stop. `infos[agent]["action_mask"]` marks the allowed actions.

`map_name` is `"default"` (used if omitted), `"tiny"`, `"open"`, `"alley"`, `"blox"`, `"crowded"`, `"distant"`, `"fast"`, `"jumbo"`, `"medium"`, `"office"`, `"strategic"`, `"test"`, or `"random"` (a new generated maze every reset, as in the original contest). Random maps are 34 x 18 by default; set another (width, height) with `map_size`, e.g. `map_size=(46, 25)`.

## Examples

```bash
python examples/random_rollout.py   # all environments
python examples/combined_arms.py    # combined arms with custom team composition
python examples/battlefield.py      # battlefield with custom team composition
python examples/football.py         # football with custom roles per team
python examples/capture_the_flag.py # capture the flag with custom shooter types per team
python examples/king_of_the_hill.py # king of the hill with custom shooter types per team
python examples/pacman_ctf.py       # pacman capture the flag with custom roles per team
```
