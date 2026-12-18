
<p align="center">
 <img width="350px" src="docs/img/logo.png" align="center" alt="Level Based Foraging (LBF)" />
 <p align="center">A multi-agent reinforcement learning environment</p>
</p>

<!-- TABLE OF CONTENTS -->
<h1> Table of Contents </h1>

- [About The Project](#about-the-project)
- [Getting Started](#getting-started)
  - [Installation](#installation)
- [Usage](#usage)
  - [Observation Space](#observation-space)
  - [Action space](#action-space)
  - [Rewards](#rewards)
- [Human Play](#human-play)
- [Please Cite](#please-cite)
- [Contributing](#contributing)
- [Contact](#contact)


> [!CAUTION]
> The LBF environment was updated to support the new [Gymnasium](https://gymnasium.farama.org/) interface in replacement of the deprecated `gym=0.21` dependency (many thanks @LukasSchaefer). For backwards compatibility, please see [Gymnasium compatibility documentation](https://gymnasium.farama.org/content/gym_compatibility/) or use version v1.1.1 of the repository. The main changes to the interface are as follows:
> - `obss = env.reset()` --> `obss, info = env.reset()`
> - `obss, rewards, dones, info = env.step(actions)` --> `obss, rewards, done, truncated, info = env.step(actions)`
> - The `done` flag is now given as a single boolean value instead of a list of booleans.
> - You can give the reset function a particular seed with `obss, info = env.reset(seed=42)` to initialise a particular episode.


<!-- ABOUT THE PROJECT -->
# About The Project

This environment is a mixed cooperative-competitive game, which focuses on the coordination of the agents involved. Agents navigate a grid world and collect food by cooperating with other agents if needed.

<p align="center">
 <img width="450px" src="docs/img/lbf.gif" align="center" alt="Level Based Foraging (LBF) illustration" />
</p>

More specifically, agents are placed in the grid world, and each is assigned a level. Food is also randomly scattered, each having a level on its own. Agents can navigate the environment and can attempt to collect food placed next to them. The collection of food is successful only if the sum of the levels of the agents involved in loading is equal to or higher than the level of the food. Finally, agents are awarded points equal to the level of the food they helped collect, divided by their contribution (their level). The figures below show two states of the game, one that requires cooperation, and one more competitive.


While it may appear simple, this is a very challenging environment, requiring the cooperation of multiple agents while being competitive at the same time. In addition, the discount factor also necessitates speed for the maximisation of rewards. Each agent is only awarded points if it participates in the collection of food, and it has to balance between collecting low-levelled food on his own or cooperating in acquiring higher rewards. In situations with three or more agents, highly strategic decisions can be required, involving agents needing to choose with whom to cooperate. Another significant difficulty for RL algorithms is the sparsity of rewards, which causes slower learning.

This is a Python simulator for level based foraging. It is based on OpenAI's RL framework, with modifications for the multi-agent domain. The efficient implementation allows for thousands of simulation steps per second on a single thread, while the rendering capabilities allows humans to visualise agent actions. Our implementation can support different grid sizes or agent/food count. Also, game variants are implemented, such as cooperative mode (agents always need to cooperate) and shared reward (all agents always get the same reward), which is attractive as a credit assignment problem.



<!-- GETTING STARTED -->
# Getting Started

## Installation

Install using pip
```sh
pip install lbforaging
```
Or to ensure that you have the latest version:
```sh
git clone https://github.com/semitable/lb-foraging.git
cd lb-foraging
pip install -e .
```


<!-- USAGE EXAMPLES -->
# Usage

Create environments with the Gymnasium framework.
First import
```python
import gymnasium as gym
import lbforaging
```

Then create an environment:
```python
env = gym.make("Foraging-8x8-2p-1f-v3")
```

We offer a variety of environments using this template:
```
"Foraging{-2s IF PARTIALLY OBSERVABLE}-{GRID_SIZE}x{GRID_SIZE}-{PLAYER COUNT}p-{FOOD LOCATIONS}f{-coop IF COOPERATIVE MODE}-v3"
```
with grid sizes from 5 to 19, 2 to 9 players and 1 to 9 food locations. In the `-2s` environments agents only see the cells up to 2 steps away (`sight=2`), otherwise they see the whole grid. Episodes last at most 50 steps.

The same environments with the grid observation (see [Observation Space](#observation-space)) can be registered with
```python
lbforaging.register_grid_envs()
env = gym.make("Foraging-grid-8x8-2p-1f-v3")  # whole grid
env = gym.make("Foraging-grid-2s-8x8-2p-1f-v3")  # sight=2 (any sight up to the grid size)
```

But you can register your own variation using (change parameters as needed):
```python
from gymnasium import register

register(
    id="Foraging-{0}x{0}-{1}p-{2}f{3}-v3".format(s, p, f, "-coop" if c else ""),
    entry_point="lbforaging.foraging:ForagingEnv",
    kwargs={
        "players": p,
        "min_player_level": 1,
        "max_player_level": 3,
        "min_food_level": 1,
        "max_food_level": None,
        "field_size": (s, s),
        "max_num_food": f,
        "sight": s,
        "max_episode_steps": 50,
        "force_coop": c,
    },
)
```

Similarly to Gymnasium, but adapted to multi-agent settings, reset() and step() are defined as
```python
nobs, info = env.reset(seed=42)
nobs, nreward, terminated, truncated, info = env.step(actions)
```

Where n-obs and n-rewards contain N items (where N is the number of agents). The i'th element of each should be assigned to the i'th agent. `terminated` and `truncated` are single booleans shared by all agents, and `info` is a dictionary.



## Observation Space

Each agent gets its own observation, so `env.observation_space` is a `Tuple` with one space per agent. All values are `float32`.

By default, each agent observes a vector with the row, column and level of every food and agent it can see:
```
[food_row, food_col, food_level] * max_num_food + [self_row, self_col, self_level] + [agent_row, agent_col, agent_level] * (players - 1)
```
- Foods come first, ordered by row and then column. The observing agent itself always comes next, followed by the other agents it can see in index order. Unused slots (foods that were collected or are out of sight, agents out of sight) come last and are filled with `-1, -1, 0`.
- Positions are counted from the top-left corner of the agent's view: the `(2 * sight + 1) x (2 * sight + 1)` square centred on the agent, cut off at the edges of the grid. When agents see the whole grid (the environments without `-2s`), these are positions on the grid. Otherwise an agent sees itself at `(sight, sight)`, or closer to `(0, 0)` near the top and left edges.
- With `observe_agent_levels=False`, agent levels are left out and each agent takes two entries instead of three.

With `grid_observation=True` (the `Foraging-grid` environments), each agent observes an array of shape `(3, 2 * sight + 1, 2 * sight + 1)` centred on itself, with one layer for each of:
1. agents: the level of the agent in each cell (or 1 with `observe_agent_levels=False`), including the observing agent in the centre,
2. foods: the level of the food in each cell,
3. access: 1 if the cell is free, 0 if it is outside the grid or occupied by an agent or a food.

Cells outside the grid are 0 in all three layers.

## Action space

actions is a LIST of N INTEGERS (one of each agent) that should be executed in that step. The integers should correspond to the Enum below:

```python
class Action(Enum):
    NONE = 0
    NORTH = 1
    SOUTH = 2
    WEST = 3
    EAST = 4
    LOAD = 5
```
Valid actions can always be sampled like in a gym environment, using:
```python
env.action_space.sample() # [2, 3, 0, 1]
```
Also, ALL actions are valid. If an agent cannot move to a location or load, his action will be replaced with `NONE` automatically.

## Rewards

The rewards are calculated as follows. When one or more agents load a food, the food level is rewarded to the agents weighted with the level of each agent. Then the reward is normalised so that at the end, the sum of the rewards (if all foods have been picked-up) is one. 
If you prefer code:

```python
for a in adj_players: # the players that participated in loading the food
    a.reward = float(a.level * food) # higher-leveled agents contribute more and are rewarded more. 
    if self._normalize_reward:
        a.reward = a.reward / float(
            adj_player_level * self._food_spawned
        )  # normalize reward so that the final sum of rewards is one.
```


<!-- HUMAN PLAY SCRIPT -->
# Human Play

We also provide a simple script that allows you to play the environment as a human. This is useful for debugging and understanding the environment dynamics. To play the environment, run the following command:
```sh
python human_play.py --env <env_name>
```
where `<env_name>` is the name of the environment you want to play. For example, to play an LBF task with two agents and one food in a 8x8 grid, run:
```sh
python human_play.py --env Foraging-8x8-2p-1f-v3
```

Within the script, you can control a single agent at the time using the following keys:
- Arrow keys: move current agent up/ down/ left/ right
- L: load food
- K: load food and let agent keep loading (even if agent is swapped)
- SPACE: do nothing
- TAB: change the current agent (rotates through all agents)
- R: reset the environment and start a new episode
- H: show help
- D: display agent info (at every time step)
- ESC: exit


<!-- CITATION -->
# Please Cite
1. The paper that first uses this implementation of Level-based Foraging (LBF) and achieves state-of-the-art results:
```
@inproceedings{christianos2020shared,
  title={Shared Experience Actor-Critic for Multi-Agent Reinforcement Learning},
  author={Christianos, Filippos and Schäfer, Lukas and Albrecht, Stefano V},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year={2020}
}
```
2. A comperative evaluation of cooperative MARL algorithms and includes an introduction to this environment:
```
@inproceedings{papoudakis2021benchmarking,
   title={Benchmarking Multi-Agent Deep Reinforcement Learning Algorithms in Cooperative Tasks},
   author={Georgios Papoudakis and Filippos Christianos and Lukas Schäfer and Stefano V. Albrecht},
   booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks (NeurIPS)},
   year={2021},
   openreview = {https://openreview.net/forum?id=cIrPX-Sn5n},
}
```

<!-- CONTRIBUTING -->
# Contributing

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


<!-- CONTACT -->
# Contact

Filippos Christianos - f.christianos@ed.ac.uk

Project Link: [https://github.com/semitable/lb-foraging](https://github.com/semitable/lb-foraging)

