"""
env.py — Predator Prey Adaptive Ecosystem
Grid world environment built on PettingZoo AEC API.
"""

import numpy as np
import pygame
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector

GRID_SIZE         = 20
MAX_SHEEP         = 50
MAX_WOLVES        = 20
GRASS_REGROW_RATE = 0.03
GRASS_INIT_PROB   = 0.5

SHEEP_ENERGY_INIT  = 10
SHEEP_ENERGY_GAIN  = 4
SHEEP_ENERGY_MAX   = 30
SHEEP_REPRODUCE_E  = 20
SHEEP_STARVE_E     = 0

WOLF_ENERGY_INIT   = 15
WOLF_ENERGY_GAIN   = 20
WOLF_ENERGY_MAX    = 50
WOLF_REPRODUCE_E   = 30
WOLF_STARVE_E      = 0

LIVING_COST        = 1
OBS_RADIUS         = 2

R_SHEEP_EAT        = +1.0
R_SHEEP_REPRODUCE  = +2.0
R_SHEEP_STARVE     = -5.0
R_SHEEP_EATEN      = -5.0
R_SHEEP_STEP       = -0.01

R_WOLF_EAT        = +5.0
R_WOLF_REPRODUCE  = +3.0
R_WOLF_STARVE     = -5.0
R_WOLF_STEP       = -0.05

CELL_PX     = 28
COLOR_BG    = (20,  20,  20)
COLOR_GRASS = (50,  160, 60)
COLOR_DIRT  = (80,  60,  40)
COLOR_SHEEP = (210, 210, 255)
COLOR_WOLF  = (255, 90,  70)


class PredatorPreyEnv(AECEnv):

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "predator_prey_adaptive_ecosystem_v0",
        "is_parallelizable": True,
    }

    def __init__(self, n_sheep=20, n_wolves=5, render_mode=None, max_steps=2000):
        super().__init__()

        self.n_sheep     = n_sheep
        self.n_wolves    = n_wolves
        self.render_mode = render_mode
        self.max_steps   = max_steps

        self._sheep_ids = [f"sheep_{i}" for i in range(MAX_SHEEP)]
        self._wolf_ids  = [f"wolf_{i}"  for i in range(MAX_WOLVES)]
        self.possible_agents = self._sheep_ids + self._wolf_ids

        obs_shape = (2 * OBS_RADIUS + 1, 2 * OBS_RADIUS + 1, 3)
        self._obs_space = spaces.Box(low=0.0, high=1.0, shape=obs_shape, dtype=np.float32)
        self._act_space = spaces.Discrete(5)

        self.observation_spaces = {a: self._obs_space for a in self.possible_agents}
        self.action_spaces      = {a: self._act_space for a in self.possible_agents}

        self._screen = None
        self._clock  = None

    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        self.grid_grass = np.random.rand(GRID_SIZE, GRID_SIZE) < GRASS_INIT_PROB

        self.agents = (
            self._sheep_ids[:self.n_sheep] +
            self._wolf_ids[:self.n_wolves]
        )

        self.positions  = {}
        self.energies   = {}

        for a in self.agents:
            self.positions[a] = (
                np.random.randint(GRID_SIZE),
                np.random.randint(GRID_SIZE),
            )
            self.energies[a] = (
                SHEEP_ENERGY_INIT if a.startswith("sheep")
                else WOLF_ENERGY_INIT
            )

        self._last_agent_index = 0
        self.agent_selection  = self.agents[0] if self.agents else None

        self._pending_spawns = []

        self.rewards      = {a: 0.0   for a in self.agents}
        self._cumulative_rewards  = {a: 0.0   for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations  = {a: False for a in self.agents}
        self.infos        = {a: {}    for a in self.agents}

        self._step_count  = 0
        self.history = {"sheep": [], "wolves": [], "grass": []}

        observations = {a: self._observe(a) for a in self.agents}
        return observations, {}

    def _next_agent(self):
        if not self.agents:
            self.agent_selection = None
            return
            
        if self.agent_selection in self.agents:
            idx = self.agents.index(self.agent_selection)
            next_idx = (idx + 1) % len(self.agents)
        else:
            next_idx = getattr(self, "_last_agent_index", 0) % len(self.agents)
            
        # Wrap around detected - end of round! Add pending spawns safely!
        if next_idx == 0 and hasattr(self, '_pending_spawns') and self._pending_spawns:
            self.agents = self.agents + self._pending_spawns
            self._pending_spawns = []
            
        self.agent_selection = self.agents[next_idx]
        self._last_agent_index = next_idx

    def _was_dead_step(self, action):
        agent = self.agent_selection
        self.rewards[agent] = 0.0
        
        if agent in self.agents:
             self._last_agent_index = self.agents.index(agent)
             self.agents = [a for a in self.agents if a != agent]
             
        for d in [self.terminations, self.truncations, self.rewards, self.infos, self._cumulative_rewards]:
             if agent in d:
                 del d[agent]
                 
        self._next_agent()

    def step(self, action):
        agent = self.agent_selection

        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        x, y = self.positions[agent]
        MOVES = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        dx, dy = MOVES[int(action)]
        nx = (x + dx) % GRID_SIZE
        ny = (y + dy) % GRID_SIZE
        self.positions[agent] = (nx, ny)

        self.energies[agent] = max(0, self.energies[agent] - LIVING_COST)
        reward = (R_SHEEP_STEP if agent.startswith("sheep") else R_WOLF_STEP)

        if agent.startswith("sheep"):
            reward = self._sheep_interact(agent, nx, ny, reward)
        else:
            reward = self._wolf_interact(agent, nx, ny, reward)

        if self.energies[agent] <= SHEEP_STARVE_E:
            self.terminations[agent] = True
            reward = (R_SHEEP_STARVE if agent.startswith("sheep") else R_WOLF_STARVE)

        regrow = np.random.rand(GRID_SIZE, GRID_SIZE) < GRASS_REGROW_RATE
        self.grid_grass |= regrow

        self.rewards[agent]    = reward
        self._cumulative_rewards[agent] = self._cumulative_rewards.get(agent, 0.0) + reward

        self._step_count += 1
        if self._step_count >= self.max_steps:
            for a in self.agents:
                self.truncations[a] = True

        if self._step_count % 10 == 0:
            self.history["sheep"].append(
                sum(1 for a in self.agents if a.startswith("sheep"))
            )
            self.history["wolves"].append(
                sum(1 for a in self.agents if a.startswith("wolf"))
            )
            self.history["grass"].append(int(self.grid_grass.sum()))

        if agent in self.agents:
            self._last_agent_index = self.agents.index(agent)
            
        self._next_agent()

        if self.render_mode == "human":
            self.render()

    def _sheep_interact(self, agent, nx, ny, reward):
        if self.grid_grass[nx, ny]:
            self.grid_grass[nx, ny] = False
            gain = min(SHEEP_ENERGY_GAIN, SHEEP_ENERGY_MAX - self.energies[agent])
            self.energies[agent] += gain
            reward += R_SHEEP_EAT

        if self.energies[agent] >= SHEEP_REPRODUCE_E:
            new_id = self._spawn_agent("sheep")
            if new_id:
                self.energies[agent] = self.energies[agent] // 2
                reward += R_SHEEP_REPRODUCE

        return reward

    def _wolf_interact(self, agent, nx, ny, reward):
        sheep_here = [
            a for a in self.agents
            if a.startswith("sheep")
            and self.positions[a] == (nx, ny)
            and not self.terminations[a]
        ]

        if sheep_here:
            victim = sheep_here[0]
            self.terminations[victim] = True
            self.rewards[victim] = R_SHEEP_EATEN
            gain = min(WOLF_ENERGY_GAIN, WOLF_ENERGY_MAX - self.energies[agent])
            self.energies[agent] += gain
            reward += R_WOLF_EAT

        if self.energies[agent] >= WOLF_REPRODUCE_E:
            new_id = self._spawn_agent("wolf")
            if new_id:
                self.energies[agent] = self.energies[agent] // 2
                reward += R_WOLF_REPRODUCE

        return reward

    def _spawn_agent(self, species):
        pool   = self._sheep_ids if species == "sheep" else self._wolf_ids
        active = set(self.agents)

        for candidate in pool:
            if candidate not in active and candidate not in getattr(self, '_pending_spawns', []):
                if candidate not in self.terminations or self.terminations[candidate]:
                    self._pending_spawns.append(candidate)
                    self.positions[candidate] = (
                        np.random.randint(GRID_SIZE),
                        np.random.randint(GRID_SIZE),
                    )
                    self.energies[candidate] = (
                        SHEEP_ENERGY_INIT if species == "sheep" else WOLF_ENERGY_INIT
                    )
                    self.terminations[candidate] = False
                    self.truncations[candidate]  = False
                    self.rewards[candidate]      = 0.0
                    self.infos[candidate]        = {}
                    self._cumulative_rewards[candidate] = 0.0
                    return candidate

        return None

    def _observe(self, agent):
        if agent not in self.positions:
            return np.zeros(
                (2 * OBS_RADIUS + 1, 2 * OBS_RADIUS + 1, 3),
                dtype=np.float32,
            )

        cx, cy = self.positions[agent]
        window_size = 2 * OBS_RADIUS + 1
        obs = np.zeros((window_size, window_size, 3), dtype=np.float32)

        sheep_map = {}
        wolf_map  = {}
        for a in self.agents:
            if self.terminations.get(a, True):
                continue
            pos = self.positions[a]
            if a.startswith("sheep"):
                sheep_map[pos] = sheep_map.get(pos, 0) + 1
            else:
                wolf_map[pos]  = wolf_map.get(pos,  0) + 1

        for di in range(-OBS_RADIUS, OBS_RADIUS + 1):
            for dj in range(-OBS_RADIUS, OBS_RADIUS + 1):
                gi = (cx + di) % GRID_SIZE
                gj = (cy + dj) % GRID_SIZE
                oi = di + OBS_RADIUS
                oj = dj + OBS_RADIUS
                obs[oi, oj, 0] = float(self.grid_grass[gi, gj])
                obs[oi, oj, 1] = min(sheep_map.get((gi, gj), 0) / 3.0, 1.0)
                obs[oi, oj, 2] = min(wolf_map.get((gi,  gj), 0) / 3.0, 1.0)

        return obs

    def observe(self, agent):
        return self._observe(agent)

    def render(self):
        if self.render_mode is None:
            return

        if self._screen is None:
            pygame.init()
            pygame.display.set_caption("Predator Prey Adaptive Ecosystem")
            self._screen = pygame.display.set_mode(
                (GRID_SIZE * CELL_PX, GRID_SIZE * CELL_PX)
            )
            self._clock = pygame.time.Clock()

        self._screen.fill(COLOR_BG)

        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                color = COLOR_GRASS if self.grid_grass[x, y] else COLOR_DIRT
                pygame.draw.rect(
                    self._screen, color,
                    (y * CELL_PX, x * CELL_PX, CELL_PX - 1, CELL_PX - 1),
                )

        r = CELL_PX // 3
        for a in self.agents:
            if self.terminations.get(a, True):
                continue
            ax, ay = self.positions[a]
            color = COLOR_SHEEP if a.startswith("sheep") else COLOR_WOLF
            cx = ay * CELL_PX + CELL_PX // 2
            cy = ax * CELL_PX + CELL_PX // 2
            pygame.draw.circle(self._screen, color, (cx, cy), r)

        pygame.display.flip()
        self._clock.tick(20)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()

    def close(self):
        if self._screen is not None:
            pygame.quit()
            self._screen = None

    def population_counts(self):
        n_sheep  = sum(1 for a in self.agents if a.startswith("sheep"))
        n_wolves = sum(1 for a in self.agents if a.startswith("wolf"))
        n_grass  = int(self.grid_grass.sum())
        return n_sheep, n_wolves, n_grass


if __name__ == "__main__":
    print("Running smoke test with random actions...")
    env = PredatorPreyEnv(n_sheep=10, n_wolves=3, render_mode=None)
    obs, _ = env.reset(seed=42)

    for step in range(200):
        agent = env.agent_selection
        action = env.action_spaces[agent].sample()
        env.step(action)

        if step % 50 == 0:
            s, w, g = env.population_counts()
            print(f"  step {step:>4} | sheep: {s:>3}  wolves: {w:>2}  grass: {g:>4}")

        if not env.agents:
            print(f"  All agents dead at step {step}. Extinction event.")
            break

    print("Smoke test passed.")
    env.close()
