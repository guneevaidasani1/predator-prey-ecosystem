"""
agents.py — Predator Prey Adaptive Ecosystem
Defines the Sheep and Wolf agent data classes.

This file has NO machine learning in it.
It is purely the data structure and logic for each agent —
their state, energy, memory, and how they interact with the world.

The learning (PPO policy networks) lives in train.py.
Think of this file as the "body" of the agent.
train.py gives it the "brain".
"""

from dataclasses import dataclass, field
from typing import Tuple, List, Optional
import numpy as np


# ---------------------------------------------------------------------------
# Base Agent
# ---------------------------------------------------------------------------

@dataclass
class Agent:
    """
    Base class shared by Sheep and Wolf.
    Tracks everything about one agent that isn't the neural network.
    """

    agent_id: str                          # e.g. "sheep_3" or "wolf_1"
    position: Tuple[int, int]              # (row, col) on the grid
    energy: float                          # dies when this hits 0
    age: int = 0                           # steps lived — older = more experienced
    alive: bool = True
    episode_reward: float = 0.0            # cumulative reward this episode
    total_kills: int = 0                   # wolves only — sheep eaten lifetime
    total_eaten: int = 0                   # sheep only — grass eaten lifetime
    total_reproductions: int = 0           # how many offspring spawned
    last_action: int = 0                   # last action taken (0-4)
    steps_since_last_eat: int = 0          # hunger counter

    # Short memory: last N positions (used in analyse.py for trajectory plots)
    position_history: List[Tuple[int, int]] = field(default_factory=list)
    MAX_HISTORY: int = field(default=50, init=False, repr=False)

    def record_position(self):
        """Append current position to history, keep last MAX_HISTORY entries."""
        self.position_history.append(self.position)
        if len(self.position_history) > self.MAX_HISTORY:
            self.position_history.pop(0)

    def add_reward(self, r: float):
        self.episode_reward += r

    def reset_episode(self):
        """Called at the start of each new episode."""
        self.episode_reward = 0.0
        self.age = 0
        self.steps_since_last_eat = 0
        self.position_history.clear()

    def step_age(self):
        """Called once per step this agent is alive."""
        self.age += 1
        self.steps_since_last_eat += 1

    def is_hungry(self, threshold: int = 5) -> bool:
        """True if agent hasn't eaten in more than `threshold` steps."""
        return self.steps_since_last_eat > threshold

    def summary(self) -> str:
        return (
            f"{self.agent_id} | pos={self.position} | "
            f"energy={self.energy:.1f} | age={self.age} | "
            f"reward={self.episode_reward:.2f}"
        )


# ---------------------------------------------------------------------------
# Sheep
# ---------------------------------------------------------------------------

@dataclass
class Sheep(Agent):
    """
    Prey agent.

    Goal: eat grass, avoid wolves, reproduce.

    What it learns (via PPO in train.py):
      - Move toward grass-dense cells
      - Move away from wolf-dense cells
      - Balance exploration (find food) vs safety (avoid predators)
      - Recognise dangerous corners with no escape routes

    What it does NOT know at the start:
      - That wolves exist
      - That grass gives energy
      - That dying is bad
    All of this emerges purely from the reward signal.
    """

    # Sheep-specific config (mirrors constants in env.py)
    energy_gain_per_grass: float = 4.0
    energy_max: float = 30.0
    reproduce_threshold: float = 20.0
    starve_threshold: float = 0.0

    # Tracking
    grass_eaten_this_episode: int = 0
    times_near_wolf: int = 0           # how often a wolf was in its 5x5 window

    def eat_grass(self) -> float:
        """
        Call when sheep steps onto a grass cell.
        Returns the energy actually gained (capped at max).
        """
        gain = min(self.energy_gain_per_grass,
                   self.energy_max - self.energy)
        self.energy += gain
        self.grass_eaten_this_episode += 1
        self.total_eaten += 1
        self.steps_since_last_eat = 0
        return gain

    def can_reproduce(self) -> bool:
        return self.energy >= self.reproduce_threshold

    def reproduce(self) -> float:
        """
        Split energy with offspring.
        Returns the energy this agent retains after reproduction.
        """
        self.energy = self.energy / 2.0
        self.total_reproductions += 1
        return self.energy

    def is_starving(self) -> bool:
        return self.energy <= self.starve_threshold

    def mark_wolf_nearby(self):
        """Called by env when a wolf appears in this sheep's observation window."""
        self.times_near_wolf += 1

    def reset_episode(self):
        super().reset_episode()
        self.grass_eaten_this_episode = 0
        self.times_near_wolf = 0

    def stats(self) -> dict:
        return {
            "id": self.agent_id,
            "energy": round(self.energy, 2),
            "age": self.age,
            "grass_eaten": self.total_eaten,
            "reproductions": self.total_reproductions,
            "episode_reward": round(self.episode_reward, 2),
            "hunger_steps": self.steps_since_last_eat,
        }


# ---------------------------------------------------------------------------
# Wolf
# ---------------------------------------------------------------------------

@dataclass
class Wolf(Agent):
    """
    Predator agent.

    Goal: hunt sheep, cooperate with other wolves, reproduce.

    What it learns (via PPO in train.py):
      - Move toward sheep-dense cells
      - Coordinate flanking with other wolves (emerges — not programmed)
      - Target isolated sheep rather than herds (less contested reward)
      - Manage energy: don't waste steps on empty cells

    What it does NOT know at the start:
      - That sheep are food
      - That other wolves can help it hunt
      - That starvation is the failure mode
    """

    # Wolf-specific config
    energy_gain_per_kill: float = 20.0
    energy_max: float = 50.0
    reproduce_threshold: float = 30.0
    starve_threshold: float = 0.0

    # Tracking
    kills_this_episode: int = 0
    steps_hunting: int = 0             # steps spent chasing a sheep (sheep in view)
    cooperative_kills: int = 0         # kills where another wolf was on same cell

    def eat_sheep(self) -> float:
        """
        Call when wolf catches a sheep.
        Returns energy gained.
        """
        gain = min(self.energy_gain_per_kill,
                   self.energy_max - self.energy)
        self.energy += gain
        self.kills_this_episode += 1
        self.total_kills += 1
        self.steps_since_last_eat = 0
        return gain

    def can_reproduce(self) -> bool:
        return self.energy >= self.reproduce_threshold

    def reproduce(self) -> float:
        """Split energy with offspring."""
        self.energy = self.energy / 2.0
        self.total_reproductions += 1
        return self.energy

    def is_starving(self) -> bool:
        return self.energy <= self.starve_threshold

    def mark_cooperative_kill(self):
        """
        Call when another wolf is on the same cell during a kill.
        This is how we detect emergent cooperation in analyse.py.
        """
        self.cooperative_kills += 1

    def mark_hunting(self):
        """Call each step that a sheep is visible in this wolf's observation."""
        self.steps_hunting += 1

    def reset_episode(self):
        super().reset_episode()
        self.kills_this_episode = 0
        self.steps_hunting = 0

    def stats(self) -> dict:
        return {
            "id": self.agent_id,
            "energy": round(self.energy, 2),
            "age": self.age,
            "total_kills": self.total_kills,
            "kills_this_episode": self.kills_this_episode,
            "cooperative_kills": self.cooperative_kills,
            "reproductions": self.total_reproductions,
            "episode_reward": round(self.episode_reward, 2),
            "hunger_steps": self.steps_since_last_eat,
        }


# ---------------------------------------------------------------------------
# Agent Registry
# ---------------------------------------------------------------------------

class AgentRegistry:
    """
    Manages the full population of sheep and wolves.

    env.py uses this to:
      - Spawn new agents
      - Look up agents by ID
      - Get population snapshots for the visualiser and analyser

    It is a plain Python dict wrapper — no ML, no gym, no numpy.
    """

    def __init__(self, n_sheep: int = 20, n_wolves: int = 5):
        self.sheep: dict[str, Sheep] = {}
        self.wolves: dict[str, Wolf] = {}
        self._initialise(n_sheep, n_wolves)

    def _initialise(self, n_sheep: int, n_wolves: int):
        grid = 20  # default, overridden by env.py at runtime

        for i in range(n_sheep):
            sid = f"sheep_{i}"
            self.sheep[sid] = Sheep(
                agent_id=sid,
                position=(np.random.randint(grid), np.random.randint(grid)),
                energy=float(SHEEP_ENERGY_INIT),
            )

        for i in range(n_wolves):
            wid = f"wolf_{i}"
            self.wolves[wid] = Wolf(
                agent_id=wid,
                position=(np.random.randint(grid), np.random.randint(grid)),
                energy=float(WOLF_ENERGY_INIT),
            )

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def get(self, agent_id: str) -> Optional[Agent]:
        if agent_id.startswith("sheep"):
            return self.sheep.get(agent_id)
        return self.wolves.get(agent_id)

    def all_agents(self) -> List[Agent]:
        return list(self.sheep.values()) + list(self.wolves.values())

    def alive_sheep(self) -> List[Sheep]:
        return [s for s in self.sheep.values() if s.alive]

    def alive_wolves(self) -> List[Wolf]:
        return [w for w in self.wolves.values() if w.alive]

    # ------------------------------------------------------------------
    # Spawning
    # ------------------------------------------------------------------

    def spawn_sheep(self, position: Tuple[int, int]) -> Optional[Sheep]:
        """
        Find a dead sheep slot and revive it at position.
        Returns the new Sheep or None if pool is full.
        """
        for sid, sheep in self.sheep.items():
            if not sheep.alive:
                sheep.alive = True
                sheep.position = position
                sheep.energy = float(SHEEP_ENERGY_INIT)
                sheep.reset_episode()
                return sheep
        return None

    def spawn_wolf(self, position: Tuple[int, int]) -> Optional[Wolf]:
        """Find a dead wolf slot and revive it."""
        for wid, wolf in self.wolves.items():
            if not wolf.alive:
                wolf.alive = True
                wolf.position = position
                wolf.energy = float(WOLF_ENERGY_INIT)
                wolf.reset_episode()
                return wolf
        return None

    # ------------------------------------------------------------------
    # Population snapshots
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        """
        Returns a lightweight dict used by visualise.py every step
        to update the population graph.
        """
        return {
            "n_sheep":  len(self.alive_sheep()),
            "n_wolves": len(self.alive_wolves()),
            "avg_sheep_energy":  self._avg_energy(self.alive_sheep()),
            "avg_wolf_energy":   self._avg_energy(self.alive_wolves()),
            "avg_sheep_age":     self._avg_age(self.alive_sheep()),
            "avg_wolf_age":      self._avg_age(self.alive_wolves()),
            "total_wolf_kills":  sum(w.total_kills for w in self.alive_wolves()),
            "cooperative_kills": sum(w.cooperative_kills for w in self.alive_wolves()),
        }

    def _avg_energy(self, agents: list) -> float:
        if not agents:
            return 0.0
        return round(sum(a.energy for a in agents) / len(agents), 2)

    def _avg_age(self, agents: list) -> float:
        if not agents:
            return 0.0
        return round(sum(a.age for a in agents) / len(agents), 2)

    # ------------------------------------------------------------------
    # Episode reset
    # ------------------------------------------------------------------

    def reset_all(self, n_sheep: int, n_wolves: int, grid_size: int = 20):
        """
        Reset the whole population for a new episode.
        Called by env.py on reset().
        """
        for sheep in self.sheep.values():
            sheep.alive = False

        for wolf in self.wolves.values():
            wolf.alive = False

        # Revive the right number of each
        revived_sheep = 0
        for sheep in self.sheep.values():
            if revived_sheep >= n_sheep:
                break
            sheep.alive = True
            sheep.position = (
                np.random.randint(grid_size),
                np.random.randint(grid_size),
            )
            sheep.energy = float(SHEEP_ENERGY_INIT)
            sheep.reset_episode()
            revived_sheep += 1

        revived_wolves = 0
        for wolf in self.wolves.values():
            if revived_wolves >= n_wolves:
                break
            wolf.alive = True
            wolf.position = (
                np.random.randint(grid_size),
                np.random.randint(grid_size),
            )
            wolf.energy = float(WOLF_ENERGY_INIT)
            wolf.reset_episode()
            revived_wolves += 1

    def print_summary(self):
        """Print a readable population summary to the terminal."""
        sheep = self.alive_sheep()
        wolves = self.alive_wolves()
        print(f"\n{'='*50}")
        print(f"  Population: {len(sheep)} sheep | {len(wolves)} wolves")
        if sheep:
            print(f"  Sheep  — avg energy: {self._avg_energy(sheep):.1f} "
                  f"| avg age: {self._avg_age(sheep):.1f}")
        if wolves:
            total_kills = sum(w.total_kills for w in wolves)
            coop_kills  = sum(w.cooperative_kills for w in wolves)
            print(f"  Wolves — avg energy: {self._avg_energy(wolves):.1f} "
                  f"| avg age: {self._avg_age(wolves):.1f} "
                  f"| kills: {total_kills} "
                  f"| cooperative kills: {coop_kills}")
        print(f"{'='*50}\n")


# ---------------------------------------------------------------------------
# Energy init values referenced by AgentRegistry._initialise
# (mirrored from env.py to avoid circular imports)
# ---------------------------------------------------------------------------
SHEEP_ENERGY_INIT = 10
WOLF_ENERGY_INIT  = 15


# ---------------------------------------------------------------------------
# Smoke test — run directly to verify
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running agents.py smoke test...\n")

    registry = AgentRegistry(n_sheep=5, n_wolves=2)

    # Simulate a few interactions manually
    sheep = registry.alive_sheep()[0]
    wolf  = registry.alive_wolves()[0]

    print(f"Before: {sheep.summary()}")
    sheep.eat_grass()
    sheep.step_age()
    sheep.record_position()
    print(f"After eating: {sheep.summary()}")

    print(f"\nBefore: {wolf.summary()}")
    wolf.eat_sheep()
    wolf.step_age()
    wolf.mark_cooperative_kill()
    print(f"After kill: {wolf.summary()}")

    print("\nPopulation snapshot:")
    snap = registry.snapshot()
    for k, v in snap.items():
        print(f"  {k}: {v}")

    registry.print_summary()

    # Test spawn
    dead_sheep = registry.alive_sheep()[1]
    dead_sheep.alive = False
    new_sheep = registry.spawn_sheep(position=(5, 5))
    print(f"Spawned new sheep: {new_sheep.agent_id} at {new_sheep.position}")

    print("agents.py smoke test passed.")
    