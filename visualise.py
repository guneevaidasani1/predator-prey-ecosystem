"""
visualise.py — Predator Prey Adaptive Ecosystem
Live visualisation of trained sheep and wolf policies.

What this file does:
  - Loads trained PPO models from /models
  - Runs the simulation in real time
  - Left window  (Pygame)     : the grid world — watch agents move, eat, hunt
  - Right window (Matplotlib) : live population graph updating every 10 steps

Run:
  python visualise.py                     — watch trained agents
  python visualise.py --random            — watch untrained (random) agents for comparison
  python visualise.py --speed fast        — faster simulation
  python visualise.py --speed slow        — step through slowly
  python visualise.py --episodes 5        — run 5 episodes then stop
"""

import os
import sys
import argparse
import numpy as np
import pygame
import matplotlib
matplotlib.use("TkAgg")          # use TkAgg so matplotlib window runs alongside pygame
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from stable_baselines3 import PPO

from env import (
    PredatorPreyEnv,
    GRID_SIZE,
    COLOR_BG,
    COLOR_GRASS,
    COLOR_DIRT,
    COLOR_SHEEP,
    COLOR_WOLF,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_DIR       = "models"
SHEEP_MODEL_PATH = os.path.join(MODELS_DIR, "sheep_ppo")
WOLF_MODEL_PATH  = os.path.join(MODELS_DIR, "wolf_ppo")

# ---------------------------------------------------------------------------
# Display config
# ---------------------------------------------------------------------------
CELL_PX       = 28           # pixels per grid cell
GRID_PX       = GRID_SIZE * CELL_PX    # total grid window size (560px)
FPS_FAST      = 30
FPS_NORMAL    = 15
FPS_SLOW      = 1
PLOT_INTERVAL = 10           # update population graph every N steps
MAX_HISTORY   = 500          # steps to show on the population graph

# Colours (RGB)
C_BG          = (15,  15,  15)
C_GRASS       = (50,  160,  60)
C_DIRT        = (70,   55,  35)
C_SHEEP       = (210, 210, 255)
C_WOLF        = (255,  90,  70)
C_ENERGY_HIGH = (80,  200,  80)
C_ENERGY_LOW  = (200,  80,  80)
C_TEXT        = (200, 200, 200)
C_PANEL       = (25,   25,  25)
C_BORDER      = (50,   50,  50)

FONT_SIZE_SM  = 14
FONT_SIZE_MD  = 18
FONT_SIZE_LG  = 22


# ---------------------------------------------------------------------------
# Pygame grid renderer
# ---------------------------------------------------------------------------

class GridRenderer:
    """
    Handles all Pygame drawing.
    Separated from the simulation loop so you can swap it out easily.
    """

    def __init__(self, speed: str = "normal"):
        pygame.init()
        pygame.display.set_caption("Predator Prey Adaptive Ecosystem")

        # Main grid + side panel
        self.panel_w  = 220
        self.screen_w = GRID_PX + self.panel_w
        self.screen_h = GRID_PX
        self.screen   = pygame.display.set_mode((self.screen_w, self.screen_h))
        self.clock    = pygame.time.Clock()

        self.font_sm  = pygame.font.SysFont("monospace", FONT_SIZE_SM)
        self.font_md  = pygame.font.SysFont("monospace", FONT_SIZE_MD)
        self.font_lg  = pygame.font.SysFont("monospace", FONT_SIZE_LG, bold=True)

        self.fps = {"fast": FPS_FAST, "normal": FPS_NORMAL, "slow": FPS_SLOW}[speed]

        # Trail system — remember last 8 positions of each agent for motion blur
        self.trails: dict[str, list] = {}

    def draw(self, env: PredatorPreyEnv, step: int, episode: int,
             n_sheep: int, n_wolves: int, mode: str):
        """Full frame draw. Called every simulation step."""
        self.screen.fill(C_BG)
        self._draw_grass(env)
        self._draw_trails()
        self._draw_agents(env)
        self._draw_panel(step, episode, n_sheep, n_wolves, env, mode)
        pygame.display.flip()
        self.clock.tick(self.fps)

    def _draw_grass(self, env: PredatorPreyEnv):
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                color = C_GRASS if env.grid_grass[x, y] else C_DIRT
                pygame.draw.rect(
                    self.screen, color,
                    (y * CELL_PX, x * CELL_PX, CELL_PX - 1, CELL_PX - 1),
                )

    def _draw_agents(self, env: PredatorPreyEnv):
        r = CELL_PX // 3

        for agent in env.agents:
            if env.terminations.get(agent, True):
                continue

            ax, ay  = env.positions[agent]
            cx      = ay * CELL_PX + CELL_PX // 2
            cy      = ax * CELL_PX + CELL_PX // 2
            is_wolf = agent.startswith("wolf")
            color   = C_WOLF if is_wolf else C_SHEEP

            # Update trail
            if agent not in self.trails:
                self.trails[agent] = []
            self.trails[agent].append((cx, cy))
            if len(self.trails[agent]) > 8:
                self.trails[agent].pop(0)

            # Energy bar above agent
            energy     = env.energies.get(agent, 0)
            energy_max = 50.0 if is_wolf else 30.0
            energy_pct = min(energy / energy_max, 1.0)
            bar_w      = CELL_PX - 4
            bar_h      = 3
            bar_x      = ay * CELL_PX + 2
            bar_y      = ax * CELL_PX - 5
            bar_color  = self._energy_color(energy_pct)
            pygame.draw.rect(self.screen, (50, 50, 50),
                             (bar_x, bar_y, bar_w, bar_h))
            pygame.draw.rect(self.screen, bar_color,
                             (bar_x, bar_y, int(bar_w * energy_pct), bar_h))

            # Agent circle — wolves are slightly larger
            draw_r = r + 2 if is_wolf else r
            pygame.draw.circle(self.screen, color, (cx, cy), draw_r)

            # Wolf: outline ring to make them more visible
            if is_wolf:
                pygame.draw.circle(self.screen, (255, 160, 100),
                                   (cx, cy), draw_r, 1)

    def _draw_trails(self):
        """Faint motion trail behind each agent — helps you see movement patterns."""
        for agent_id, positions in self.trails.items():
            is_wolf = agent_id.startswith("wolf")
            base    = C_WOLF if is_wolf else C_SHEEP
            for i, (tx, ty) in enumerate(positions[:-1]):
                alpha = int(60 * (i / len(positions)))
                color = (
                    min(base[0], alpha + 20),
                    min(base[1], alpha + 20),
                    min(base[2], alpha + 20),
                )
                pygame.draw.circle(self.screen, color, (tx, ty), 3)

    def _draw_panel(self, step: int, episode: int,
                    n_sheep: int, n_wolves: int,
                    env: PredatorPreyEnv, mode: str):
        """Right-hand info panel."""
        px = GRID_PX + 10
        py = 15

        def text(msg, y_offset, font=None, color=C_TEXT):
            font = font or self.font_sm
            surf = font.render(msg, True, color)
            self.screen.blit(surf, (px, y_offset))

        # Panel background
        pygame.draw.rect(self.screen, C_PANEL,
                         (GRID_PX, 0, self.panel_w, self.screen_h))
        pygame.draw.line(self.screen, C_BORDER,
                         (GRID_PX, 0), (GRID_PX, self.screen_h), 1)

        # Title
        text("PPAE", py, self.font_lg, C_TEXT)
        py += 30

        # Mode badge
        mode_color = (80, 180, 80) if mode == "trained" else (180, 120, 50)
        mode_label = "TRAINED" if mode == "trained" else "RANDOM"
        pygame.draw.rect(self.screen, mode_color,
                         (px, py, self.panel_w - 20, 22), border_radius=4)
        surf = self.font_sm.render(mode_label, True, (15, 15, 15))
        self.screen.blit(surf, (px + 6, py + 4))
        py += 34

        # Step / episode
        text(f"Episode : {episode}", py)
        py += 20
        text(f"Step    : {step}", py)
        py += 28

        # Population counts with coloured bullets
        pygame.draw.circle(self.screen, C_SHEEP, (px + 6, py + 6), 5)
        text(f"  Sheep  : {n_sheep:>3}", py, color=C_SHEEP)
        py += 22
        pygame.draw.circle(self.screen, C_WOLF, (px + 6, py + 6), 5)
        text(f"  Wolves : {n_wolves:>3}", py, color=C_WOLF)
        py += 28

        # Grass coverage
        grass_pct = int(env.grid_grass.sum() / (GRID_SIZE * GRID_SIZE) * 100)
        text(f"Grass   : {grass_pct:>3}%", py)
        py += 28

        # Average energy
        sheep_agents = [a for a in env.agents if a.startswith("sheep")]
        wolf_agents  = [a for a in env.agents if a.startswith("wolf")]

        if sheep_agents:
            avg_se = np.mean([env.energies[a] for a in sheep_agents])
            text(f"Avg sheep E: {avg_se:.1f}", py)
        py += 20
        if wolf_agents:
            avg_we = np.mean([env.energies[a] for a in wolf_agents])
            text(f"Avg wolf  E: {avg_we:.1f}", py)
        py += 32

        # Legend
        text("─── legend ───", py, color=(80, 80, 80))
        py += 20
        pygame.draw.rect(self.screen, C_GRASS,
                         (px, py, 14, 14))
        text("  grass", py)
        py += 20
        pygame.draw.rect(self.screen, C_DIRT,
                         (px, py, 14, 14))
        text("  bare soil", py)
        py += 20
        pygame.draw.circle(self.screen, C_SHEEP, (px + 7, py + 7), 6)
        text("  sheep", py)
        py += 20
        pygame.draw.circle(self.screen, C_WOLF, (px + 7, py + 7), 7)
        text("  wolf", py)
        py += 28

        # Controls hint
        text("─── controls ───", py, color=(80, 80, 80))
        py += 20
        text("Q : quit", py, color=(100, 100, 100))
        py += 18
        text("R : restart ep", py, color=(100, 100, 100))
        py += 18
        text("P : pause", py, color=(100, 100, 100))

    def _energy_color(self, pct: float):
        """Interpolate green→red based on energy percentage."""
        r = int(C_ENERGY_LOW[0] * (1 - pct) + C_ENERGY_HIGH[0] * pct)
        g = int(C_ENERGY_LOW[1] * (1 - pct) + C_ENERGY_HIGH[1] * pct)
        b = int(C_ENERGY_LOW[2] * (1 - pct) + C_ENERGY_HIGH[2] * pct)
        return (r, g, b)

    def handle_events(self) -> str:
        """
        Returns:
          "quit"    — user closed window or pressed Q
          "restart" — user pressed R
          "pause"   — user pressed P (caller handles toggle)
          "ok"      — nothing special
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return "quit"
                if event.key == pygame.K_r:
                    return "restart"
                if event.key == pygame.K_p:
                    return "pause"
        return "ok"

    def close(self):
        pygame.quit()


# ---------------------------------------------------------------------------
# Matplotlib population graph
# ---------------------------------------------------------------------------

class PopulationGraph:
    """
    Live matplotlib window showing population counts over time.
    Updates every PLOT_INTERVAL steps.
    Runs as a non-blocking plt.pause() call — no threads needed.
    """

    def __init__(self):
        self.sheep_hist  = []
        self.wolf_hist   = []
        self.grass_hist  = []
        self.step_hist   = []

        plt.ion()
        self.fig, (self.ax1, self.ax2) = plt.subplots(
            2, 1, figsize=(7, 5), facecolor="#111111"
        )
        self.fig.suptitle(
            "Population dynamics", color="white", fontsize=13, fontweight="500"
        )
        self._style_ax(self.ax1)
        self._style_ax(self.ax2)
        self.ax1.set_ylabel("Population", color="gray")
        self.ax2.set_ylabel("Grass cells", color="gray")
        self.ax2.set_xlabel("Simulation step", color="gray")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show(block=False)

    def _style_ax(self, ax):
        ax.set_facecolor("#1a1a1a")
        ax.tick_params(colors="gray")
        ax.spines["bottom"].set_color("#444")
        ax.spines["left"].set_color("#444")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def update(self, step: int, n_sheep: int, n_wolves: int, n_grass: int):
        self.step_hist.append(step)
        self.sheep_hist.append(n_sheep)
        self.wolf_hist.append(n_wolves)
        self.grass_hist.append(n_grass)

        # Keep only last MAX_HISTORY points so the graph doesn't slow down
        if len(self.step_hist) > MAX_HISTORY:
            self.step_hist  = self.step_hist[-MAX_HISTORY:]
            self.sheep_hist = self.sheep_hist[-MAX_HISTORY:]
            self.wolf_hist  = self.wolf_hist[-MAX_HISTORY:]
            self.grass_hist = self.grass_hist[-MAX_HISTORY:]

        self.ax1.clear()
        self.ax2.clear()
        self._style_ax(self.ax1)
        self._style_ax(self.ax2)

        self.ax1.plot(self.step_hist, self.sheep_hist,
                      color="#6abf6a", linewidth=1.5, label=f"sheep ({n_sheep})")
        self.ax1.plot(self.step_hist, self.wolf_hist,
                      color="#e05a3a", linewidth=1.5, label=f"wolves ({n_wolves})")
        self.ax1.legend(loc="upper left", fontsize=9,
                        facecolor="#222", edgecolor="#444",
                        labelcolor="white")
        self.ax1.set_ylabel("Population", color="gray", fontsize=9)

        self.ax2.plot(self.step_hist, self.grass_hist,
                      color="#4aaa4a", linewidth=1.2, alpha=0.8)
        self.ax2.set_ylabel("Grass cells", color="gray", fontsize=9)
        self.ax2.set_xlabel("Simulation step", color="gray", fontsize=9)

        self.fig.canvas.draw()
        plt.pause(0.001)    # non-blocking update

    def close(self):
        plt.ioff()
        plt.close(self.fig)


# ---------------------------------------------------------------------------
# Action selector — trained vs random
# ---------------------------------------------------------------------------

def get_action(agent: str, env: PredatorPreyEnv,
               sheep_model, wolf_model,
               mode: str) -> int:
    """
    Returns an integer action (0-4) for the given agent.
    mode="trained"  → use loaded PPO model
    mode="random"   → uniform random (baseline comparison)
    """
    if mode == "random":
        return np.random.randint(5)

    # Build stacked global observation expected by models trained in PettingZooGymWrapper
    parts = []
    zero_obs = np.zeros((5, 5, 3), dtype=np.float32)
    for a in env.possible_agents:
        if a in env.agents:
            parts.append(env.observe(a).flatten())
        else:
            parts.append(zero_obs.flatten())
    global_obs = np.concatenate(parts).astype(np.float32)

    agent_idx = env.possible_agents.index(agent)

    if agent.startswith("sheep") and sheep_model is not None:
        actions, _ = sheep_model.predict(global_obs, deterministic=False)
        return int(actions[agent_idx])
    elif agent.startswith("wolf") and wolf_model is not None:
        actions, _ = wolf_model.predict(global_obs, deterministic=False)
        return int(actions[agent_idx])

    return np.random.randint(5)    # fallback


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------

def run_visualisation(
    mode:     str = "trained",
    speed:    str = "normal",
    episodes: int = 999,
):
    """
    Runs the full live visualisation.

    mode    : "trained" or "random"
    speed   : "fast", "normal", or "slow"
    episodes: how many episodes to run before stopping (default: run forever)
    """

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    sheep_model = None
    wolf_model  = None

    if mode == "trained":
        if not os.path.exists(SHEEP_MODEL_PATH + ".zip"):
            print(f"No trained models found at {SHEEP_MODEL_PATH}.zip")
            print("Run:  python train.py  first, then come back here.")
            sys.exit(1)

        print("Loading sheep model...")
        sheep_model = PPO.load(SHEEP_MODEL_PATH)
        print("Loading wolf model...")
        wolf_model  = PPO.load(WOLF_MODEL_PATH)
        print("Models loaded. Starting visualisation.\n")
    else:
        print("Running with RANDOM actions — no trained models needed.")
        print("Use this to see how dumb untrained agents look vs trained ones.\n")

    # ------------------------------------------------------------------
    # Create environment and renderers
    # ------------------------------------------------------------------
    env      = PredatorPreyEnv(n_sheep=20, n_wolves=5, render_mode=None)
    renderer = GridRenderer(speed=speed)
    graph    = PopulationGraph()

    # ------------------------------------------------------------------
    # Episode loop
    # ------------------------------------------------------------------
    episode_num = 0
    paused      = False

    try:
        while episode_num < episodes:
            obs_dict, _ = env.reset()
            episode_num += 1
            step = 0

            print(f"Episode {episode_num} starting...")

            while env.agents:
                # Handle keyboard events
                event = renderer.handle_events()
                if event == "quit":
                    raise KeyboardInterrupt
                if event == "restart":
                    print("  Restarting episode...")
                    break
                if event == "pause":
                    paused = not paused
                    print("  Paused." if paused else "  Resumed.")

                if paused:
                    renderer.clock.tick(5)
                    continue

                # --- Step all agents ---
                # We iterate through agents in the AEC order
                agent = env.agent_selection

                if agent in obs_dict:
                    obs = obs_dict[agent]
                else:
                    obs = env.observe(agent)

                action = get_action(agent, env, sheep_model, wolf_model, mode)
                env.step(action)

                # Collect new observation for next time this agent acts
                if env.agents:
                    next_agent = env.agent_selection
                    obs_dict[next_agent] = env.observe(next_agent)

                step += 1
                n_sheep, n_wolves, n_grass = env.population_counts()

                # --- Draw grid every step ---
                renderer.draw(
                    env, step, episode_num,
                    n_sheep, n_wolves, mode
                )

                # --- Update population graph every N steps ---
                if step % PLOT_INTERVAL == 0:
                    graph.update(step, n_sheep, n_wolves, n_grass)

                # --- Extinction check ---
                if n_wolves == 0:
                    print(f"  Wolves extinct at step {step}! "
                          f"Sheep population: {n_sheep}")
                    _pause_on_extinction(renderer, "Wolves extinct", 2.0)
                    break

                if n_sheep == 0:
                    print(f"  Sheep extinct at step {step}! "
                          f"Wolf population: {n_wolves}")
                    _pause_on_extinction(renderer, "Sheep extinct", 2.0)
                    break

            print(f"  Episode {episode_num} ended at step {step} | "
                  f"sheep: {n_sheep}  wolves: {n_wolves}")

    except KeyboardInterrupt:
        print("\nVisualisation stopped.")

    finally:
        renderer.close()
        graph.close()
        env.close()
        print("Done.")


def _pause_on_extinction(renderer: GridRenderer,
                          message: str,
                          seconds: float):
    """Flash an extinction message on screen, then continue."""
    font  = pygame.font.SysFont("monospace", 28, bold=True)
    surf  = font.render(message, True, (255, 80, 80))
    rect  = surf.get_rect(center=(GRID_PX // 2, GRID_PX // 2))

    start = pygame.time.get_ticks()
    while (pygame.time.get_ticks() - start) < int(seconds * 1000):
        renderer.handle_events()
        renderer.screen.blit(surf, rect)
        pygame.display.flip()
        renderer.clock.tick(10)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualise the Predator Prey Adaptive Ecosystem"
    )
    parser.add_argument(
        "--random", action="store_true",
        help="Use random actions instead of trained models"
    )
    parser.add_argument(
        "--speed", choices=["fast", "normal", "slow"], default="normal",
        help="Simulation speed (default: normal)"
    )
    parser.add_argument(
        "--episodes", type=int, default=999,
        help="Number of episodes to run (default: run forever)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_visualisation(
        mode     = "random" if args.random else "trained",
        speed    = args.speed,
        episodes = args.episodes,
    )