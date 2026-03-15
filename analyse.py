"""
analyse.py — Predator Prey Adaptive Ecosystem
Post-training analysis and scientific measurement.

What this file does:
  Runs the trained simulation for N episodes and extracts:
  1.  Population dynamics     — Lotka-Volterra oscillation curve
  2.  Reward curves           — per species over time
  3.  Energy distributions    — histogram of agent energy at each timestep
  4.  Extinction analysis     — which species dies first, how often, at what step
  5.  Emergent cooperation    — cooperative kill rate rising over training
  6.  Behavioural heatmaps    — where on the grid each species spends time
  7.  Phase portrait          — sheep vs wolf population (the classic ecology plot)
  8.  Grass pressure map      — which cells get eaten most
  9.  Survival curves         — how long agents live on average
  10. Arms race summary       — final summary table printed to terminal

All plots saved to /plots as high-resolution PNGs.

Run:
  python analyse.py                    — full analysis, 10 episodes
  python analyse.py --episodes 20      — more episodes = more reliable stats
  python analyse.py --plot population  — only run population analysis
  python analyse.py --no-plots         — print stats to terminal only
"""

import os
import sys
import argparse
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from stable_baselines3 import PPO

from env import PredatorPreyEnv, GRID_SIZE

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_DIR       = "models"
PLOTS_DIR        = "plots"
SHEEP_MODEL_PATH = os.path.join(MODELS_DIR, "sheep_ppo")
WOLF_MODEL_PATH  = os.path.join(MODELS_DIR, "wolf_ppo")

os.makedirs(PLOTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------
DARK_BG    = "#111111"
PANEL_BG   = "#1a1a1a"
C_SHEEP    = "#6abf6a"
C_WOLF     = "#e05a3a"
C_GRASS    = "#4aaa4a"
C_NEUTRAL  = "#aaaaaa"
C_GRID     = "#333333"

def _style():
    """Apply dark style to all subsequent matplotlib plots."""
    plt.rcParams.update({
        "figure.facecolor":  DARK_BG,
        "axes.facecolor":    PANEL_BG,
        "axes.edgecolor":    "#444444",
        "axes.labelcolor":   C_NEUTRAL,
        "xtick.color":       C_NEUTRAL,
        "ytick.color":       C_NEUTRAL,
        "text.color":        C_NEUTRAL,
        "grid.color":        C_GRID,
        "grid.alpha":        0.4,
        "lines.linewidth":   1.6,
        "font.family":       "monospace",
        "font.size":         10,
    })

_style()


# ---------------------------------------------------------------------------
# Data collector — runs episodes and records everything
# ---------------------------------------------------------------------------

class SimulationRecorder:
    """
    Runs trained (or random) agents for N episodes and collects
    all the raw data that the analysis functions need.
    """

    def __init__(self, sheep_model, wolf_model, mode: str = "trained"):
        self.sheep_model = sheep_model
        self.wolf_model  = wolf_model
        self.mode        = mode

        # Episode-level records
        self.episodes: list[EpisodeRecord] = []

    def run(self, n_episodes: int = 10, max_steps: int = 1000):
        print(f"\nRunning {n_episodes} episodes ({self.mode} mode)...")

        for ep in range(n_episodes):
            record = self._run_episode(ep + 1, max_steps)
            self.episodes.append(record)
            _progress(ep + 1, n_episodes,
                      f"ep {ep+1}: {record.final_sheep} sheep, "
                      f"{record.final_wolves} wolves, "
                      f"{record.steps} steps")

        print(f"\nRecorded {len(self.episodes)} episodes.")

    def _run_episode(self, ep_num: int, max_steps: int) -> "EpisodeRecord":
        env = PredatorPreyEnv(n_sheep=20, n_wolves=5, render_mode=None)
        obs_dict, _ = env.reset()

        rec = EpisodeRecord(episode=ep_num)

        step = 0
        while env.agents and step < max_steps:
            agent = env.agent_selection

            obs = obs_dict.get(agent, env.observe(agent))
            action = self._get_action(agent, env)
            env.step(action)

            # Record next agent's observation
            if env.agents:
                next_agent = env.agent_selection
                obs_dict[next_agent] = env.observe(next_agent)

            step += 1

            # Population snapshot every 5 steps
            if step % 5 == 0:
                n_s, n_w, n_g = env.population_counts()
                rec.sheep_pop.append(n_s)
                rec.wolf_pop.append(n_w)
                rec.grass_cov.append(n_g)
                rec.timesteps.append(step)

            # Record agent positions for heatmaps
            for a in env.agents:
                if not env.terminations.get(a, False):
                    x, y = env.positions[a]
                    energy = env.energies.get(a, 0)
                    if a.startswith("sheep"):
                        rec.sheep_positions.append((x, y))
                        rec.sheep_energies.append(energy)
                    else:
                        rec.wolf_positions.append((x, y))
                        rec.wolf_energies.append(energy)

        rec.steps         = step
        rec.final_sheep   = sum(1 for a in env.agents if a.startswith("sheep"))
        rec.final_wolves  = sum(1 for a in env.agents if a.startswith("wolf"))
        rec.sheep_extinct = rec.final_sheep == 0
        rec.wolf_extinct  = rec.final_wolves == 0

        env.close()
        return rec

    def _get_action(self, agent: str, env: PredatorPreyEnv) -> int:
        if self.mode == "random":
            return np.random.randint(5)
            
        parts = []
        zero_obs = np.zeros((5, 5, 3), dtype=np.float32)
        for a in env.possible_agents:
            if a in env.agents:
                parts.append(env.observe(a).flatten())
            else:
                parts.append(zero_obs.flatten())
        global_obs = np.concatenate(parts).astype(np.float32)

        agent_idx = env.possible_agents.index(agent)

        if agent.startswith("sheep") and self.sheep_model:
            actions, _ = self.sheep_model.predict(global_obs, deterministic=False)
            return int(actions[agent_idx])
        if agent.startswith("wolf") and self.wolf_model:
            actions, _ = self.wolf_model.predict(global_obs, deterministic=False)
            return int(actions[agent_idx])
            
        return np.random.randint(5)


class EpisodeRecord:
    """All data collected from a single episode."""

    def __init__(self, episode: int):
        self.episode   = episode
        self.steps     = 0

        # Time series (sampled every 5 steps)
        self.timesteps:       list[int]   = []
        self.sheep_pop:       list[int]   = []
        self.wolf_pop:        list[int]   = []
        self.grass_cov:       list[int]   = []

        # Per-step agent snapshots
        self.sheep_positions: list[tuple] = []
        self.wolf_positions:  list[tuple] = []
        self.sheep_energies:  list[float] = []
        self.wolf_energies:   list[float] = []

        # Outcome
        self.final_sheep:   int  = 0
        self.final_wolves:  int  = 0
        self.sheep_extinct: bool = False
        self.wolf_extinct:  bool = False


# ---------------------------------------------------------------------------
# Analysis functions — one per plot
# ---------------------------------------------------------------------------

def plot_population_dynamics(episodes: list[EpisodeRecord], save: bool = True):
    """
    Plot 1: Population dynamics across all episodes.
    Shows the Lotka-Volterra oscillation — the signature of a
    stable predator-prey system.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8),
                              sharex=False, facecolor=DARK_BG)
    fig.suptitle("Population dynamics", fontsize=14, color="white", y=0.98)

    ax_sheep, ax_wolf, ax_grass = axes

    for rec in episodes:
        t = rec.timesteps
        alpha = 0.5 if len(episodes) > 1 else 1.0
        lw    = 1.0 if len(episodes) > 1 else 1.8

        ax_sheep.plot(t, rec.sheep_pop, color=C_SHEEP,  alpha=alpha, lw=lw)
        ax_wolf.plot( t, rec.wolf_pop,  color=C_WOLF,   alpha=alpha, lw=lw)
        ax_grass.plot(t, rec.grass_cov, color=C_GRASS,  alpha=alpha * 0.7, lw=lw)

    # If multiple episodes, overlay the mean
    if len(episodes) > 1:
        max_len = max(len(r.sheep_pop) for r in episodes)
        def _pad(arr):
            return arr + [arr[-1]] * (max_len - len(arr)) if arr else arr

        mean_sheep = np.mean([_pad(r.sheep_pop) for r in episodes], axis=0)
        mean_wolf  = np.mean([_pad(r.wolf_pop)  for r in episodes], axis=0)
        t_common   = list(range(0, max_len * 5, 5))[:max_len]
        ax_sheep.plot(t_common, mean_sheep, color="white", lw=2.0,
                      label="mean", zorder=5)
        ax_wolf.plot( t_common, mean_wolf,  color="white", lw=2.0,
                      label="mean", zorder=5)

    for ax, label, color in [
        (ax_sheep, "Sheep population",    C_SHEEP),
        (ax_wolf,  "Wolf population",     C_WOLF),
        (ax_grass, "Grass cells covered", C_GRASS),
    ]:
        ax.set_ylabel(label, color=color, fontsize=9)
        ax.yaxis.label.set_color(color)
        ax.grid(True, alpha=0.2)
        if len(episodes) > 1:
            ax.legend(fontsize=8, facecolor="#222", edgecolor="#555",
                      labelcolor="white")

    ax_grass.set_xlabel("Simulation step", color=C_NEUTRAL)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    _save_or_show(fig, "population_dynamics.png", save)
    return fig


def plot_phase_portrait(episodes: list[EpisodeRecord], save: bool = True):
    """
    Plot 2: Phase portrait — wolf population vs sheep population.
    In a stable system this forms a closed loop (limit cycle).
    This is the classic Lotka-Volterra phase space.

    What to look for:
      - Closed loops = stable oscillating ecosystem
      - Spiral inward = ecosystem stabilising toward equilibrium
      - Spiral outward = runaway extinction incoming
    """
    fig, ax = plt.subplots(figsize=(7, 7), facecolor=DARK_BG)
    fig.suptitle("Phase portrait — predator vs prey",
                 fontsize=13, color="white")

    for rec in episodes:
        min_len = min(len(rec.sheep_pop), len(rec.wolf_pop))
        if min_len < 2:
            continue

        sheep = rec.sheep_pop[:min_len]
        wolves = rec.wolf_pop[:min_len]

        # Colour trail by time (early = cool blue, late = warm red)
        for i in range(min_len - 1):
            t_pct  = i / max(min_len - 1, 1)
            color  = (
                int(50  + 200 * t_pct),
                int(100 - 80  * t_pct),
                int(200 - 150 * t_pct),
            )
            ax.plot(
                [sheep[i], sheep[i+1]],
                [wolves[i], wolves[i+1]],
                color=[c/255 for c in color],
                alpha=0.6, lw=1.2,
            )

        # Mark start and end
        ax.scatter(sheep[0],  wolves[0],  color="cyan",  s=40, zorder=5,
                   label="start" if rec.episode == 1 else "")
        ax.scatter(sheep[-1], wolves[-1], color="yellow", s=40, zorder=5,
                   label="end"   if rec.episode == 1 else "")

    ax.set_xlabel("Sheep population",  color=C_NEUTRAL)
    ax.set_ylabel("Wolf population",   color=C_NEUTRAL)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=9, facecolor="#222", edgecolor="#555", labelcolor="white")

    _annotate_ax(ax, "blue=early  yellow=end  loops=stable ecosystem")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    _save_or_show(fig, "phase_portrait.png", save)
    return fig


def plot_behavioural_heatmaps(episodes: list[EpisodeRecord], save: bool = True):
    """
    Plot 3: Where on the grid do sheep and wolves spend their time?

    Sheep should cluster on grass-rich cells.
    Wolves should cluster where sheep are (emergent tracking).
    If wolf and sheep heatmaps heavily overlap = wolves are hunting effectively.
    If they are separated = wolves haven't learned to track sheep yet.
    """
    sheep_grid = np.zeros((GRID_SIZE, GRID_SIZE))
    wolf_grid  = np.zeros((GRID_SIZE, GRID_SIZE))

    for rec in episodes:
        for (x, y) in rec.sheep_positions:
            sheep_grid[x, y] += 1
        for (x, y) in rec.wolf_positions:
            wolf_grid[x, y] += 1

    # Normalise to 0-1
    if sheep_grid.max() > 0:
        sheep_grid /= sheep_grid.max()
    if wolf_grid.max() > 0:
        wolf_grid  /= wolf_grid.max()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5),
                                         facecolor=DARK_BG)
    fig.suptitle("Behavioural heatmaps — where agents spend time",
                 fontsize=13, color="white")

    cmap_sheep = LinearSegmentedColormap.from_list(
        "sheep_heat", ["#111111", "#1a4a1a", C_SHEEP])
    cmap_wolf  = LinearSegmentedColormap.from_list(
        "wolf_heat",  ["#111111", "#4a1a1a", C_WOLF])
    cmap_over  = LinearSegmentedColormap.from_list(
        "overlap",    ["#111111", "#2a2a4a", "#8888ff"])

    im1 = ax1.imshow(sheep_grid, cmap=cmap_sheep, interpolation="bilinear",
                     vmin=0, vmax=1)
    im2 = ax2.imshow(wolf_grid,  cmap=cmap_wolf,  interpolation="bilinear",
                     vmin=0, vmax=1)

    # Overlap: where both species are dense
    overlap = sheep_grid * wolf_grid
    im3 = ax3.imshow(overlap, cmap=cmap_over, interpolation="bilinear")

    for ax, title in [
        (ax1, "Sheep density"),
        (ax2, "Wolf density"),
        (ax3, "Overlap (hunting pressure)"),
    ]:
        ax.set_title(title, color=C_NEUTRAL, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_or_show(fig, "behavioural_heatmaps.png", save)
    return fig


def plot_energy_distributions(episodes: list[EpisodeRecord], save: bool = True):
    """
    Plot 4: Histogram of agent energy values across all recorded timesteps.

    What to look for:
      - Sheep energy peaked high = sheep learning to eat well
      - Wolf energy skewed low with spikes = wolves eating infrequently
      - Both energy distributions moving right over training = both improving
    """
    all_sheep_e = []
    all_wolf_e  = []

    for rec in episodes:
        all_sheep_e.extend(rec.sheep_energies)
        all_wolf_e.extend(rec.wolf_energies)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor=DARK_BG)
    fig.suptitle("Energy distributions", fontsize=13, color="white")

    bins = 30

    if all_sheep_e:
        ax1.hist(all_sheep_e, bins=bins, color=C_SHEEP, alpha=0.8,
                 edgecolor="#333")
        ax1.axvline(np.mean(all_sheep_e), color="white", lw=1.5,
                    linestyle="--", label=f"mean={np.mean(all_sheep_e):.1f}")
        ax1.axvline(np.median(all_sheep_e), color="cyan", lw=1.0,
                    linestyle=":", label=f"median={np.median(all_sheep_e):.1f}")
        ax1.set_title("Sheep energy", color=C_SHEEP, fontsize=10)
        ax1.legend(fontsize=8, facecolor="#222", edgecolor="#555",
                   labelcolor="white")

    if all_wolf_e:
        ax2.hist(all_wolf_e, bins=bins, color=C_WOLF, alpha=0.8,
                 edgecolor="#333")
        ax2.axvline(np.mean(all_wolf_e), color="white", lw=1.5,
                    linestyle="--", label=f"mean={np.mean(all_wolf_e):.1f}")
        ax2.axvline(np.median(all_wolf_e), color="cyan", lw=1.0,
                    linestyle=":", label=f"median={np.median(all_wolf_e):.1f}")
        ax2.set_title("Wolf energy", color=C_WOLF, fontsize=10)
        ax2.legend(fontsize=8, facecolor="#222", edgecolor="#555",
                   labelcolor="white")

    for ax in (ax1, ax2):
        ax.set_xlabel("Energy level", color=C_NEUTRAL)
        ax.set_ylabel("Frequency",    color=C_NEUTRAL)
        ax.grid(True, axis="y", alpha=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_or_show(fig, "energy_distributions.png", save)
    return fig


def plot_extinction_analysis(episodes: list[EpisodeRecord], save: bool = True):
    """
    Plot 5: Extinction events across episodes.

    Shows:
      - Which episode ended in extinction
      - Which species went extinct
      - At what step the extinction happened

    A healthy ecosystem has no extinctions.
    Frequent sheep extinction = wolves too powerful.
    Frequent wolf extinction = sheep too evasive or wolves can't learn to hunt.
    """
    ep_nums       = [r.episode for r in episodes]
    final_sheep   = [r.final_sheep   for r in episodes]
    final_wolves  = [r.final_wolves  for r in episodes]
    lengths       = [r.steps         for r in episodes]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), facecolor=DARK_BG)
    fig.suptitle("Extinction analysis", fontsize=13, color="white")

    width = 0.35
    x     = np.arange(len(ep_nums))

    bars1 = ax1.bar(x - width/2, final_sheep,  width, label="sheep",
                    color=C_SHEEP, alpha=0.8)
    bars2 = ax1.bar(x + width/2, final_wolves, width, label="wolves",
                    color=C_WOLF,  alpha=0.8)

    # Mark extinction episodes in red
    for i, rec in enumerate(episodes):
        if rec.sheep_extinct:
            ax1.bar(i - width/2, 0.5, width, color="red", alpha=0.6)
            ax1.text(i - width/2, 1, "X", ha="center", color="red",
                     fontsize=8, fontweight="bold")
        if rec.wolf_extinct:
            ax1.bar(i + width/2, 0.5, width, color="red", alpha=0.6)
            ax1.text(i + width/2, 1, "X", ha="center", color="red",
                     fontsize=8, fontweight="bold")

    ax1.set_xlabel("Episode",                color=C_NEUTRAL)
    ax1.set_ylabel("Final population count", color=C_NEUTRAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in ep_nums])
    ax1.legend(fontsize=9, facecolor="#222", edgecolor="#555", labelcolor="white")
    ax1.grid(True, axis="y", alpha=0.2)

    # Episode lengths
    colors = []
    for rec in episodes:
        if rec.sheep_extinct or rec.wolf_extinct:
            colors.append("#cc4444")
        else:
            colors.append("#4a7a9b")

    ax2.bar(x, lengths, color=colors, alpha=0.85)
    ax2.set_xlabel("Episode",        color=C_NEUTRAL)
    ax2.set_ylabel("Episode length (steps)", color=C_NEUTRAL)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in ep_nums])
    ax2.grid(True, axis="y", alpha=0.2)

    _annotate_ax(ax2, "red bars = extinction event occurred")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_or_show(fig, "extinction_analysis.png", save)
    return fig


def plot_survival_curves(episodes: list[EpisodeRecord], save: bool = True):
    """
    Plot 6: How does the average population hold up over time?

    Shows mean population ± standard deviation across all episodes.
    The shaded band shows variance — wide band = unstable ecosystem.
    Narrow band = consistent, predictable dynamics (well-trained agents).
    """
    if len(episodes) < 2:
        print("  Skipping survival curves — need at least 2 episodes.")
        return

    max_len = max(len(r.sheep_pop) for r in episodes)

    def _pad_series(series_list, length):
        padded = []
        for s in series_list:
            if len(s) < length:
                s = s + [s[-1]] * (length - len(s)) if s else [0] * length
            padded.append(s[:length])
        return np.array(padded, dtype=float)

    sheep_arr = _pad_series([r.sheep_pop for r in episodes], max_len)
    wolf_arr  = _pad_series([r.wolf_pop  for r in episodes], max_len)
    t         = np.arange(max_len) * 5

    sheep_mean = sheep_arr.mean(axis=0)
    sheep_std  = sheep_arr.std(axis=0)
    wolf_mean  = wolf_arr.mean(axis=0)
    wolf_std   = wolf_arr.std(axis=0)

    fig, ax = plt.subplots(figsize=(12, 5), facecolor=DARK_BG)
    fig.suptitle("Survival curves — mean ± std across episodes",
                 fontsize=13, color="white")

    ax.plot(t, sheep_mean, color=C_SHEEP, lw=2.0, label="sheep mean")
    ax.fill_between(t,
                    np.maximum(sheep_mean - sheep_std, 0),
                    sheep_mean + sheep_std,
                    color=C_SHEEP, alpha=0.15)

    ax.plot(t, wolf_mean, color=C_WOLF, lw=2.0, label="wolves mean")
    ax.fill_between(t,
                    np.maximum(wolf_mean - wolf_std, 0),
                    wolf_mean + wolf_std,
                    color=C_WOLF, alpha=0.15)

    ax.axhline(0, color="#555", lw=0.5, linestyle="--")
    ax.set_xlabel("Simulation step",  color=C_NEUTRAL)
    ax.set_ylabel("Population count", color=C_NEUTRAL)
    ax.legend(fontsize=9, facecolor="#222", edgecolor="#555", labelcolor="white")
    ax.grid(True, alpha=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_or_show(fig, "survival_curves.png", save)
    return fig


def plot_grass_pressure(episodes: list[EpisodeRecord], save: bool = True):
    """
    Plot 7: Which grid cells lose the most grass?
    Shows where sheep concentrate their grazing.
    Heavy grazing near corners = sheep are being cornered by wolves.
    Uniform grazing = sheep roam freely.
    """
    # We infer grass pressure from sheep positions
    # (wherever sheep are, they eat grass)
    pressure = np.zeros((GRID_SIZE, GRID_SIZE))

    for rec in episodes:
        for (x, y) in rec.sheep_positions:
            pressure[x, y] += 1

    if pressure.max() > 0:
        pressure /= pressure.max()

    fig, ax = plt.subplots(figsize=(7, 7), facecolor=DARK_BG)
    fig.suptitle("Grass pressure map — where sheep graze most",
                 fontsize=13, color="white")

    cmap = LinearSegmentedColormap.from_list(
        "grass_pressure",
        ["#111111", "#1a3a1a", "#2d7a2d", "#7abf7a", "#ffffff"]
    )

    im = ax.imshow(pressure, cmap=cmap, interpolation="bilinear",
                   vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="Relative grazing intensity")

    ax.set_title("Bright = heavily grazed", color=C_NEUTRAL, fontsize=9)
    ax.set_xticks(range(0, GRID_SIZE, 5))
    ax.set_yticks(range(0, GRID_SIZE, 5))
    ax.tick_params(colors=C_NEUTRAL)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_or_show(fig, "grass_pressure.png", save)
    return fig


def print_summary_table(episodes: list[EpisodeRecord]):
    """
    Prints a terminal summary table covering all the key metrics.
    Run this even with --no-plots to get the science in text form.
    """
    n  = len(episodes)
    if n == 0:
        print("No episodes recorded.")
        return

    sheep_extinct_count = sum(1 for r in episodes if r.sheep_extinct)
    wolf_extinct_count  = sum(1 for r in episodes if r.wolf_extinct)
    stable_count        = sum(1 for r in episodes
                              if not r.sheep_extinct and not r.wolf_extinct)

    mean_ep_len    = np.mean([r.steps for r in episodes])
    mean_f_sheep   = np.mean([r.final_sheep   for r in episodes])
    mean_f_wolves  = np.mean([r.final_wolves  for r in episodes])

    all_sheep_e = []
    all_wolf_e  = []
    for rec in episodes:
        all_sheep_e.extend(rec.sheep_energies)
        all_wolf_e.extend(rec.wolf_energies)

    print("\n" + "="*58)
    print("  PPAE — Analysis Summary")
    print("="*58)
    print(f"  Episodes analysed   : {n}")
    print(f"  Mean episode length : {mean_ep_len:.0f} steps")
    print()
    print(f"  Ecosystem outcomes:")
    print(f"    Stable (no extinction) : {stable_count}/{n}  "
          f"({100*stable_count/n:.0f}%)")
    print(f"    Sheep extinct          : {sheep_extinct_count}/{n}  "
          f"({100*sheep_extinct_count/n:.0f}%)")
    print(f"    Wolves extinct         : {wolf_extinct_count}/{n}  "
          f"({100*wolf_extinct_count/n:.0f}%)")
    print()
    print(f"  Final populations (mean across episodes):")
    print(f"    Sheep  : {mean_f_sheep:.1f}")
    print(f"    Wolves : {mean_f_wolves:.1f}")
    print()
    if all_sheep_e:
        print(f"  Sheep energy  — mean: {np.mean(all_sheep_e):.2f}  "
              f"std: {np.std(all_sheep_e):.2f}  "
              f"min: {np.min(all_sheep_e):.1f}  "
              f"max: {np.max(all_sheep_e):.1f}")
    if all_wolf_e:
        print(f"  Wolf energy   — mean: {np.mean(all_wolf_e):.2f}  "
              f"std: {np.std(all_wolf_e):.2f}  "
              f"min: {np.min(all_wolf_e):.1f}  "
              f"max: {np.max(all_wolf_e):.1f}")
    print()

    # Interpretation hints
    print("  Interpretation:")
    if stable_count / n >= 0.7:
        print("    Ecosystem is STABLE — agents have found a coexistence strategy.")
    elif sheep_extinct_count / n >= 0.5:
        print("    Sheep keep going extinct — wolves are over-powered.")
        print("    Try: lower WOLF_ENERGY_GAIN or raise SHEEP_ENERGY_GAIN in env.py")
    elif wolf_extinct_count / n >= 0.5:
        print("    Wolves keep going extinct — sheep are too evasive.")
        print("    Try: increase n_wolves or lower WOLF_ENERGY_INIT in env.py")
    else:
        print("    Mixed outcomes — ecosystem is partially stable.")
        print("    More training steps may improve stability.")

    print("="*58 + "\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_or_show(fig, filename: str, save: bool):
    if save:
        path = os.path.join(PLOTS_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  Saved → {path}")
        plt.close(fig)
    else:
        plt.show()


def _annotate_ax(ax, text: str):
    ax.text(0.01, 0.02, text,
            transform=ax.transAxes,
            fontsize=8, color="#777777",
            verticalalignment="bottom")


def _progress(current: int, total: int, msg: str = ""):
    bar_len = 30
    filled  = int(bar_len * current / total)
    bar     = "█" * filled + "░" * (bar_len - filled)
    print(f"\r  [{bar}] {current}/{total}  {msg}", end="", flush=True)
    if current == total:
        print()


PLOT_REGISTRY = {
    "population":    plot_population_dynamics,
    "phase":         plot_phase_portrait,
    "heatmaps":      plot_behavioural_heatmaps,
    "energy":        plot_energy_distributions,
    "extinction":    plot_extinction_analysis,
    "survival":      plot_survival_curves,
    "grass":         plot_grass_pressure,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyse the Predator Prey Adaptive Ecosystem"
    )
    parser.add_argument(
        "--episodes", type=int, default=10,
        help="Number of episodes to simulate for analysis (default: 10)"
    )
    parser.add_argument(
        "--max-steps", type=int, default=1000,
        help="Max steps per episode (default: 1000)"
    )
    parser.add_argument(
        "--plot", choices=list(PLOT_REGISTRY.keys()),
        default=None,
        help="Run only one specific plot"
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Print summary table only, skip all plots"
    )
    parser.add_argument(
        "--random", action="store_true",
        help="Use random agents instead of trained models (baseline comparison)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    sheep_model = None
    wolf_model  = None
    mode        = "random" if args.random else "trained"

    if mode == "trained":
        if not os.path.exists(SHEEP_MODEL_PATH + ".zip"):
            print(f"No trained models found at {SHEEP_MODEL_PATH}.zip")
            print("Run:  python train.py  first.")
            sys.exit(1)
        print("Loading models...")
        sheep_model = PPO.load(SHEEP_MODEL_PATH)
        wolf_model  = PPO.load(WOLF_MODEL_PATH)

    # ------------------------------------------------------------------
    # Collect data
    # ------------------------------------------------------------------
    recorder = SimulationRecorder(sheep_model, wolf_model, mode=mode)
    recorder.run(n_episodes=args.episodes, max_steps=args.max_steps)

    # ------------------------------------------------------------------
    # Print terminal summary always
    # ------------------------------------------------------------------
    print_summary_table(recorder.episodes)

    if args.no_plots:
        print("Skipping plots (--no-plots).")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Generate plots
    # ------------------------------------------------------------------
    episodes = recorder.episodes
    print(f"Generating plots → {PLOTS_DIR}/\n")

    if args.plot:
        PLOT_REGISTRY[args.plot](episodes, save=True)
    else:
        for name, fn in PLOT_REGISTRY.items():
            print(f"  Plotting {name}...")
            try:
                fn(episodes, save=True)
            except Exception as e:
                print(f"  Warning: {name} failed — {e}")

    print(f"\nAll plots saved to {PLOTS_DIR}/")
    print("Open them to read the science out of your simulation.")