"""
train.py — Predator Prey Adaptive Ecosystem
"""

import os
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from pettingzoo.utils.conversions import aec_to_parallel
import supersuit as ss
import gymnasium as gym

from env import PredatorPreyEnv

MODELS_DIR = "models"
LOGS_DIR   = "logs"
PLOTS_DIR  = "plots"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR,   exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)

SHEEP_MODEL_PATH = os.path.join(MODELS_DIR, "sheep_ppo")
WOLF_MODEL_PATH  = os.path.join(MODELS_DIR, "wolf_ppo")

PPO_HYPERPARAMS = dict(
    learning_rate = 3e-4,
    n_steps       = 512,
    batch_size    = 64,
    n_epochs      = 10,
    gamma         = 0.95,
    gae_lambda    = 0.95,
    clip_range    = 0.2,
    ent_coef      = 0.01,
    vf_coef       = 0.5,
    max_grad_norm = 0.5,
    verbose       = 1,
)

DEFAULT_TOTAL_STEPS = 300_000
ROUND_STEPS         = 50_000
CHECKPOINT_FREQ     = 25_000


# ---------------------------------------------------------------------------
# Thin Gymnasium wrapper around the parallel PettingZoo env
# Handles agent death internally — no SuperSuit vectoriser needed
# ---------------------------------------------------------------------------

class PettingZooGymWrapper(gym.Env):
    """
    Wraps a PettingZoo parallel env into a single Gymnasium env.
    Observations from all agents are stacked; rewards are averaged.
    Dead agents contribute zero obs and zero reward.
    """

    def __init__(self, parallel_env):
        super().__init__()
        self.env = parallel_env
        self.env.reset()

        # Pick any agent to get spaces
        sample_agent = self.env.possible_agents[0]
        single_obs   = self.env.observation_space(sample_agent)
        single_act   = self.env.action_space(sample_agent)
        n_agents     = len(self.env.possible_agents)

        # Obs: stacked observations from all possible agents
        self.observation_space = gym.spaces.Box(
            low   = 0.0,
            high  = 1.0,
            shape = (n_agents * int(np.prod(single_obs.shape)),),
            dtype = np.float32,
        )
        # Act: actions for all possible agents flattened
        self.action_space = gym.spaces.MultiDiscrete(
            [single_act.n] * n_agents
        )
        self._n_agents   = n_agents
        self._obs_shape  = single_obs.shape
        self._zero_obs   = np.zeros(single_obs.shape, dtype=np.float32)

    def reset(self, seed=None, options=None):
        obs_dict, info = self.env.reset(seed=seed, options=options)
        return self._stack_obs(obs_dict), info

    def step(self, action):
        agents = self.env.agents
        action_dict = {}
        for i, agent in enumerate(self.env.possible_agents):
            if agent in agents:
                action_dict[agent] = int(action[i])

        obs_dict, rew_dict, term_dict, trunc_dict, info_dict = \
            self.env.step(action_dict)

        obs    = self._stack_obs(obs_dict)
        reward = float(np.mean(list(rew_dict.values()))) if rew_dict else 0.0

        terminated = len(self.env.agents) == 0
        truncated  = False

        return obs, reward, terminated, truncated, {}

    def _stack_obs(self, obs_dict):
        parts = []
        for agent in self.env.possible_agents:
            if agent in obs_dict:
                parts.append(obs_dict[agent].flatten())
            else:
                parts.append(self._zero_obs.flatten())
        return np.concatenate(parts).astype(np.float32)


def make_single_env():
    env = PredatorPreyEnv(n_sheep=20, n_wolves=5)
    par = aec_to_parallel(env)
    return PettingZooGymWrapper(par)


def make_training_env(n_envs: int = 4) -> VecMonitor:
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    env_fns = [make_single_env for _ in range(n_envs)]
    vec     = DummyVecEnv(env_fns)
    return VecMonitor(vec)


def make_eval_env() -> VecMonitor:
    from stable_baselines3.common.vec_env import DummyVecEnv
    vec = DummyVecEnv([make_single_env])
    return VecMonitor(vec)


# ---------------------------------------------------------------------------
# Callback
# ---------------------------------------------------------------------------

class PopulationCallback(BaseCallback):

    def __init__(self, species: str, verbose: int = 0):
        super().__init__(verbose)
        self.species     = species
        self.rewards     = []
        self.step_nums   = []
        self._ep_rewards = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
        return True

    def _on_rollout_end(self):
        if self._ep_rewards:
            mean_r = float(np.mean(self._ep_rewards))
            self.rewards.append(mean_r)
            self.step_nums.append(self.num_timesteps)
            self._ep_rewards.clear()
            if self.verbose >= 1:
                print(f"  [{self.species}] step {self.num_timesteps:>8,} "
                      f"| mean episode reward: {mean_r:+.3f}")

    def save_plot(self, filename: str):
        if not self.rewards:
            return
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(self.step_nums, self.rewards,
                color="#6abf6a" if self.species == "sheep" else "#e05a3a",
                linewidth=1.5, label=f"{self.species} mean reward")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Training steps")
        ax.set_ylabel("Mean episode reward")
        ax.set_title(f"{self.species.capitalize()} policy learning curve")
        ax.legend()
        fig.tight_layout()
        path = os.path.join(PLOTS_DIR, filename)
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"  Saved learning curve → {path}")


# ---------------------------------------------------------------------------
# Core training
# ---------------------------------------------------------------------------

def create_model(env, load_path=None) -> PPO:
    if load_path and os.path.exists(load_path + ".zip"):
        print(f"  Loading existing model from {load_path}.zip")
        return PPO.load(load_path, env=env)
    return PPO(
        policy          = "MlpPolicy",
        env             = env,
        tensorboard_log = LOGS_DIR,
        **PPO_HYPERPARAMS,
    )


def train_round(model, steps, callback, checkpoint_prefix) -> PPO:
    checkpoint_cb = CheckpointCallback(
        save_freq   = CHECKPOINT_FREQ,
        save_path   = MODELS_DIR,
        name_prefix = checkpoint_prefix,
        verbose     = 1,
    )
    model.learn(
        total_timesteps     = steps,
        callback            = [callback, checkpoint_cb],
        reset_num_timesteps = False,
        progress_bar        = True,
    )
    return model


def alternating_train(
    total_steps: int  = DEFAULT_TOTAL_STEPS,
    round_steps: int  = ROUND_STEPS,
    resume:      bool = False,
):
    print("\n" + "="*60)
    print("  Predator Prey Adaptive Ecosystem — Training")
    print("="*60)
    print(f"  Total steps : {total_steps:,}")
    print(f"  Round steps : {round_steps:,}")
    print(f"  Rounds      : {total_steps // round_steps}")
    print(f"  Models dir  : {MODELS_DIR}/")
    print("="*60 + "\n")

    print("Building environments...")
    sheep_env = make_training_env(n_envs=4)
    wolf_env  = make_training_env(n_envs=4)

    print("Initialising models...")
    sheep_model = create_model(sheep_env, SHEEP_MODEL_PATH if resume else None)
    wolf_model  = create_model(wolf_env,  WOLF_MODEL_PATH  if resume else None)

    sheep_cb = PopulationCallback(species="sheep", verbose=1)
    wolf_cb  = PopulationCallback(species="wolf",  verbose=1)

    n_rounds   = total_steps // round_steps
    steps_done = 0
    start_time = time.time()

    for rnd in range(1, n_rounds + 1):
        species  = "sheep" if rnd % 2 == 1 else "wolf"
        model    = sheep_model if species == "sheep" else wolf_model
        callback = sheep_cb   if species == "sheep" else wolf_cb

        print(f"\n{'─'*60}")
        print(f"  Round {rnd}/{n_rounds} — training {species.upper()} "
              f"({steps_done:,} → {steps_done + round_steps:,} steps)")
        print(f"{'─'*60}")

        model = train_round(model, round_steps, callback, species)
        steps_done += round_steps

        if species == "sheep":
            sheep_model = model
        else:
            wolf_model = model

        sheep_model.save(SHEEP_MODEL_PATH)
        wolf_model.save(WOLF_MODEL_PATH)
        sheep_cb.save_plot("sheep_reward_curve.png")
        wolf_cb.save_plot("wolf_reward_curve.png")

        elapsed = time.time() - start_time
        print(f"  Elapsed: {elapsed/60:.1f} min | "
              f"Steps/sec: {steps_done / max(elapsed, 1):.0f}")

    sheep_model.save(SHEEP_MODEL_PATH)
    wolf_model.save(WOLF_MODEL_PATH)
    print(f"\n  Sheep model saved → {SHEEP_MODEL_PATH}.zip")
    print(f"  Wolf  model saved → {WOLF_MODEL_PATH}.zip")

    _plot_combined_rewards(sheep_cb, wolf_cb)

    total_time = time.time() - start_time
    print(f"\n  Training complete in {total_time/60:.1f} minutes.")
    print("  Run: python main.py watch     to watch the trained agents.")
    print("  Run: python main.py analyse   to see population dynamics.\n")

    sheep_env.close()
    wolf_env.close()
    return sheep_model, wolf_model


def _plot_combined_rewards(sheep_cb, wolf_cb):
    fig, ax = plt.subplots(figsize=(12, 5))
    if sheep_cb.rewards:
        ax.plot(sheep_cb.step_nums, sheep_cb.rewards,
                color="#6abf6a", linewidth=1.5, label="sheep")
    if wolf_cb.rewards:
        ax.plot(wolf_cb.step_nums, wolf_cb.rewards,
                color="#e05a3a", linewidth=1.5, label="wolves")
    for i in range(1, DEFAULT_TOTAL_STEPS // ROUND_STEPS + 1):
        ax.axvline(i * ROUND_STEPS, color="gray",
                   linewidth=0.5, linestyle=":", alpha=0.5)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Mean episode reward")
    ax.set_title("Arms race — both species reward over training")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "arms_race.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved arms race plot → {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=DEFAULT_TOTAL_STEPS)
    parser.add_argument("--round-steps", type=int, default=ROUND_STEPS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        alternating_train(total_steps=50_000, round_steps=10_000, resume=False)
    else:
        alternating_train(
            total_steps=args.steps,
            round_steps=args.round_steps,
            resume=args.resume,
        )
        