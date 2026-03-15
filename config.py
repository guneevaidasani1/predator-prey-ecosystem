"""
config.py — Predator Prey Adaptive Ecosystem
Single source of truth for every tunable parameter in the project.

Every number that matters lives here.
Change one number, see a different ecosystem.

HOW TO USE:
  Import what you need:
    from config import ENV, TRAIN, WOLF, SHEEP

  Then use:
    ENV.GRID_SIZE
    SHEEP.ENERGY_INIT
    TRAIN.TOTAL_STEPS

TUNING GUIDE (bottom of this file):
  If wolves keep going extinct   → see section A
  If sheep keep going extinct    → see section B
  If nothing interesting happens → see section C
  If training is too slow        → see section D
"""

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnvConfig:
    """
    The physical world.
    These control the size, density, and physics of the grid.
    """

    GRID_SIZE: int   = 20
    # The world is GRID_SIZE x GRID_SIZE cells.
    # Larger = more interesting emergent behaviour but slower training.
    # Smaller = faster but agents run into each other constantly.
    # Sweet spot: 15–25. Don't go below 10.

    MAX_SHEEP: int   = 50
    # Hard cap on how many sheep can exist at once.
    # Prevents population explosions that crash your laptop.
    # Raise this if sheep keep hitting the cap and stopping reproduction.

    MAX_WOLVES: int  = 20
    # Hard cap on wolves.
    # If you see wolf count stuck at this number, lower it — they're
    # reproducing too fast and the simulation isn't realistic.

    GRASS_REGROW_RATE: float = 0.03
    # Probability that any bare cell regrows grass each step.
    # Higher = more food for sheep = sheep population harder to control.
    # Lower  = grass becomes scarce = sheep have to work harder to eat.
    # Range: 0.01 (sparse) → 0.08 (lush). Default 0.03 is balanced.

    GRASS_INIT_PROB: float   = 0.5
    # Fraction of the grid covered in grass at the start of each episode.
    # 0.5 = half the grid is grass. This is a reasonable starting density.

    LIVING_COST: int = 1
    # Energy every agent loses per step just for being alive.
    # This forces agents to keep moving and eating — without it,
    # the optimal strategy is to stand still, which is boring.
    # Raise to make survival harder. Lower to make it easier.

    MAX_STEPS: int   = 2000
    # Steps before an episode is force-ended (truncated).
    # Long enough to see multiple population oscillation cycles.


# ---------------------------------------------------------------------------
# Sheep
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SheepConfig:
    """
    Everything about the prey species.
    """

    N_INITIAL: int       = 20
    # How many sheep at the start of each episode.
    # More sheep = wolves have an easier time early on.
    # Fewer = sheep are quickly hunted to extinction before they learn.

    ENERGY_INIT: int     = 10
    # Starting energy for every sheep.
    # Low enough that they have to eat soon, high enough to survive a few steps.

    ENERGY_MAX: int      = 30
    # Maximum energy a sheep can hold.
    # Caps reproduction speed — sheep can't accumulate infinite energy.

    ENERGY_GAIN: int     = 4
    # Energy gained by eating one grass cell.
    # Raise to make sheep harder to starve (easier for sheep).
    # Lower to make sheep more vulnerable (easier for wolves).

    REPRODUCE_THRESHOLD: int = 20
    # Energy level at which a sheep reproduces.
    # Lower = faster reproduction = harder for wolves to deplete the herd.
    # Higher = slower reproduction = population collapses faster under pressure.

    STARVE_THRESHOLD: int    = 0
    # Energy level at which a sheep dies of starvation.
    # Keep at 0. Raising it means sheep die before actually hitting empty.

    # ------------------------------------------------------------------
    # Rewards — what the sheep policy is trying to maximise
    # ------------------------------------------------------------------

    R_EAT: float         = +1.0
    # Reward for eating a grass cell.
    # This teaches sheep: "move toward grass."

    R_REPRODUCE: float   = +2.0
    # Reward for reproducing.
    # Higher than eating — encourages sheep to stay alive long enough to breed.

    R_STARVE: float      = -5.0
    # Penalty for dying of starvation.
    # Make this more negative to strongly discourage starvation.
    # Make it less negative if sheep are too risk-averse and never explore.

    R_EATEN: float       = -5.0
    # Penalty for being caught by a wolf.
    # Separate from starvation so the agent can distinguish the two deaths.

    R_STEP: float        = -0.01
    # Small penalty every step.
    # Forces efficiency — agents can't just stand around.
    # Too large = agents panic and move randomly.
    # Too small = agents idle. Keep between -0.001 and -0.05.


# ---------------------------------------------------------------------------
# Wolves
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WolfConfig:
    """
    Everything about the predator species.
    """

    N_INITIAL: int        = 5
    # How many wolves at episode start.
    # More wolves = sheep population collapses quickly early in training.
    # Fewer = wolves struggle to survive before they learn to hunt.
    # 5 wolves vs 20 sheep is a good starting ratio.

    ENERGY_INIT: int      = 15
    # Wolves start with more energy than sheep — they need time to find prey.

    ENERGY_MAX: int       = 50
    # Higher cap than sheep — a single kill gives a large energy spike.

    ENERGY_GAIN: int      = 20
    # Energy gained by eating one sheep.
    # This is intentionally large — a kill should be a big reward.
    # If wolves are going extinct, raise this first.

    REPRODUCE_THRESHOLD: int = 30
    # Energy required to reproduce.
    # Higher than sheep — wolves should reproduce slower than prey.
    # This maintains a realistic predator/prey population ratio.

    STARVE_THRESHOLD: int    = 0

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------

    R_EAT: float          = +5.0
    # Reward for catching a sheep.
    # Much higher than sheep's grass reward — hunting is harder than grazing.
    # If wolves aren't learning to hunt, raise this first.

    R_REPRODUCE: float    = +3.0
    # Reward for reproducing.

    R_STARVE: float       = -5.0
    # Penalty for starvation death.

    R_STEP: float         = -0.05
    # Wolves pay more per step than sheep.
    # Forces active hunting behaviour — wolves can't afford to idle.
    # Raise to make wolves more aggressive. Lower if wolves die too fast.


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainConfig:
    """
    PPO hyperparameters and training schedule.
    These control how fast and how well the policies learn.
    """

    TOTAL_STEPS: int     = 300_000
    # Total environment steps across the whole training run.
    # 300k is a reasonable starting point for this problem.
    # For a quick test: 50_000. For a properly trained agent: 500_000+.

    ROUND_STEPS: int     = 50_000
    # Steps per alternating training round.
    # Sheep train for ROUND_STEPS, then wolves train for ROUND_STEPS, repeat.
    # Shorter rounds = more frequent adaptation but noisier learning signal.
    # Longer rounds = more stable learning but slower arms race.

    N_ENVS: int          = 4
    # Parallel environment copies for data collection.
    # More = faster training but more RAM usage.
    # 4 is safe on 8GB RAM. Drop to 2 if you hit memory issues.

    CHECKPOINT_FREQ: int = 25_000
    # Save a model checkpoint every N steps.
    # Lets you resume if training crashes.

    # --- PPO hyperparameters ---

    LEARNING_RATE: float = 3e-4
    # How fast the neural network updates its weights.
    # Too high (>1e-3): unstable, policy collapses.
    # Too low (<1e-5): barely learns anything.
    # 3e-4 is the standard starting point for PPO.

    N_STEPS: int         = 512
    # Timesteps collected before each PPO gradient update.
    # Larger = more stable gradient but slower updates.
    # Smaller = faster updates but higher variance.

    BATCH_SIZE: int      = 64
    # Mini-batch size for gradient updates.
    # Must divide evenly into N_STEPS * N_ENVS = 512 * 4 = 2048.
    # Valid options: 32, 64, 128, 256.

    N_EPOCHS: int        = 10
    # How many times PPO reuses each collected batch.
    # More epochs = more learning per rollout but risk of overfitting.
    # 10 is standard. Drop to 5 if policy becomes unstable.

    GAMMA: float         = 0.95
    # Discount factor — how much future rewards matter.
    # 0.99 = agent plans very far ahead (good for slow rewards).
    # 0.90 = agent focuses on immediate rewards (good for fast environments).
    # 0.95 is right for predator-prey — reward cycles are medium-length.

    GAE_LAMBDA: float    = 0.95
    # Controls bias/variance tradeoff in advantage estimation.
    # Higher = lower bias, higher variance.
    # 0.95 is almost universally the right value — don't change this.

    CLIP_RANGE: float    = 0.2
    # PPO clipping threshold.
    # Prevents the policy from changing too drastically in one update.
    # 0.1 = very conservative. 0.3 = more aggressive updates.
    # 0.2 is standard. Raise to 0.3 if learning is too slow.

    ENT_COEF: float      = 0.01
    # Entropy bonus — reward for exploring different actions.
    # Higher = more random/exploratory behaviour.
    # Lower = more deterministic/greedy behaviour.
    # If agents get stuck doing one thing repeatedly: raise to 0.05.
    # If agents seem erratic and never converge: lower to 0.001.

    VF_COEF: float       = 0.5
    # Weight of the value function loss vs the policy loss.
    # 0.5 is the standard — rarely needs changing.

    MAX_GRAD_NORM: float = 0.5
    # Gradient clipping. Prevents exploding gradients.
    # If training suddenly destabilises: lower to 0.3.


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VisConfig:
    """
    Controls for the Pygame window and Matplotlib graph.
    """

    CELL_PX: int        = 28
    # Pixels per grid cell in the Pygame window.
    # Larger = easier to see individual agents.
    # Smaller = see more of the grid at once.
    # At GRID_SIZE=20 and CELL_PX=28: window is 560x560 px.

    FPS_FAST: int       = 30
    FPS_NORMAL: int     = 15
    FPS_SLOW: int       = 1
    # Frames per second for each speed mode.
    # Fast: good for watching many episodes quickly.
    # Slow: good for studying individual agent decisions.

    PLOT_INTERVAL: int  = 10
    # Update the population graph every N simulation steps.
    # Lower = smoother graph but slower overall simulation.

    MAX_HISTORY: int    = 500
    # Steps of history shown on the live population graph.
    # Older data scrolls off the left edge.

    TRAIL_LENGTH: int   = 8
    # Number of past positions shown as a motion trail behind each agent.
    # Longer trails make movement patterns more visible.


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PathConfig:
    """
    Where files are saved. Change these if you want a different layout.
    """

    MODELS_DIR:     str = "models"
    LOGS_DIR:       str = "logs"
    PLOTS_DIR:      str = "plots"
    SHEEP_MODEL:    str = "models/sheep_ppo"
    WOLF_MODEL:     str = "models/wolf_ppo"


# ---------------------------------------------------------------------------
# Instantiate — import these in other files
# ---------------------------------------------------------------------------

ENV   = EnvConfig()
SHEEP = SheepConfig()
WOLF  = WolfConfig()
TRAIN = TrainConfig()
VIS   = VisConfig()
PATHS = PathConfig()


# ---------------------------------------------------------------------------
# Quick validation — catches obvious mistakes at import time
# ---------------------------------------------------------------------------

def _validate():
    assert ENV.GRID_SIZE >= 10, \
        "GRID_SIZE must be at least 10 — smaller worlds are too cramped."

    assert ENV.MAX_SHEEP > SHEEP.N_INITIAL, \
        "MAX_SHEEP must be greater than N_INITIAL — pool too small."

    assert ENV.MAX_WOLVES > WOLF.N_INITIAL, \
        "MAX_WOLVES must be greater than N_INITIAL — pool too small."

    assert WOLF.N_INITIAL < SHEEP.N_INITIAL, \
        "wolves should start outnumbered — otherwise sheep go extinct immediately."

    assert SHEEP.REPRODUCE_THRESHOLD < SHEEP.ENERGY_MAX, \
        "REPRODUCE_THRESHOLD must be below ENERGY_MAX — sheep can never reproduce."

    assert WOLF.REPRODUCE_THRESHOLD < WOLF.ENERGY_MAX, \
        "REPRODUCE_THRESHOLD must be below ENERGY_MAX — wolves can never reproduce."

    assert TRAIN.BATCH_SIZE <= TRAIN.N_STEPS * TRAIN.N_ENVS, \
        (f"BATCH_SIZE ({TRAIN.BATCH_SIZE}) must be <= "
         f"N_STEPS * N_ENVS ({TRAIN.N_STEPS * TRAIN.N_ENVS})")

    assert TRAIN.ROUND_STEPS <= TRAIN.TOTAL_STEPS, \
        "ROUND_STEPS cannot exceed TOTAL_STEPS."

    assert 0.0 < TRAIN.GAMMA < 1.0, \
        "GAMMA must be between 0 and 1."

    assert 0.0 < TRAIN.LEARNING_RATE < 1.0, \
        "LEARNING_RATE must be between 0 and 1."

_validate()


# ---------------------------------------------------------------------------
# Print config summary — useful at the start of a training run
# ---------------------------------------------------------------------------

def print_config():
    """Call this at the top of train.py to log what config was used."""
    print("\n" + "="*55)
    print("  PPAE Configuration")
    print("="*55)
    print(f"  World     : {ENV.GRID_SIZE}x{ENV.GRID_SIZE} grid | "
          f"grass regrow: {ENV.GRASS_REGROW_RATE}")
    print(f"  Sheep     : {SHEEP.N_INITIAL} initial | "
          f"energy {SHEEP.ENERGY_INIT}→{SHEEP.ENERGY_MAX} | "
          f"gain +{SHEEP.ENERGY_GAIN}")
    print(f"  Wolves    : {WOLF.N_INITIAL} initial  | "
          f"energy {WOLF.ENERGY_INIT}→{WOLF.ENERGY_MAX} | "
          f"gain +{WOLF.ENERGY_GAIN}")
    print(f"  Training  : {TRAIN.TOTAL_STEPS:,} steps | "
          f"{TRAIN.N_ENVS} envs | "
          f"lr={TRAIN.LEARNING_RATE}")
    print(f"  Round     : {TRAIN.ROUND_STEPS:,} steps per species")
    print("="*55 + "\n")


# ---------------------------------------------------------------------------
#
# TUNING GUIDE
# ============
#
# A) Wolves keep going extinct
#    ─────────────────────────
#    The wolves can't catch enough sheep to sustain themselves.
#    Try these in order:
#
#    1. Raise WOLF.ENERGY_GAIN from 20 → 25 or 30
#       (each kill gives more energy, so one kill sustains longer)
#
#    2. Raise WOLF.R_EAT from +5 → +8
#       (stronger signal to hunt)
#
#    3. Lower WOLF.R_STEP from -0.05 → -0.02
#       (wolves burn less energy per step, survive longer between kills)
#
#    4. Raise WOLF.N_INITIAL from 5 → 8
#       (more wolves → pack hunting → easier kills)
#
#    5. Lower SHEEP.ENERGY_GAIN from 4 → 2
#       (sheep become easier to starve → wolves find more weak prey)
#
#
# B) Sheep keep going extinct
#    ─────────────────────────
#    Wolves are too powerful relative to the sheep population.
#    Try these in order:
#
#    1. Lower WOLF.N_INITIAL from 5 → 3
#       (fewer wolves early on gives sheep time to learn)
#
#    2. Lower WOLF.ENERGY_GAIN from 20 → 14
#       (wolves need more kills to sustain → hunt rate required is lower)
#
#    3. Raise SHEEP.ENERGY_GAIN from 4 → 6
#       (sheep eat faster → population recovers faster)
#
#    4. Raise ENV.GRASS_REGROW_RATE from 0.03 → 0.06
#       (more food → sheep live longer)
#
#    5. Raise SHEEP.N_INITIAL from 20 → 30
#       (more initial prey → harder to hunt to extinction)
#
#
# C) Nothing interesting happens — ecosystem is flat and boring
#    ──────────────────────────────────────────────────────────
#    Agents haven't learned meaningful behaviour yet.
#
#    1. Run more training steps: TOTAL_STEPS 300k → 500k
#
#    2. Raise TRAIN.ENT_COEF from 0.01 → 0.05
#       (forces more exploration early in training)
#
#    3. Lower TRAIN.GAMMA from 0.95 → 0.90
#       (more short-sighted → agents react faster to immediate rewards)
#
#    4. Increase WOLF.R_EAT to +10 or SHEEP.R_EAT to +2.0
#       (bigger signal = faster learning)
#
#
# D) Training is too slow
#    ─────────────────────
#    1. Lower TOTAL_STEPS for a quick test: 50_000
#
#    2. Lower ENV.GRID_SIZE from 20 → 15
#       (smaller world = faster simulation steps)
#
#    3. Lower TRAIN.N_STEPS from 512 → 256
#       (more frequent updates = faster convergence but noisier)
#
#    4. Raise TRAIN.N_ENVS from 4 → 8
#       (more parallel envs = more data per second)
#       Warning: only do this if you have 16GB+ RAM
#
# ---------------------------------------------------------------------------