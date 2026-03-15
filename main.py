"""
main.py — Predator Prey Adaptive Ecosystem
Single entry point for the entire project.

You never need to run individual files directly.
Everything goes through here.

COMMANDS:
  python main.py train                  — full training run
  python main.py train --quick          — 50k step test (5 min)
  python main.py train --resume         — continue from last checkpoint
  python main.py train --steps 500000   — custom step count

  python main.py watch                  — watch trained agents live
  python main.py watch --random         — watch untrained agents (for comparison)
  python main.py watch --speed fast     — faster simulation
  python main.py watch --speed slow     — step through slowly
  python main.py watch --episodes 3     — run 3 episodes then stop

  python main.py analyse                — full post-training analysis (10 episodes)
  python main.py analyse --episodes 20  — more episodes = more reliable stats
  python main.py analyse --plot phase   — one specific plot only
  python main.py analyse --no-plots     — terminal summary only, no images

  python main.py status                 — check what's been trained, what exists
  python main.py reset                  — delete all models and logs, start fresh
"""

import os
import sys
import shutil
import argparse


# ---------------------------------------------------------------------------
# Validate environment before doing anything else
# ---------------------------------------------------------------------------

def check_dependencies():
    """
    Check all required packages are installed before importing anything.
    Gives a clear error message if something is missing.
    """
    required = {
        "numpy":             "numpy",
        "gymnasium":         "gymnasium",
        "pettingzoo":        "pettingzoo",
        "stable_baselines3": "stable-baselines3",
        "supersuit":         "supersuit",
        "pygame":            "pygame",
        "matplotlib":        "matplotlib",
    }

    missing = []
    for module, package in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)

    if missing:
        print("\n" + "="*55)
        print("  Missing dependencies detected")
        print("="*55)
        print("  Install everything with one command:\n")
        print("  pip install " + " ".join(missing))
        print()
        sys.exit(1)


# ---------------------------------------------------------------------------
# Status command
# ---------------------------------------------------------------------------

def cmd_status():
    """
    Print a clear summary of what exists in the project right now.
    Models trained? Logs present? Plots generated?
    """
    from config import PATHS, TRAIN, ENV, SHEEP, WOLF

    print("\n" + "="*55)
    print("  PPAE — Project Status")
    print("="*55)

    # Models
    sheep_exists = os.path.exists(PATHS.SHEEP_MODEL + ".zip")
    wolf_exists  = os.path.exists(PATHS.WOLF_MODEL  + ".zip")

    print("\n  Models:")
    print(f"    sheep_ppo.zip  {'✓ found' if sheep_exists else '✗ not found — run: python main.py train'}")
    print(f"    wolf_ppo.zip   {'✓ found' if wolf_exists  else '✗ not found — run: python main.py train'}")

    # Checkpoints
    ckpt_dir = PATHS.MODELS_DIR
    if os.path.isdir(ckpt_dir):
        ckpts = [f for f in os.listdir(ckpt_dir) if f.endswith(".zip")
                 and f not in ("sheep_ppo.zip", "wolf_ppo.zip")]
        print(f"\n  Checkpoints: {len(ckpts)} found in {ckpt_dir}/")
        for c in sorted(ckpts)[-5:]:   # show last 5
            path = os.path.join(ckpt_dir, c)
            size = os.path.getsize(path) // 1024
            print(f"    {c}  ({size} KB)")
    else:
        print(f"\n  Checkpoints: none (models/ folder not created yet)")

    # Logs
    log_dir = PATHS.LOGS_DIR
    if os.path.isdir(log_dir):
        logs = os.listdir(log_dir)
        print(f"\n  Logs: {len(logs)} files in {log_dir}/")
    else:
        print(f"\n  Logs: none")

    # Plots
    plot_dir = PATHS.PLOTS_DIR
    if os.path.isdir(plot_dir):
        plots = [f for f in os.listdir(plot_dir) if f.endswith(".png")]
        print(f"\n  Plots: {len(plots)} generated in {plot_dir}/")
        for p in sorted(plots):
            print(f"    {p}")
    else:
        print(f"\n  Plots: none (run: python main.py analyse)")

    # Config summary
    print(f"\n  Current config:")
    print(f"    Grid      : {ENV.GRID_SIZE}x{ENV.GRID_SIZE}")
    print(f"    Sheep     : {SHEEP.N_INITIAL} initial  |  max {ENV.MAX_SHEEP}")
    print(f"    Wolves    : {WOLF.N_INITIAL} initial  |  max {ENV.MAX_WOLVES}")
    print(f"    Training  : {TRAIN.TOTAL_STEPS:,} total steps  |  "
          f"{TRAIN.ROUND_STEPS:,} per round")

    # What to do next
    print("\n  Next steps:")
    if not sheep_exists or not wolf_exists:
        print("    1. python main.py train --quick    (test run, ~5 min)")
        print("    2. python main.py train            (full run, ~30 min)")
        print("    3. python main.py watch            (watch trained agents)")
        print("    4. python main.py analyse          (read the science)")
    else:
        print("    python main.py watch               (watch trained agents)")
        print("    python main.py analyse             (read the science)")
        print("    python main.py train --resume      (continue training)")

    print("="*55 + "\n")


# ---------------------------------------------------------------------------
# Reset command
# ---------------------------------------------------------------------------

def cmd_reset(force: bool = False):
    """
    Delete all models, logs, and plots.
    Useful when you want to start a completely fresh experiment.
    """
    from config import PATHS

    dirs_to_clean = [PATHS.MODELS_DIR, PATHS.LOGS_DIR, PATHS.PLOTS_DIR]

    if not force:
        print("\nThis will delete:")
        for d in dirs_to_clean:
            if os.path.isdir(d):
                files = os.listdir(d)
                print(f"  {d}/  ({len(files)} files)")
        print()
        confirm = input("Type 'yes' to confirm: ").strip().lower()
        if confirm != "yes":
            print("Reset cancelled.")
            return

    for d in dirs_to_clean:
        if os.path.isdir(d):
            shutil.rmtree(d)
            print(f"  Deleted {d}/")

    # Recreate empty dirs
    for d in dirs_to_clean:
        os.makedirs(d, exist_ok=True)
        print(f"  Recreated {d}/")

    print("\nReset complete. Run: python main.py train")


# ---------------------------------------------------------------------------
# Train command
# ---------------------------------------------------------------------------

def cmd_train(args):
    from config import TRAIN, print_config
    from train import alternating_train

    print_config()

    steps       = args.steps if args.steps else (50_000 if args.quick else TRAIN.TOTAL_STEPS)
    round_steps = TRAIN.ROUND_STEPS if not args.quick else 10_000

    print(f"  Mode: {'QUICK TEST' if args.quick else 'FULL TRAINING'}")
    if args.resume:
        print("  Resuming from last checkpoint...")

    alternating_train(
        total_steps = steps,
        round_steps = round_steps,
        resume      = args.resume,
    )


# ---------------------------------------------------------------------------
# Watch command
# ---------------------------------------------------------------------------

def cmd_watch(args):
    from visualise import run_visualisation

    run_visualisation(
        mode     = "random" if args.random else "trained",
        speed    = args.speed,
        episodes = args.episodes,
    )


# ---------------------------------------------------------------------------
# Analyse command
# ---------------------------------------------------------------------------

def cmd_analyse(args):
    from analyse import (
        SimulationRecorder,
        print_summary_table,
        PLOT_REGISTRY,
    )
    from config import PATHS
    from stable_baselines3 import PPO
    import sys

    sheep_model = None
    wolf_model  = None
    mode        = "random" if args.random else "trained"

    if mode == "trained":
        if not os.path.exists(PATHS.SHEEP_MODEL + ".zip"):
            print(f"\nNo trained models found.")
            print("Run:  python main.py train  first.\n")
            sys.exit(1)
        print("Loading models...")
        sheep_model = PPO.load(PATHS.SHEEP_MODEL)
        wolf_model  = PPO.load(PATHS.WOLF_MODEL)

    recorder = SimulationRecorder(sheep_model, wolf_model, mode=mode)
    recorder.run(n_episodes=args.episodes, max_steps=args.max_steps)

    print_summary_table(recorder.episodes)

    if args.no_plots:
        print("Skipping plots (--no-plots).")
        return

    episodes = recorder.episodes
    print(f"Generating plots → {PATHS.PLOTS_DIR}/\n")

    if args.plot:
        if args.plot not in PLOT_REGISTRY:
            print(f"Unknown plot '{args.plot}'. "
                  f"Valid options: {', '.join(PLOT_REGISTRY.keys())}")
            sys.exit(1)
        PLOT_REGISTRY[args.plot](episodes, save=True)
    else:
        for name, fn in PLOT_REGISTRY.items():
            print(f"  Plotting {name}...")
            try:
                fn(episodes, save=True)
            except Exception as e:
                print(f"  Warning: {name} failed — {e}")

    print(f"\nAll plots saved to {PATHS.PLOTS_DIR}/")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Predator Prey Adaptive Ecosystem — entry point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python main.py train --quick
  python main.py train --steps 500000
  python main.py train --resume
  python main.py watch --speed slow
  python main.py watch --random --episodes 2
  python main.py analyse --episodes 20
  python main.py analyse --plot phase
  python main.py analyse --no-plots
  python main.py status
  python main.py reset
        """,
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- train ---
    p_train = subparsers.add_parser("train", help="Train sheep and wolf policies")
    p_train.add_argument(
        "--quick", action="store_true",
        help="50k step test run (~5 min) to verify everything works",
    )
    p_train.add_argument(
        "--resume", action="store_true",
        help="Resume training from last saved checkpoint",
    )
    p_train.add_argument(
        "--steps", type=int, default=None,
        help="Override total training steps",
    )

    # --- watch ---
    p_watch = subparsers.add_parser("watch", help="Watch trained agents live")
    p_watch.add_argument(
        "--random", action="store_true",
        help="Use random (untrained) agents for comparison",
    )
    p_watch.add_argument(
        "--speed", choices=["fast", "normal", "slow"], default="normal",
        help="Simulation speed (default: normal)",
    )
    p_watch.add_argument(
        "--episodes", type=int, default=999,
        help="Number of episodes to run (default: run forever)",
    )

    # --- analyse ---
    p_analyse = subparsers.add_parser("analyse", help="Generate analysis plots")
    p_analyse.add_argument(
        "--episodes", type=int, default=10,
        help="Episodes to simulate for analysis (default: 10)",
    )
    p_analyse.add_argument(
        "--max-steps", type=int, default=1000,
        help="Max steps per episode (default: 1000)",
    )
    p_analyse.add_argument(
        "--plot",
        choices=["population", "phase", "heatmaps",
                 "energy", "extinction", "survival", "grass"],
        default=None,
        help="Generate one specific plot only",
    )
    p_analyse.add_argument(
        "--no-plots", action="store_true",
        help="Print terminal summary only, skip all image generation",
    )
    p_analyse.add_argument(
        "--random", action="store_true",
        help="Use random agents as a baseline comparison",
    )

    # --- status ---
    subparsers.add_parser("status", help="Check project state — what's trained, what exists")

    # --- reset ---
    p_reset = subparsers.add_parser(
        "reset", help="Delete all models, logs and plots — start fresh"
    )
    p_reset.add_argument(
        "--force", action="store_true",
        help="Skip confirmation prompt",
    )

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    # 1. Check all dependencies are installed
    check_dependencies()

    # 2. Parse arguments
    parser = build_parser()
    args   = parser.parse_args()

    # 3. Validate config at import time
    #    (config.py runs _validate() on import — any bad values raise here)
    import config  # noqa: F401

    # 4. Route to the right command
    if args.command == "train":
        cmd_train(args)

    elif args.command == "watch":
        cmd_watch(args)

    elif args.command == "analyse":
        cmd_analyse(args)

    elif args.command == "status":
        cmd_status()

    elif args.command == "reset":
        cmd_reset(force=getattr(args, "force", False))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()