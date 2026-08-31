"""Headless PPO training. Resumes automatically from the last checkpoint.

    python train.py                    # train (or continue) the default run
    python train.py --steps 3000000    # give it a longer budget
    python train.py --fresh            # forget everything and start over
    python train.py --workers 4        # spread the envs over 4 processes

Stopping with Ctrl+C still writes a checkpoint, so nothing is ever relearned.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rl.ppo import PPOConfig, PPOTrainer      # noqa: E402


def build_config(args) -> PPOConfig:
    return PPOConfig(
        num_envs=args.envs,
        num_workers=args.workers,
        n_steps=args.rollout,
        total_steps=args.steps,
        lr=args.lr,
        ent_coef=args.entropy,
        device=args.device,
        run_dir=args.run,
        save_every=args.save_every,
        seed=args.seed,
    )


def main():
    p = argparse.ArgumentParser(description="Train a CNN agent to finish World 1-1")
    p.add_argument("--steps", type=int, default=6_000_000, help="total env steps budget")
    p.add_argument("--envs", type=int, default=16, help="parallel environments")
    p.add_argument("--workers", type=int, default=0, help="worker processes (0 = in-process)")
    p.add_argument("--rollout", type=int, default=128, help="steps per env per update")
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--run", default=os.path.join("runs", "mario"))
    p.add_argument("--save-every", type=int, default=20, help="updates between checkpoints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint")
    args = p.parse_args()

    trainer = PPOTrainer(build_config(args))
    if args.fresh:
        print("[train] --fresh: starting from randomly initialised weights")
    else:
        if not trainer.load():
            print("[train] no checkpoint found, starting a new run")

    if trainer.global_step >= trainer.cfg.total_steps:
        print(f"[train] already at {trainer.global_step:,} steps; raise --steps to keep going")
        return

    trainer.train()
    print(f"[train] done. best progress {trainer.best_progress * 100:.1f}%  "
          f"flags {trainer.wins}  checkpoint {trainer.ckpt_path}")


if __name__ == "__main__":
    main()
