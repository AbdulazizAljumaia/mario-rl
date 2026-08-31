"""PPO with GAE -- the algorithm that actually learns to finish the level.

PPO is the workhorse for pixel-based platformers: it is far more stable than
value-only methods on long, sparse levels, and it parallelises across many
environments, which is what makes a 200-tile level tractable on one machine.

Everything needed to carry on from where a run stopped -- weights, optimiser
moments, the annealed learning rate, the step counter, the reward history and
the RNG state -- lives in a single checkpoint file, so training never has to
start over from scratch.
"""

import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .env import make_vec_env
from .model import ActorCritic


def _atomic_replace(tmp: str, dst: str, attempts: int = 20, delay: float = 0.05) -> bool:
    """os.replace, but survives a reader holding the destination open.

    On Windows a replace fails outright if anything has the target file open,
    and the dashboard polls both the checkpoint and the status file. Retrying
    for a moment is enough; a write that still cannot land is skipped rather
    than being allowed to take the training run down with it.
    """
    for _ in range(attempts):
        try:
            os.replace(tmp, dst)
            return True
        except PermissionError:
            time.sleep(delay)
    try:
        os.remove(tmp)
    except OSError:
        pass
    return False


@dataclass
class PPOConfig:
    num_envs: int = 16
    num_workers: int = 0
    n_steps: int = 128
    total_steps: int = 6_000_000
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.1
    epochs: int = 4
    minibatches: int = 4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    max_steps_per_episode: int = 2500
    device: str = "auto"
    run_dir: str = "runs/mario"
    save_every: int = 20
    history_limit: int = 4000
    seed: int = 0


class RunningStats:
    """Keeps the last N finished episodes for the dashboard's curves."""

    def __init__(self, limit=200):
        self.limit = limit
        self.rewards = []
        self.progress = []

    def add(self, reward, progress):
        self.rewards.append(float(reward))
        self.progress.append(float(progress))
        if len(self.rewards) > self.limit:
            self.rewards = self.rewards[-self.limit :]
            self.progress = self.progress[-self.limit :]

    def mean(self, seq):
        return float(np.mean(seq[-100:])) if seq else 0.0


class PPOTrainer:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        if cfg.device == "auto":
            cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(cfg.device)

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        os.makedirs(cfg.run_dir, exist_ok=True)
        self.ckpt_path = os.path.join(cfg.run_dir, "checkpoint.pt")
        self.best_path = os.path.join(cfg.run_dir, "best.pt")
        self.status_path = os.path.join(cfg.run_dir, "status.json")

        self.venv = make_vec_env(
            num_envs=cfg.num_envs,
            num_workers=cfg.num_workers,
            max_steps=cfg.max_steps_per_episode,
        )
        self.model = ActorCritic(self.venv.n_actions).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)

        self.global_step = 0
        self.updates = 0
        self.episodes = 0
        self.wins = 0
        self.best_progress = 0.0
        self.best_reward = -1e9
        self.stats = RunningStats()
        self.history = {"steps": [], "reward": [], "progress": [], "loss": [],
                        "entropy": [], "value_loss": [], "lr": []}
        self.last_metrics = {}
        self._obs = None

    # ---------------------------------------------------------------- storage
    def state_dict(self) -> dict:
        return {
            "format": 1,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": asdict(self.cfg),
            "global_step": self.global_step,
            "updates": self.updates,
            "episodes": self.episodes,
            "wins": self.wins,
            "best_progress": self.best_progress,
            "best_reward": self.best_reward,
            "history": self.history,
            "recent_rewards": self.stats.rewards,
            "recent_progress": self.stats.progress,
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "saved_at": time.time(),
        }

    def save(self, path=None, quiet=False):
        path = path or self.ckpt_path
        tmp = path + ".tmp"
        try:
            torch.save(self.state_dict(), tmp)
        except OSError as exc:
            print(f"[checkpoint] write failed: {exc}")
            return
        if not _atomic_replace(tmp, path):
            print(f"[checkpoint] {path} is busy, skipping this save")
        elif not quiet:
            print(f"[checkpoint] step={self.global_step:,} -> {path}")

    def load(self, path=None, strict_config=False) -> bool:
        """Restore a run. Returns False when there is nothing to restore."""
        path = path or self.ckpt_path
        if not os.path.exists(path):
            return False
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            self.optimizer.load_state_dict(ck["optimizer"])
        self.global_step = ck.get("global_step", 0)
        self.updates = ck.get("updates", 0)
        self.episodes = ck.get("episodes", 0)
        self.wins = ck.get("wins", 0)
        self.best_progress = ck.get("best_progress", 0.0)
        self.best_reward = ck.get("best_reward", -1e9)
        self.history.update(ck.get("history", {}) or {})
        self.stats.rewards = list(ck.get("recent_rewards", []))
        self.stats.progress = list(ck.get("recent_progress", []))
        try:
            torch.set_rng_state(ck["torch_rng"].cpu().to(torch.uint8))
            np.random.set_state(ck["numpy_rng"])
        except Exception:
            pass
        if strict_config and ck.get("config", {}).get("num_envs") != self.cfg.num_envs:
            print("[checkpoint] warning: num_envs differs from the saved run")
        print(f"[checkpoint] resumed from {path} at step {self.global_step:,} "
              f"({self.updates} updates, best progress {self.best_progress*100:.1f}%)")
        return True

    def write_status(self, fps=0.0):
        status = {
            "global_step": self.global_step,
            "total_steps": self.cfg.total_steps,
            "updates": self.updates,
            "episodes": self.episodes,
            "wins": self.wins,
            "best_progress": self.best_progress,
            "best_reward": self.best_reward,
            "mean_reward": self.stats.mean(self.stats.rewards),
            "mean_progress": self.stats.mean(self.stats.progress),
            "fps": fps,
            "device": str(self.device),
            "updated_at": time.time(),
            "history": {k: v[-400:] for k, v in self.history.items()},
            **self.last_metrics,
        }
        tmp = self.status_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(status, fh)
        except OSError:
            return
        _atomic_replace(tmp, self.status_path)   # a dropped status tick is harmless

    # ------------------------------------------------------------- lr control
    def current_lr(self) -> float:
        if not self.cfg.anneal_lr:
            return self.cfg.lr
        frac = 1.0 - min(1.0, self.global_step / max(1, self.cfg.total_steps))
        return max(self.cfg.lr * frac, self.cfg.lr * 0.05)

    # ----------------------------------------------------------------- rollout
    def _ensure_reset(self):
        if self._obs is None:
            self._obs = torch.as_tensor(self.venv.reset(), device=self.device)

    @torch.no_grad()
    def collect(self):
        cfg = self.cfg
        self._ensure_reset()
        n, e = cfg.n_steps, cfg.num_envs
        shape = self.venv.observation_shape

        obs_buf = torch.zeros((n, e, *shape), dtype=torch.uint8, device=self.device)
        act_buf = torch.zeros((n, e), dtype=torch.long, device=self.device)
        logp_buf = torch.zeros((n, e), device=self.device)
        rew_buf = torch.zeros((n, e), device=self.device)
        done_buf = torch.zeros((n, e), device=self.device)
        val_buf = torch.zeros((n, e), device=self.device)

        for t in range(n):
            obs_buf[t] = self._obs
            action, logp, _, value = self.model.act(self._obs)
            act_buf[t] = action
            logp_buf[t] = logp
            val_buf[t] = value

            obs, rew, dones, infos = self.venv.step(action.cpu().numpy())
            self._obs = torch.as_tensor(obs, device=self.device)
            rew_buf[t] = torch.as_tensor(rew, device=self.device)
            done_buf[t] = torch.as_tensor(dones.astype(np.float32), device=self.device)

            for d, info in zip(dones, infos):
                if d:
                    self.episodes += 1
                    self.stats.add(info["episode_reward"], info["progress"])
                    if info.get("flag"):
                        self.wins += 1
                    self.best_progress = max(self.best_progress, info["progress"])
                    self.best_reward = max(self.best_reward, info["episode_reward"])

        self.global_step += n * e

        # ------------------------------------------------------------- GAE
        _, last_value = self.model(self._obs)
        adv = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(e, device=self.device)
        for t in reversed(range(n)):
            next_value = last_value if t == n - 1 else val_buf[t + 1]
            next_nonterminal = 1.0 - done_buf[t]
            delta = rew_buf[t] + cfg.gamma * next_value * next_nonterminal - val_buf[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + val_buf

        return {
            "obs": obs_buf.reshape(n * e, *shape),
            "actions": act_buf.reshape(-1),
            "logprobs": logp_buf.reshape(-1),
            "advantages": adv.reshape(-1),
            "returns": returns.reshape(-1),
            "values": val_buf.reshape(-1),
        }

    # ------------------------------------------------------------------ update
    def update(self, batch):
        cfg = self.cfg
        lr = self.current_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        total = batch["actions"].numel()
        mb_size = total // cfg.minibatches
        idx = np.arange(total)

        pg_losses, v_losses, entropies, clipfracs = [], [], [], []
        for _ in range(cfg.epochs):
            np.random.shuffle(idx)
            for start in range(0, total, mb_size):
                mb = torch.as_tensor(idx[start : start + mb_size], device=self.device)
                logp, entropy, value = self.model.evaluate(batch["obs"][mb], batch["actions"][mb])

                ratio = (logp - batch["logprobs"][mb]).exp()
                adv = batch["advantages"][mb]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                pg_loss = torch.max(
                    -adv * ratio,
                    -adv * torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip),
                ).mean()
                v_loss = 0.5 * (value - batch["returns"][mb]).pow(2).mean()
                ent = entropy.mean()

                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropies.append(ent.item())
                with torch.no_grad():
                    clipfracs.append(((ratio - 1).abs() > cfg.clip).float().mean().item())

        self.updates += 1
        self.last_metrics = {
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clipfracs)),
            "lr": lr,
        }
        return self.last_metrics

    # ------------------------------------------------------------------- loop
    def train_iteration(self):
        t0 = time.perf_counter()
        batch = self.collect()
        metrics = self.update(batch)
        dt = time.perf_counter() - t0
        fps = (self.cfg.n_steps * self.cfg.num_envs) / max(dt, 1e-6)

        self.history["steps"].append(self.global_step)
        self.history["reward"].append(self.stats.mean(self.stats.rewards))
        self.history["progress"].append(self.stats.mean(self.stats.progress))
        self.history["loss"].append(metrics["policy_loss"])
        self.history["value_loss"].append(metrics["value_loss"])
        self.history["entropy"].append(metrics["entropy"])
        self.history["lr"].append(metrics["lr"])
        for key in self.history:
            if len(self.history[key]) > self.cfg.history_limit:
                self.history[key] = self.history[key][-self.cfg.history_limit :]

        metrics["fps"] = fps
        return metrics

    def train(self, on_iteration=None):
        cfg = self.cfg
        print(f"[ppo] device={self.device} envs={cfg.num_envs} "
              f"batch={cfg.n_steps * cfg.num_envs} target={cfg.total_steps:,} steps")
        best_seen = self.best_progress
        try:
            while self.global_step < cfg.total_steps:
                metrics = self.train_iteration()
                self.write_status(metrics["fps"])

                if self.updates % 5 == 0:
                    print(
                        f"step {self.global_step:>9,} | upd {self.updates:>5} | "
                        f"rew {self.stats.mean(self.stats.rewards):8.1f} | "
                        f"prog {self.stats.mean(self.stats.progress)*100:5.1f}% | "
                        f"best {self.best_progress*100:5.1f}% | wins {self.wins:>4} | "
                        f"ent {metrics['entropy']:.3f} | lr {metrics['lr']:.2e} | "
                        f"{metrics['fps']:.0f} fps"
                    )
                if self.updates % cfg.save_every == 0:
                    self.save(quiet=True)
                if self.best_progress > best_seen + 0.02:
                    best_seen = self.best_progress
                    self.save(self.best_path, quiet=True)
                if on_iteration is not None:
                    on_iteration(self, metrics)
        except KeyboardInterrupt:
            print("\n[ppo] interrupted -- saving before exit")
        finally:
            self.save()
            self.write_status()
            self.venv.close()
        return self
