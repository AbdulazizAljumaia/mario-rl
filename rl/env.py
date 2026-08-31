"""Gym-style wrapper around MarioGame plus the vectorised runners used by PPO.

Observation : uint8 (4, 84, 84) -- four stacked grayscale frames
Action      : Discrete(7)       -- the SIMPLE_MOVEMENT set
Reward      : rightward progress, minus a ticking time cost, plus event bonuses
"""

from collections import deque

import numpy as np

from mario.constants import N_ACTIONS, OBS_SIZE
from mario.game import MarioGame
from mario.raster import render_obs

# ---------------------------------------------------------------- reward shape
R_PROGRESS = 0.12       # per pixel of forward movement
R_TIME = -0.05          # per agent step, so standing still is never optimal
R_DEATH = -25.0
R_WIN = 150.0
R_STOMP = 3.0
R_COIN = 1.0
R_POWERUP = 8.0
R_STUCK = -10.0
R_CLIP = (-30.0, 200.0)


class MarioEnv:
    """One Mario level as a single-agent RL environment."""

    observation_shape = (4, OBS_SIZE, OBS_SIZE)
    n_actions = N_ACTIONS

    def __init__(self, frame_skip=4, stack=4, max_steps=2500, stuck_limit=350):
        self.frame_skip = frame_skip
        self.stack = stack
        self.max_steps = max_steps
        self.stuck_limit = stuck_limit
        self.game = MarioGame()
        self.frames = deque(maxlen=stack)
        self.steps = 0
        self.stuck = 0
        self._ep_reward = 0.0
        self._action = 0
        self._sub = 0

    # ------------------------------------------------------------------ api
    def reset(self) -> np.ndarray:
        self.game.reset()
        frame = render_obs(self.game)
        self.frames.clear()
        for _ in range(self.stack):
            self.frames.append(frame)
        self.steps = 0
        self.stuck = 0
        self._ep_reward = 0.0
        self._action = 0
        self._sub = 0
        self._prev_x = self.game.mario.x
        self._prev_max = self.game.max_x
        self._prev_coins = 0
        self._prev_stomps = 0
        self._prev_powerups = 0
        return self._obs()

    def step(self, action: int):
        """One agent step = ``frame_skip`` game frames with the action held."""
        self.begin_action(action)
        while not self.micro_step():
            pass
        return self.finish_action()

    # ------------------------------------------------- frame-level stepping
    # step() above runs a whole agent step at once, which is what training
    # wants. A viewer needs the same thing spread over individual 60 Hz
    # frames so the game plays at its original speed instead of 4x, hence
    # the three-part form below. Both paths do exactly the same work.
    def begin_action(self, action: int):
        """Latch the action the agent just chose."""
        self._action = int(action)
        self._sub = 0

    def micro_step(self, action=None) -> bool:
        """Advance a single game frame. True once the agent step is complete.

        ``action`` overrides the latched one for this frame; the agent never
        uses that, but a human at the keyboard should be read every frame
        rather than once per four.
        """
        if action is not None:
            self._action = int(action)
        if not self.game.done:
            self.game.step(self._action)
        self._sub += 1
        return self._sub >= self.frame_skip or self.game.done

    def finish_action(self):
        """Close out the agent step: reward, observation, info."""
        g = self.game
        self.steps += 1
        reward = R_PROGRESS * (g.mario.x - self._prev_x) + R_TIME
        reward += R_COIN * (g.coins - self._prev_coins)
        reward += R_STOMP * (g.stomps - self._prev_stomps)
        reward += R_POWERUP * (g.powerups - self._prev_powerups)

        self._prev_x = g.mario.x
        self._prev_coins = g.coins
        self._prev_stomps = g.stomps
        self._prev_powerups = g.powerups

        # Progress watchdog: an agent that stops advancing ends its episode.
        if g.max_x > self._prev_max + 1.0:
            self._prev_max = g.max_x
            self.stuck = 0
        else:
            self.stuck += 1

        done = g.done
        truncated = False
        if g.result == "win":
            reward += R_WIN
        elif g.done:
            reward += R_DEATH
        elif self.stuck >= self.stuck_limit:
            reward += R_STUCK
            done = truncated = True
        elif self.steps >= self.max_steps:
            done = truncated = True

        reward = float(np.clip(reward, *R_CLIP))
        self._ep_reward += reward
        self.frames.append(render_obs(g))

        info = {
            "x": float(g.mario.x),
            "max_x": float(g.max_x),
            "progress": g.progress,
            "score": g.score,
            "coins": g.coins,
            "time": g.time,
            "result": g.result if not truncated else (g.result or "stuck"),
            "flag": g.result == "win",
            "episode_reward": self._ep_reward,
            "episode_steps": self.steps,
        }
        return self._obs(), reward, done, info

    # -------------------------------------------------------------- helpers
    def _obs(self) -> np.ndarray:
        return np.stack(self.frames, axis=0)

    @property
    def obs(self) -> np.ndarray:
        """The current stacked observation, for viewers and the dashboard."""
        return self._obs()

    @property
    def last_frame(self) -> np.ndarray:
        return self.frames[-1]


# --------------------------------------------------------------------------
# vectorised runners
# --------------------------------------------------------------------------
class SyncVecEnv:
    """Runs N environments in this process. Simple, portable, fast enough."""

    def __init__(self, num_envs=16, **kwargs):
        self.num_envs = num_envs
        self.envs = [MarioEnv(**kwargs) for _ in range(num_envs)]
        self.observation_shape = MarioEnv.observation_shape
        self.n_actions = N_ACTIONS

    def reset(self) -> np.ndarray:
        return np.stack([e.reset() for e in self.envs])

    def step(self, actions):
        obs, rews, dones, infos = [], [], [], []
        for env, a in zip(self.envs, actions):
            o, r, d, info = env.step(a)
            if d:
                info["terminal"] = True
                o = env.reset()
            obs.append(o)
            rews.append(r)
            dones.append(d)
            infos.append(info)
        return (
            np.stack(obs),
            np.asarray(rews, dtype=np.float32),
            np.asarray(dones, dtype=np.bool_),
            infos,
        )

    def close(self):
        pass


def _worker(remote, parent_remote, kwargs, n_local):
    """Child process running ``n_local`` envs; keeps the pipe chatter low."""
    parent_remote.close()
    envs = [MarioEnv(**kwargs) for _ in range(n_local)]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, rews, dones, infos = [], [], [], []
                for env, a in zip(envs, data):
                    o, r, d, info = env.step(a)
                    if d:
                        info["terminal"] = True
                        o = env.reset()
                    obs.append(o)
                    rews.append(r)
                    dones.append(d)
                    infos.append(info)
                remote.send((np.stack(obs), np.asarray(rews, np.float32),
                             np.asarray(dones, np.bool_), infos))
            elif cmd == "reset":
                remote.send(np.stack([e.reset() for e in envs]))
            elif cmd == "close":
                remote.close()
                break
    except (KeyboardInterrupt, EOFError):
        pass


class SubprocVecEnv:
    """Spreads the environments over worker processes to dodge the GIL."""

    def __init__(self, num_envs=16, num_workers=4, **kwargs):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        num_workers = max(1, min(num_workers, num_envs))
        per = [num_envs // num_workers] * num_workers
        for i in range(num_envs % num_workers):
            per[i] += 1

        self.num_envs = num_envs
        self.splits = np.cumsum(per)[:-1]
        self.observation_shape = MarioEnv.observation_shape
        self.n_actions = N_ACTIONS

        self.remotes, self.work_remotes, self.procs = [], [], []
        for n_local in per:
            remote, work_remote = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(work_remote, remote, kwargs, n_local),
                            daemon=True)
            p.start()
            work_remote.close()
            self.remotes.append(remote)
            self.procs.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, chunk in zip(self.remotes, np.split(np.asarray(actions), self.splits)):
            r.send(("step", chunk))
        obs, rews, dones, infos = [], [], [], []
        for r in self.remotes:
            o, rw, d, inf = r.recv()
            obs.append(o)
            rews.append(rw)
            dones.append(d)
            infos.extend(inf)
        return np.concatenate(obs), np.concatenate(rews), np.concatenate(dones), infos

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2)


def make_vec_env(num_envs=16, num_workers=0, **kwargs):
    """``num_workers=0`` keeps everything in-process."""
    if num_workers and num_workers > 0:
        return SubprocVecEnv(num_envs=num_envs, num_workers=num_workers, **kwargs)
    return SyncVecEnv(num_envs=num_envs, **kwargs)
