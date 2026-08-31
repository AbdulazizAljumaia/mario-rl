"""Two-screen dashboard: the game on the left, the network's mind on the right.

    SCREEN 1  the agent playing World 1-1
    SCREEN 2  the exact 4x84x84 tensor it receives, every convolutional
              feature map it computes from that tensor, the 512-unit dense
              layer, the action distribution and the value estimate
    NAVIGATOR the Python pipeline that produces all of it, stage by stage,
              alongside live training metrics read from the running trainer

The dashboard never trains in its own process. Press T and it launches
train.py in a separate console; whenever that process writes a new
checkpoint the dashboard hot-reloads the weights, so you watch the agent
get better in real time without either side blocking the other.

    python dashboard.py                # watch the current checkpoint
    python dashboard.py --train        # ...and start training straight away

Keys:  T train on/off   S save snapshot   R reset   D deterministic
       H human takeover  SPACE pause      F fast     Esc quit
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pygame
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mario.constants import ACTION_NAMES, VIEW_H, VIEW_W        # noqa: E402
from mario.render import draw_game                              # noqa: E402
from rl.env import MarioEnv                                     # noqa: E402
from rl.model import ActorCritic                                # noqa: E402
from play import action_from_keys                               # noqa: E402

# ------------------------------------------------------------------ palette
BG = (13, 13, 17)
PANEL = (21, 21, 27)
PANEL2 = (28, 28, 36)
BORDER = (58, 58, 72)
TEXT = (226, 226, 238)
DIM = (128, 128, 146)
ACCENT = (222, 52, 62)
AMBER = (250, 190, 62)
GOOD = (86, 216, 140)
BLUE = (92, 162, 250)

WIDTH, HEIGHT = 1600, 900
GAME_SCALE = 3

GAME_RECT = (12, 92, VIEW_W * GAME_SCALE, VIEW_H * GAME_SCALE)      # 768x720
INFO_RECT = (12, 818, VIEW_W * GAME_SCALE, 74)
AI_RECT = (800, 66, 788, 512)
NAV_RECT = (800, 586, 788, 304)


def make_lut(stops):
    lut = np.zeros((256, 3), dtype=np.uint8)
    xs = np.array([s[0] for s in stops]) * 255.0
    for ch in range(3):
        ys = np.array([s[1][ch] for s in stops], dtype=float)
        lut[:, ch] = np.interp(np.arange(256), xs, ys).astype(np.uint8)
    return lut


LUT_FEAT = make_lut([(0.0, (8, 8, 16)), (0.25, (64, 14, 62)), (0.5, (196, 42, 62)),
                     (0.78, (250, 152, 44)), (1.0, (255, 250, 214))])
LUT_GRAY = make_lut([(0.0, (10, 10, 14)), (1.0, (238, 240, 250))])


# --------------------------------------------------------------------------
# small drawing helpers
# --------------------------------------------------------------------------
def tile_maps(maps: np.ndarray, cols: int, rows: int, cell: int) -> np.ndarray:
    """Lay N feature maps out in a rows x cols mosaic, each normalised to 0-255."""
    n = cols * rows
    h, w = maps.shape[1], maps.shape[2]
    a = maps[:n]
    if a.shape[0] < n:
        a = np.concatenate([a, np.zeros((n - a.shape[0], h, w), dtype=a.dtype)])
    lo = a.min(axis=(1, 2), keepdims=True)
    hi = a.max(axis=(1, 2), keepdims=True)
    v = ((a - lo) / (hi - lo + 1e-6) * 255.0).astype(np.uint8)

    s = max(1, cell - 1)
    v = v[:, (np.arange(s) * h) // s][:, :, (np.arange(s) * w) // s]
    canvas = np.zeros((rows, cell, cols, cell), dtype=np.uint8)
    canvas[:, :s, :, :s] = v.reshape(rows, cols, s, s).transpose(0, 2, 1, 3)
    return canvas.reshape(rows * cell, cols * cell)


def to_surface(gray: np.ndarray, lut=LUT_FEAT) -> pygame.Surface:
    return pygame.surfarray.make_surface(lut[gray].transpose(1, 0, 2))


class Painter:
    def __init__(self, surface):
        self.s = surface
        self.f9 = pygame.font.SysFont("consolas", 11)
        self.f11 = pygame.font.SysFont("consolas", 13)
        self.f13 = pygame.font.SysFont("consolas", 15, bold=True)
        self.f18 = pygame.font.SysFont("consolas", 20, bold=True)

    def text(self, msg, x, y, color=TEXT, font=None):
        font = font or self.f11
        self.s.blit(font.render(str(msg), True, color), (int(x), int(y)))

    def right(self, msg, x, y, color=TEXT, font=None):
        font = font or self.f11
        img = font.render(str(msg), True, color)
        self.s.blit(img, (int(x - img.get_width()), int(y)))

    def panel(self, rect, title=None, accent=ACCENT):
        pygame.draw.rect(self.s, PANEL, rect, border_radius=6)
        pygame.draw.rect(self.s, BORDER, rect, 1, border_radius=6)
        if title:
            x, y, w, _ = rect
            pygame.draw.rect(self.s, accent, (x + 1, y + 1, 4, 22))
            self.text(title, x + 14, y + 6, TEXT, self.f13)

    def label(self, msg, x, y, color=DIM):
        self.text(msg, x, y, color, self.f9)

    def bar(self, x, y, w, h, frac, color, bg=PANEL2):
        pygame.draw.rect(self.s, bg, (x, y, w, h), border_radius=3)
        fill = int(max(0.0, min(1.0, frac)) * w)
        if fill > 1:
            pygame.draw.rect(self.s, color, (x, y, fill, h), border_radius=3)

    def chart(self, rect, series, color, title, unit=""):
        x, y, w, h = rect
        pygame.draw.rect(self.s, PANEL2, rect, border_radius=4)
        pygame.draw.rect(self.s, BORDER, rect, 1, border_radius=4)
        self.label(title, x + 6, y + 4)
        if len(series) >= 2:
            lo, hi = float(min(series)), float(max(series))
            if hi - lo < 1e-9:
                hi = lo + 1.0
            n = len(series)
            inner_y, inner_h = y + 18, h - 24
            pts = [
                (x + 4 + i * (w - 9) / (n - 1),
                 inner_y + inner_h - (v - lo) / (hi - lo) * inner_h)
                for i, v in enumerate(series)
            ]
            pygame.draw.lines(self.s, color, False, pts, 2)
            self.right(f"{series[-1]:.1f}{unit}", x + w - 6, y + 4, color, self.f9)
        else:
            self.label("collecting...", x + 6, y + h / 2 - 6)


# --------------------------------------------------------------------------
# the pipeline shown in the navigator
# --------------------------------------------------------------------------
PIPELINE = [
    ("env.step(a) x4 frames", "rl/env.py:58", "MarioGame physics"),
    ("render_obs -> 84x84 u8", "mario/raster.py:82", "numpy rasteriser"),
    ("frame stack -> 4x84x84", "rl/env.py:112", "deque(maxlen=4)"),
    ("conv1 8x8 s4 -> 32@20x20", "rl/model.py:32", "8,224 params"),
    ("conv2 4x4 s2 -> 64@9x9", "rl/model.py:33", "32,832 params"),
    ("conv3 3x3 s1 -> 64@7x7", "rl/model.py:34", "36,928 params"),
    ("fc 3136 -> 512", "rl/model.py:35", "1,606,144 params"),
    ("pi head -> 7 logits", "rl/model.py:36", "policy"),
    ("V head -> 1 scalar", "rl/model.py:37", "value"),
    ("GAE(lambda) + PPO clip", "rl/ppo.py:236", "training only"),
    ("checkpoint.save()", "rl/ppo.py:120", "weights + lr + step"),
]


# --------------------------------------------------------------------------
class Dashboard:
    def __init__(self, args):
        self.args = args
        self.run_dir = args.run
        self.ckpt_path = os.path.join(self.run_dir, "checkpoint.pt")
        self.status_path = os.path.join(self.run_dir, "status.json")
        os.makedirs(self.run_dir, exist_ok=True)

        self.device = torch.device(
            "cuda" if (args.device == "auto" and torch.cuda.is_available())
            else ("cpu" if args.device == "auto" else args.device)
        )
        self.env = MarioEnv(max_steps=args.max_steps)
        self.model = ActorCritic(self.env.n_actions).to(self.device).eval()
        self.ckpt_mtime = 0.0
        self.trained_steps = 0
        self.loaded = self.reload_checkpoint(force=True)

        self.status = {}
        self.status_mtime = 0.0
        self.trainer_proc = None

        self.obs = self.env.reset()
        self.paused = False
        self.human = False
        self.deterministic = args.deterministic
        self.speed = 1            # game frames per display frame; 1 = original
        self.substep = 0          # position within the current 4-frame action
        self.action = 0
        self.anim = 0
        self.episodes = 0
        self.flags = 0
        self.best_progress = 0.0
        self.last_result = ""
        self.hold = 0

        self.probs = np.ones(self.env.n_actions) / self.env.n_actions
        self.value = 0.0
        self.acts = None
        self.hidden = None
        self.infer_ms = 0.0
        self.env_ms = 0.0
        self.surfaces = {}

        pygame.init()
        pygame.display.set_caption("Super Mario - Deep RL dashboard")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.canvas = pygame.Surface((VIEW_W, VIEW_H))
        self.hud_font = pygame.font.SysFont("consolas", 8, bold=True)
        self.p = Painter(self.screen)
        self.clock = pygame.time.Clock()

        if args.train:
            self.toggle_training()

    # ------------------------------------------------------------ checkpoint
    def reload_checkpoint(self, force=False) -> bool:
        if not os.path.exists(self.ckpt_path):
            return False
        mtime = os.path.getmtime(self.ckpt_path)
        if not force and mtime <= self.ckpt_mtime:
            return True
        try:
            ck = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.model.eval()
            self.trained_steps = ck.get("global_step", 0)
            self.ckpt_mtime = mtime
            return True
        except Exception:
            return False       # a half-written file; try again next tick

    def read_status(self):
        if not os.path.exists(self.status_path):
            return
        mtime = os.path.getmtime(self.status_path)
        if mtime <= self.status_mtime:
            return
        try:
            with open(self.status_path, "r", encoding="utf-8") as fh:
                self.status = json.load(fh)
            self.status_mtime = mtime
        except Exception:
            pass

    def save_snapshot(self):
        if not os.path.exists(self.ckpt_path):
            self.last_result = "nothing to save yet"
            return
        out_dir = os.path.join(self.run_dir, "snapshots")
        os.makedirs(out_dir, exist_ok=True)
        name = f"mario_{self.trained_steps}_{time.strftime('%Y%m%d-%H%M%S')}.pt"
        shutil.copy2(self.ckpt_path, os.path.join(out_dir, name))
        self.last_result = f"saved {name}"

    def toggle_training(self):
        if self.trainer_proc is not None and self.trainer_proc.poll() is None:
            self.trainer_proc.terminate()
            self.trainer_proc = None
            self.last_result = "training stopped"
            return
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py"),
               "--run", self.run_dir, "--steps", str(self.args.steps),
               "--envs", str(self.args.envs), "--workers", str(self.args.workers)]
        flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
        self.trainer_proc = subprocess.Popen(cmd, creationflags=flags)
        self.last_result = "training started"

    @property
    def training_live(self) -> bool:
        return self.trainer_proc is not None and self.trainer_proc.poll() is None

    # ----------------------------------------------------------------- logic
    def policy_step(self):
        t0 = time.perf_counter()
        with torch.no_grad():
            x = torch.as_tensor(self.obs, device=self.device).unsqueeze(0)
            logits, value, acts, hidden = self.model.forward_with_activations(x)
            probs = torch.softmax(logits, dim=-1)[0]
            action = int(torch.argmax(probs)) if self.deterministic else \
                int(torch.multinomial(probs, 1))
        self.infer_ms = (time.perf_counter() - t0) * 1000.0
        self.probs = probs.cpu().numpy()
        self.value = float(value[0])
        self.acts = [a[0].cpu().numpy() for a in acts]
        self.hidden = hidden[0].cpu().numpy()
        return action

    def advance(self):
        """Advance exactly one 60 Hz game frame -- the original game's speed.

        The agent still only looks and chooses every ``frame_skip`` frames,
        the way it was trained; the frames in between just play out the held
        action so the animation runs at full rate instead of in 4-frame jumps.
        """
        if self.substep == 0:
            self.action = self.policy_step()
            if self.human:
                self.action = action_from_keys(pygame.key.get_pressed())
            self.env.begin_action(self.action)

        t0 = time.perf_counter()
        # A human at the keyboard is read every frame; the agent is not.
        override = action_from_keys(pygame.key.get_pressed()) if self.human else None
        boundary = self.env.micro_step(override)
        self.env_ms = (time.perf_counter() - t0) * 1000.0

        self.substep += 1
        if not boundary:
            return False
        self.substep = 0
        self.obs, _, done, info = self.env.finish_action()

        self.best_progress = max(self.best_progress, info["progress"])
        if done:
            self.episodes += 1
            if info.get("flag"):
                self.flags += 1
                self.last_result = "COURSE CLEAR"
            else:
                self.last_result = f"{info['result']} at {info['progress']*100:.0f}%"
            self.hold = 90        # ~1.5 s to read the result before restarting
        return done

    # ------------------------------------------------------------- rendering
    def draw_screen1(self):
        x, y, w, h = GAME_RECT
        game = self.env.game
        banner = ""
        if game.result == "win":
            banner = "COURSE CLEAR!"
        elif game.result:
            banner = game.result.upper()
        draw_game(self.canvas, game, self.anim, self.hud_font, extra=banner)
        pygame.transform.scale(self.canvas, (w, h), self.screen.subsurface((x, y, w, h)))
        pygame.draw.rect(self.screen, BORDER, GAME_RECT, 1)

        self.p.text("SCREEN 1  ·  SUPER MARIO  ·  WORLD 1-1", x, y - 26, TEXT, self.p.f13)
        mode = "HUMAN" if self.human else ("GREEDY" if self.deterministic else "SAMPLING")
        rate = "60 fps · original speed" if self.speed == 1 else f"{self.speed}x fast"
        self.p.right(f"agent: {mode}   ·   {rate}", x + w, y - 24,
                     AMBER if self.human else GOOD, self.p.f11)

        # ---------------------------------------------------- info strip
        ix, iy, iw, ih = INFO_RECT
        self.p.panel(INFO_RECT, "EPISODE")
        g = self.env.game
        col = ix + 14
        rows = [
            ("progress", f"{g.progress*100:5.1f} %", GOOD),
            ("x / goal", f"{int(g.mario.x)} / 3168", TEXT),
            ("score", f"{g.score:06d}", TEXT),
            ("coins", f"{g.coins}", AMBER),
            ("power", ["small", "SUPER", "FIRE"][g.mario.power], AMBER),
            ("time", f"{g.time}", TEXT),
        ]
        for i, (k, v, c) in enumerate(rows):
            cx = col + (i % 3) * 168
            cy = iy + 30 + (i // 3) * 24
            self.p.label(k, cx, cy)
            self.p.text(v, cx + 72, cy - 2, c, self.p.f11)

        rx = ix + 500
        self.p.label("level progress", rx, iy + 30)
        self.p.bar(rx, iy + 44, 240, 10, g.progress, GOOD)
        self.p.label(f"episodes {self.episodes}   flags {self.flags}   "
                     f"best {self.best_progress*100:.1f}%", rx, iy + 60)
        if self.last_result:
            self.p.text(self.last_result, rx, iy + 6, AMBER, self.p.f11)

    def draw_screen2(self):
        x, y, w, h = AI_RECT
        self.p.panel(AI_RECT, "SCREEN 2  ·  WHAT THE CONVOLUTIONAL NETWORK SEES", BLUE)
        if self.acts is None:
            return

        # ------------------------------------------------ input frame stack
        self.p.label("INPUT TENSOR  ·  4 x 84 x 84 uint8  ·  oldest -> newest",
                     x + 14, y + 32)
        fw = 96
        frames = self.obs
        for i in range(4):
            surf = to_surface(frames[i], LUT_GRAY)
            surf = pygame.transform.scale(surf, (fw, fw))
            fx = x + 14 + i * (fw + 8)
            self.screen.blit(surf, (fx, y + 48))
            pygame.draw.rect(self.screen, BORDER, (fx, y + 48, fw, fw), 1)
            self.p.label(f"t-{3-i}", fx + 2, y + 48 + fw + 2)

        # ------------------------------------------------------ conv layers
        specs = [
            ("CONV1  ·  32 maps @ 20x20  ·  edges, ground line, sprites", 0, 16, 2, 24),
            ("CONV2  ·  64 maps @ 9x9  ·  shapes: gaps, blocks, enemies", 1, 16, 4, 20),
            ("CONV3  ·  64 maps @ 7x7  ·  situations worth acting on", 2, 16, 4, 16),
        ]
        yy = y + 164
        for title, idx, cols, rows, cell in specs:
            self.p.label(title, x + 14, yy)
            grid = tile_maps(self.acts[idx], cols, rows, cell)
            surf = to_surface(grid, LUT_FEAT)
            self.screen.blit(surf, (x + 14, yy + 14))
            pygame.draw.rect(self.screen, BORDER,
                             (x + 14, yy + 14, cols * cell, rows * cell), 1)
            yy += 14 + rows * cell + 10

        # ------------------------------------------------------ dense layer
        self.p.label("DENSE 512  ·  the state as the network encodes it", x + 14, yy)
        dense = self.hidden.reshape(8, 64)
        lo, hi = float(dense.min()), float(dense.max())
        norm = ((dense - lo) / (hi - lo + 1e-6) * 255).astype(np.uint8)
        surf = to_surface(np.repeat(np.repeat(norm, 5, 0), 6, 1), LUT_FEAT)
        self.screen.blit(surf, (x + 14, yy + 14))
        pygame.draw.rect(self.screen, BORDER, (x + 14, yy + 14, 64 * 6, 8 * 5), 1)

        # --------------------------------------------------- policy + value
        px = x + 438
        self.p.label("POLICY  pi(a|s)   the move it is about to make", px, y + 32)
        best = int(np.argmax(self.probs))
        for i, name in enumerate(ACTION_NAMES):
            by = y + 48 + i * 15
            colour = ACCENT if i == best else BLUE
            self.p.text(name, px, by - 3, TEXT if i == best else DIM, self.p.f9)
            self.p.bar(px + 78, by, 200, 10, float(self.probs[i]), colour)
            self.p.right(f"{self.probs[i]*100:4.1f}%", px + 336, by - 3,
                         TEXT if i == best else DIM, self.p.f9)

        vy = y + 48 + 7 * 15 + 10
        self.p.label("VALUE  V(s)   expected return from here", px, vy)
        vnorm = float(np.clip((self.value + 20) / 140.0, 0, 1))
        self.p.bar(px, vy + 16, 278, 12, vnorm, GOOD)
        self.p.right(f"{self.value:+7.2f}", px + 336, vy + 14, GOOD, self.p.f11)

        self.p.label(f"forward {self.infer_ms:5.2f} ms   env {self.env_ms:5.2f} ms   "
                     f"device {self.device}", px, vy + 36)

        hist = self.status.get("history", {})
        self.p.chart((px, vy + 58, 336, 74), hist.get("reward", [])[-160:], AMBER,
                     "mean episode reward")
        self.p.chart((px, vy + 140, 336, 74),
                     [v * 100 for v in hist.get("progress", [])[-160:]], GOOD,
                     "mean level progress", "%")

    def draw_navigator(self):
        x, y, w, h = NAV_RECT
        self.p.panel(NAV_RECT, "NAVIGATOR  ·  THE PYTHON THAT DRIVES THE MODEL", AMBER)

        live_stage = (self.anim // 6) % 9        # animates the inference path
        for i, (name, where, note) in enumerate(PIPELINE):
            row_y = y + 34 + i * 23
            training_row = i >= 9
            active = (i == live_stage) or (training_row and self.training_live)
            if active:
                pygame.draw.rect(self.screen, (38, 32, 40),
                                 (x + 8, row_y - 3, w - 16, 21), border_radius=3)
            colour = AMBER if active else (DIM if training_row and not self.training_live else TEXT)
            self.p.text(f"{i+1:2d}", x + 14, row_y, DIM, self.p.f9)
            self.p.text(name, x + 36, row_y, colour, self.p.f11)
            self.p.text(where, x + 300, row_y, BLUE if active else DIM, self.p.f9)
            self.p.text(note, x + 440, row_y, DIM, self.p.f9)

        # ------------------------------------------------------- metrics
        mx = x + 578
        st = self.status
        trained = st.get("global_step", self.trained_steps)
        total = max(1, st.get("total_steps", self.args.steps))
        rows = [
            ("env steps", f"{trained:,}"),
            ("updates", f"{st.get('updates', 0):,}"),
            ("episodes", f"{st.get('episodes', 0):,}"),
            ("flags reached", f"{st.get('wins', 0):,}"),
            ("mean reward", f"{st.get('mean_reward', 0.0):.1f}"),
            ("mean progress", f"{st.get('mean_progress', 0.0)*100:.1f}%"),
            ("best progress", f"{st.get('best_progress', 0.0)*100:.1f}%"),
            ("entropy", f"{st.get('entropy', 0.0):.3f}"),
            ("learning rate", f"{st.get('lr', 0.0):.2e}"),
            ("train speed", f"{st.get('fps', 0.0):.0f}/s"),
        ]
        for i, (k, v) in enumerate(rows):
            ry = y + 34 + i * 23
            self.p.label(k, mx, ry + 2)
            self.p.right(v, x + w - 14, ry, TEXT, self.p.f11)

        self.p.label("training budget", mx, y + h - 34)
        self.p.bar(mx, y + h - 20, 196, 8, trained / total,
                   ACCENT if self.training_live else DIM)

    def draw_header(self):
        pygame.draw.rect(self.screen, PANEL, (0, 0, WIDTH, 58))
        pygame.draw.line(self.screen, BORDER, (0, 58), (WIDTH, 58))
        self.p.text("SUPER MARIO  ·  DEEP REINFORCEMENT LEARNING", 16, 8, TEXT, self.p.f18)
        self.p.label("PPO + convolutional actor-critic   ·   learns to dodge enemies, "
                     "clear gaps and reach the flag", 18, 34)

        state = "TRAINING LIVE" if self.training_live else (
            "READY" if self.loaded else "UNTRAINED (random weights)")
        if self.paused:
            state += "  ·  PAUSED"
        colour = ACCENT if self.training_live else (GOOD if self.loaded else DIM)
        pygame.draw.circle(self.screen, colour, (WIDTH - 392, 16), 5)
        self.p.text(state, WIDTH - 380, 8, colour, self.p.f13)
        self.p.label(f"run {self.run_dir}   ·   trained {self.trained_steps:,} steps",
                     WIDTH - 380, 26)
        self.p.right("T train   S save   R reset   D greedy   H human   F fast   Esc quit",
                     WIDTH - 16, 42, DIM, self.p.f9)

    # ------------------------------------------------------------------ loop
    def run(self):
        running = True
        tick = 0
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_t:
                        self.toggle_training()
                    elif event.key == pygame.K_s:
                        self.save_snapshot()
                    elif event.key == pygame.K_r:
                        self.obs = self.env.reset()
                        self.substep = 0
                        self.hold = 0
                    elif event.key == pygame.K_d:
                        self.deterministic = not self.deterministic
                    elif event.key == pygame.K_h:
                        self.human = not self.human
                    elif event.key == pygame.K_f:
                        self.speed = {1: 2, 2: 4, 4: 1}[self.speed]

            tick += 1
            if tick % 45 == 0:
                self.loaded = self.reload_checkpoint() or self.loaded
                self.read_status()

            if self.hold > 0:
                self.hold -= 1
                if self.hold == 0:
                    self.obs = self.env.reset()
                    self.substep = 0
            elif not self.paused:
                for _ in range(self.speed):
                    if self.advance():
                        break
            else:
                self.policy_step()

            self.anim += 1
            self.screen.fill(BG)
            self.draw_header()
            self.draw_screen1()
            self.draw_screen2()
            self.draw_navigator()
            pygame.display.flip()
            self.clock.tick(60)

        if self.trainer_proc is not None and self.trainer_proc.poll() is None:
            self.trainer_proc.terminate()
        pygame.quit()


def main():
    p = argparse.ArgumentParser(description="Mario RL dashboard: game + CNN internals")
    p.add_argument("--run", default=os.path.join("runs", "mario"))
    p.add_argument("--train", action="store_true", help="start training immediately")
    p.add_argument("--steps", type=int, default=6_000_000)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--max-steps", type=int, default=2500)
    Dashboard(p.parse_args()).run()


if __name__ == "__main__":
    main()
