"""The game engine: one deterministic frame at a time, no rendering, no pygame.

``MarioGame.step(action)`` advances exactly one 60 Hz frame. Everything the
renderer or the RL environment needs is plain attributes on the instance, so
the same engine drives the human game, the training envs and the dashboard.
"""

from .constants import (
    ACTIONS,
    FRAMES_PER_TIME_UNIT,
    MAX_FIREBALLS,
    PTS_BRICK,
    PTS_COIN,
    PTS_FLAG,
    PTS_POWERUP,
    PTS_STOMP,
    STOMP_BOUNCE,
    TILE,
    TIME_START,
    T_BRICK,
    T_EMPTY,
    T_QUESTION,
    T_USED,
    VIEW_W,
)
from .entities import (
    Bump,
    BlockCoin,
    Fireball,
    FireFlower,
    Goomba,
    Koopa,
    Mario,
    Mushroom,
    Star,
)
from .level import (
    COIN_BRICKS,
    GOAL_X,
    GOOMBAS,
    GROUND_ROW,
    KOOPAS,
    LEVEL_H,
    LEVEL_PX,
    LEVEL_W,
    build_tiles,
    coin_positions,
    question_contents,
)

SPAWN_MARGIN = 32       # how far off the right edge enemies wake up
DESPAWN_MARGIN = 64     # how far behind the camera they are dropped


class MarioGame:
    """A single playthrough of World 1-1."""

    def __init__(self, time_limit: int = TIME_START):
        self.width = LEVEL_W
        self.height = LEVEL_H
        self.level_px = LEVEL_PX
        self.time_limit = time_limit
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self):
        self.tiles = build_tiles()
        self.qcontent = question_contents()
        self.coin_bricks = set(COIN_BRICKS)
        self.floating_coins = coin_positions()

        self.mario = Mario(2 * TILE, (GROUND_ROW - 1) * TILE)
        self.enemies = []
        self.items = []
        self.fireballs = []
        self.effects = []

        spawns = [(x, "goomba") for x in GOOMBAS] + [(x, "koopa") for x in KOOPAS]
        self._spawns = sorted(spawns)
        self._spawn_i = 0

        self.cam_x = 0.0
        self.frame = 0
        self.time = self.time_limit
        self.coins = 0
        self.score = 0
        self.stomps = 0
        self.powerups = 0
        self.bricks_broken = 0
        self.jumps = 0
        self.max_x = float(self.mario.x)
        self.done = False
        self.result = None          # 'win' | 'death' | 'pit' | 'time'
        return self

    # ------------------------------------------------------------- callbacks
    def on_jump(self):
        self.jumps += 1

    def spawn_fireball(self, mario):
        if len(self.fireballs) >= MAX_FIREBALLS:
            return
        x = mario.x + (mario.w if mario.face > 0 else -8)
        self.fireballs.append(Fireball(x, mario.y + 6, mario.face))

    def bump_block(self, tx, ty, mario):
        """Mario's head hit the tile at (tx, ty)."""
        tile = self.tiles[ty, tx]

        if tile == T_QUESTION:
            content = self.qcontent.pop((tx, ty), "coin")
            self.tiles[ty, tx] = T_USED
            self.effects.append(Bump(tx, ty))
            if content == "coin":
                self.coins += 1
                self.score += PTS_COIN
                self.effects.append(BlockCoin(tx * TILE + 3, (ty - 1) * TILE))
            elif content == "mushroom":
                item_y = ty * TILE + 2
                if mario.power == 0:
                    self.items.append(Mushroom(tx * TILE + 1, item_y))
                else:
                    self.items.append(FireFlower(tx * TILE + 1, item_y))
            elif content == "star":
                self.items.append(Star(tx * TILE + 1, ty * TILE + 2))
            # 'none' -> the box was empty, it just turns used

        elif tile == T_BRICK:
            if (tx, ty) in self.coin_bricks:
                self.coin_bricks.discard((tx, ty))
                self.tiles[ty, tx] = T_USED
                self.coins += 1
                self.score += PTS_COIN
                self.effects.append(Bump(tx, ty))
                self.effects.append(BlockCoin(tx * TILE + 3, (ty - 1) * TILE))
            elif mario.power > 0:
                self.tiles[ty, tx] = T_EMPTY
                self.score += PTS_BRICK
                self.bricks_broken += 1
                self.effects.append(Bump(tx, ty, debris=True))
            else:
                self.effects.append(Bump(tx, ty))

    # ------------------------------------------------------------------ step
    def step(self, action: int):
        """Advance one frame. ``action`` indexes ``constants.ACTIONS``."""
        if self.done:
            return
        left, right, jump, run = ACTIONS[action]

        self.frame += 1
        if self.frame % FRAMES_PER_TIME_UNIT == 0:
            self.time -= 1
            if self.time <= 0:
                self.time = 0
                self._finish("time")
                return

        self._wake_enemies()
        self.mario.update(self, left, right, jump, run)
        self._update_camera()

        for e in self.enemies:
            e.update(self)
        for it in self.items:
            it.update(self)
        for fb in self.fireballs:
            fb.update(self)
        for fx in self.effects:
            fx.update(self)

        self._collisions()
        self._cull()

        self.max_x = max(self.max_x, self.mario.x)

        if self.mario.y > LEVEL_H * TILE + 8:
            self._finish("pit")
        elif self.mario.dead:
            self._finish("death")
        elif self.mario.x + self.mario.w >= GOAL_X:
            self.score += PTS_FLAG + self.time * 10
            self._finish("win")

    def _finish(self, result):
        self.done = True
        self.result = result

    # -------------------------------------------------------------- internals
    def _update_camera(self):
        target = self.mario.x - VIEW_W * 0.42
        target = min(target, self.level_px - VIEW_W)
        # The camera never scrolls back, exactly like the original.
        self.cam_x = max(0.0, max(self.cam_x, target))
        if self.mario.x < self.cam_x:
            self.mario.x = self.cam_x
            self.mario.vx = 0.0

    def _wake_enemies(self):
        limit = self.cam_x + VIEW_W + SPAWN_MARGIN
        while self._spawn_i < len(self._spawns) and self._spawns[self._spawn_i][0] * TILE < limit:
            col, kind = self._spawns[self._spawn_i]
            self._spawn_i += 1
            if kind == "goomba":
                e = Goomba(col * TILE + 1, (GROUND_ROW - 1) * TILE + 2)
            else:
                e = Koopa(col * TILE + 1, (GROUND_ROW - 1) * TILE - 6)
            self.enemies.append(e)

    @staticmethod
    def _stomping(m, e) -> bool:
        """True when Mario is coming down onto the top of ``e``."""
        return m.vy > 0 and (m.y + m.h - m.vy) <= e.y + 8

    def _collisions(self):
        m = self.mario
        if m.dead:
            return

        # ------------------------------------------------- Mario vs enemies
        for e in self.enemies:
            if not e.alive or getattr(e, "flipped", False):
                continue
            if getattr(e, "squash", 0) > 0:
                continue
            if not m.overlaps(e):
                continue

            if m.star > 0:
                e.kill(self)
                self.stomps += 1
                self.score += PTS_STOMP
                continue

            if e.kind == "koopa" and e.state == "shell":
                if self._stomping(m, e):
                    m.vy = STOMP_BOUNCE
                e.kick(self, 1 if m.cx < e.cx else -1)
                continue

            if e.kind == "koopa" and e.state == "slide":
                if self._stomping(m, e):
                    m.vy = STOMP_BOUNCE
                    e.stomp(self)
                else:
                    m.take_damage(self)
                continue

            if self._stomping(m, e):
                e.stomp(self)
                m.vy = STOMP_BOUNCE
                self.stomps += 1
                self.score += PTS_STOMP
            else:
                m.take_damage(self)
                if m.dead:
                    return

        # ------------------------------------------- sliding shells vs enemies
        for shell in self.enemies:
            if shell.kind != "koopa" or shell.state != "slide" or not shell.alive:
                continue
            for other in self.enemies:
                if other is shell or not other.alive or getattr(other, "flipped", False):
                    continue
                if shell.overlaps(other):
                    other.kill(self)
                    self.stomps += 1
                    self.score += PTS_STOMP

        # ---------------------------------------------- fireballs vs enemies
        for fb in self.fireballs:
            if not fb.alive:
                continue
            for e in self.enemies:
                if not e.alive or getattr(e, "flipped", False):
                    continue
                if fb.overlaps(e):
                    e.kill(self)
                    fb.alive = False
                    self.stomps += 1
                    self.score += PTS_STOMP
                    break

        # ------------------------------------------------------- items
        for it in self.items:
            if it.alive and it.emerge == 0 and m.overlaps(it):
                it.collect(self)
                it.alive = False
                self.powerups += 1
                self.score += PTS_POWERUP

        # ----------------------------------------------- free-floating coins
        if self.floating_coins:
            tx0 = int(m.x // TILE)
            tx1 = int((m.x + m.w - 1) // TILE)
            for tx in range(tx0, tx1 + 1):
                ty = self.floating_coins.get(tx)
                if ty is None:
                    continue
                if m.y < (ty + 1) * TILE and m.y + m.h > ty * TILE:
                    del self.floating_coins[tx]
                    self.coins += 1
                    self.score += PTS_COIN

    def _cull(self):
        left_edge = self.cam_x - DESPAWN_MARGIN
        self.enemies = [e for e in self.enemies if e.alive and e.x + e.w > left_edge]
        self.items = [i for i in self.items if i.alive]
        self.fireballs = [f for f in self.fireballs if f.alive]
        self.effects = [f for f in self.effects if f.alive]

    # -------------------------------------------------------------- reporting
    @property
    def progress(self) -> float:
        """0..1 fraction of the level completed."""
        return min(1.0, self.max_x / GOAL_X)

    def snapshot(self) -> dict:
        return {
            "x": self.mario.x,
            "max_x": self.max_x,
            "progress": self.progress,
            "score": self.score,
            "coins": self.coins,
            "time": self.time,
            "power": self.mario.power,
            "frame": self.frame,
            "result": self.result,
        }
