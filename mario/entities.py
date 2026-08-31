"""Mario, the enemies, the power-ups and the tile-collision helpers.

Entities never import the game module: they only ever receive a ``world``
object that exposes ``tiles``, ``width``, ``height`` and a few callbacks.
"""

from .constants import (
    AIR_ACC,
    DAMAGE_INVULN,
    FIREBALL_BOUNCE,
    FIREBALL_LIFE,
    FIREBALL_SPEED,
    FRICTION,
    GOOMBA_SPEED,
    GRAVITY,
    GRAVITY_HOLD,
    JUMP_BASE,
    JUMP_BUFFER_FRAMES,
    JUMP_SPEED_BONUS,
    KOOPA_SPEED,
    MAX_FALL,
    MAX_RUN,
    MAX_WALK,
    MUSHROOM_SPEED,
    RUN_ACC,
    SHELL_SPEED,
    SHELL_WAKE_FRAMES,
    SOLID_MASK,
    STAR_BOUNCE,
    STAR_DURATION,
    STAR_SPEED,
    TILE,
    WALK_ACC,
    COYOTE_FRAMES,
)


# --------------------------------------------------------------------------
# tile collision helpers
# --------------------------------------------------------------------------
def tile_solid(world, tx: int, ty: int) -> bool:
    """True if the tile at (tx, ty) blocks movement. Level edges are walls."""
    if tx < 0 or tx >= world.width:
        return True
    if ty < 0 or ty >= world.height:
        return False            # open sky above, open pit below
    return SOLID_MASK[world.tiles[ty, tx]]


def move_x(world, e, dx: float) -> bool:
    """Move on X and push back out of solids. Returns True if a wall was hit."""
    e.x += dx
    if dx == 0.0:
        return False
    ty0 = int(e.y // TILE)
    ty1 = int((e.y + e.h - 1) // TILE)
    if dx > 0:
        tx = int((e.x + e.w - 1) // TILE)
        for ty in range(ty0, ty1 + 1):
            if tile_solid(world, tx, ty):
                e.x = tx * TILE - e.w
                e.vx = 0.0
                return True
    else:
        tx = int(e.x // TILE)
        for ty in range(ty0, ty1 + 1):
            if tile_solid(world, tx, ty):
                e.x = (tx + 1) * TILE
                e.vx = 0.0
                return True
    return False


def move_y(world, e, dy: float):
    """Move on Y and resolve solids.

    Sets ``e.on_ground``. When the entity bonks its head, returns the
    (tx, ty) of the struck tile -- the one nearest its centre, as in the
    original game -- otherwise returns None.
    """
    e.y += dy
    e.on_ground = False
    if dy == 0.0:
        return None
    tx0 = int(e.x // TILE)
    tx1 = int((e.x + e.w - 1) // TILE)
    if dy > 0:
        ty = int((e.y + e.h - 1) // TILE)
        for tx in range(tx0, tx1 + 1):
            if tile_solid(world, tx, ty):
                e.y = ty * TILE - e.h
                e.vy = 0.0
                e.on_ground = True
                return None
    else:
        ty = int(e.y // TILE)
        best, best_dist = None, 1e9
        for tx in range(tx0, tx1 + 1):
            if tile_solid(world, tx, ty):
                dist = abs((tx + 0.5) * TILE - (e.x + e.w * 0.5))
                if dist < best_dist:
                    best, best_dist = tx, dist
        if best is not None:
            e.y = (ty + 1) * TILE
            e.vy = 0.0
            return (best, ty)
    return None


def fits(world, x: float, y: float, w: int, h: int) -> bool:
    """True if a w x h box at (x, y) overlaps no solid tile."""
    for ty in range(int(y // TILE), int((y + h - 1) // TILE) + 1):
        for tx in range(int(x // TILE), int((x + w - 1) // TILE) + 1):
            if tile_solid(world, tx, ty):
                return False
    return True


def ground_ahead(world, e, direction: int) -> bool:
    """True if there is floor just past the entity's leading edge."""
    probe_x = e.x + e.w + 1 if direction > 0 else e.x - 1
    return tile_solid(world, int(probe_x // TILE), int((e.y + e.h + 1) // TILE))


# --------------------------------------------------------------------------
# base entity
# --------------------------------------------------------------------------
class Entity:
    kind = "entity"

    def __init__(self, x, y, w, h):
        self.x = float(x)
        self.y = float(y)
        self.w = int(w)
        self.h = int(h)
        self.vx = 0.0
        self.vy = 0.0
        self.on_ground = False
        self.alive = True

    @property
    def cx(self):
        return self.x + self.w * 0.5

    @property
    def cy(self):
        return self.y + self.h * 0.5

    def overlaps(self, o) -> bool:
        return (
            self.x < o.x + o.w
            and self.x + self.w > o.x
            and self.y < o.y + o.h
            and self.y + self.h > o.y
        )

    def apply_gravity(self, g=GRAVITY):
        self.vy = min(self.vy + g, MAX_FALL)


# --------------------------------------------------------------------------
# Mario
# --------------------------------------------------------------------------
class Mario(Entity):
    kind = "mario"

    SMALL_H = 16
    BIG_H = 26

    def __init__(self, x, y):
        super().__init__(x, y, 12, Mario.SMALL_H)
        self.power = 0            # 0 small, 1 big, 2 fire
        self.face = 1
        self.invuln = 0
        self.star = 0
        self.coyote = 0
        self.jump_buffer = 0
        self.jump_held = False
        self.prev_run = False
        self.pending_grow = 0     # target power once there is headroom
        self.dead = False
        self.walk_anim = 0.0

    # ------------------------------------------------------------------ size
    def _resize(self, world, new_power) -> bool:
        target_h = Mario.SMALL_H if new_power == 0 else Mario.BIG_H
        new_y = self.y + self.h - target_h
        if target_h > self.h and not fits(world, self.x, new_y, self.w, target_h):
            return False          # no headroom yet, try again next frame
        self.y = new_y
        self.h = target_h
        self.power = new_power
        return True

    def grow(self, world, to_power):
        """Request a power-up. Applied as soon as Mario has room to expand."""
        to_power = max(self.power, to_power)
        if to_power == self.power:
            return
        if not self._resize(world, to_power):
            self.pending_grow = to_power

    def take_damage(self, world):
        if self.invuln > 0 or self.star > 0 or self.dead:
            return
        if self.power > 0:
            self._resize(world, 0)
            self.invuln = DAMAGE_INVULN
        else:
            self.dead = True

    # ---------------------------------------------------------------- update
    def update(self, world, left, right, jump, run):
        if self.dead:
            self.apply_gravity()
            self.y += self.vy
            return

        if self.pending_grow and self._resize(world, self.pending_grow):
            self.pending_grow = 0
        if self.invuln > 0:
            self.invuln -= 1
        if self.star > 0:
            self.star -= 1

        # ------------------------------------------------------ horizontal
        max_speed = MAX_RUN if run else MAX_WALK
        acc = (RUN_ACC if run else WALK_ACC) if self.on_ground else AIR_ACC
        if left and not right:
            self.vx -= acc
            self.face = -1
        elif right and not left:
            self.vx += acc
            self.face = 1
        elif self.on_ground:
            if self.vx > 0:
                self.vx = max(0.0, self.vx - FRICTION)
            else:
                self.vx = min(0.0, self.vx + FRICTION)
        self.vx = max(-max_speed, min(max_speed, self.vx))

        # ------------------------------------------------------------ jump
        if jump and not self.jump_held:
            self.jump_buffer = JUMP_BUFFER_FRAMES
        self.jump_held = jump
        if self.jump_buffer > 0:
            self.jump_buffer -= 1
        if self.coyote > 0:
            self.coyote -= 1

        if self.jump_buffer > 0 and self.coyote > 0:
            self.vy = -(JUMP_BASE + JUMP_SPEED_BONUS * abs(self.vx))
            self.jump_buffer = 0
            self.coyote = 0
            self.on_ground = False
            world.on_jump()

        g = GRAVITY_HOLD if (self.jump_held and self.vy < 0) else GRAVITY
        self.apply_gravity(g)

        # ------------------------------------------------------------ move
        move_x(world, self, self.vx)
        bumped = move_y(world, self, self.vy)
        if bumped is not None:
            world.bump_block(bumped[0], bumped[1], self)
        if self.on_ground:
            self.coyote = COYOTE_FRAMES

        if abs(self.vx) > 0.1:
            self.walk_anim += abs(self.vx) * 0.12

        # ------------------------------------------------------- fireballs
        if run and not self.prev_run and self.power == 2:
            world.spawn_fireball(self)
        self.prev_run = run


# --------------------------------------------------------------------------
# enemies
# --------------------------------------------------------------------------
class Goomba(Entity):
    kind = "goomba"
    stompable = True

    def __init__(self, x, y):
        super().__init__(x, y, 14, 14)
        self.dir = -1
        self.squash = 0
        self.flipped = False      # knocked over by a shell / fireball

    def stomp(self, world):
        self.squash = 24
        self.vx = 0.0

    def kill(self, world):
        """Killed sideways -- tumbles off the screen."""
        self.flipped = True
        self.vy = -6.0

    def update(self, world):
        if self.flipped:
            self.apply_gravity()
            self.y += self.vy
            self.x += self.dir * 0.6
            if self.y > world.height * TILE + 32:
                self.alive = False
            return
        if self.squash > 0:
            self.squash -= 1
            if self.squash == 0:
                self.alive = False
            return
        self.apply_gravity()
        self.vx = self.dir * GOOMBA_SPEED
        if move_x(world, self, self.vx):
            self.dir = -self.dir
        move_y(world, self, self.vy)
        if self.y > world.height * TILE + 32:
            self.alive = False


class Koopa(Entity):
    kind = "koopa"
    stompable = True

    WALK_H = 22
    SHELL_H = 14

    def __init__(self, x, y):
        super().__init__(x, y, 14, Koopa.WALK_H)
        self.dir = -1
        self.state = "walk"       # walk | shell | slide
        self.wake = 0
        self.flipped = False

    def _to_shell(self):
        self.y += self.h - Koopa.SHELL_H
        self.h = Koopa.SHELL_H
        self.state = "shell"
        self.wake = SHELL_WAKE_FRAMES
        self.vx = 0.0

    def _to_walk(self):
        self.y -= Koopa.WALK_H - self.h
        self.h = Koopa.WALK_H
        self.state = "walk"

    def stomp(self, world):
        if self.state == "walk":
            self._to_shell()
        elif self.state == "slide":
            self.state = "shell"
            self.vx = 0.0
            self.wake = SHELL_WAKE_FRAMES
        else:
            self.kick(world, 1 if world.mario.cx < self.cx else -1)

    def kick(self, world, direction):
        self.state = "slide"
        self.dir = direction
        self.wake = 0

    def kill(self, world):
        self.flipped = True
        self.vy = -6.0

    @property
    def dangerous_shell(self):
        return self.state == "slide"

    def update(self, world):
        if self.flipped:
            self.apply_gravity()
            self.y += self.vy
            self.x += self.dir * 0.6
            if self.y > world.height * TILE + 32:
                self.alive = False
            return

        self.apply_gravity()
        if self.state == "walk":
            self.vx = self.dir * KOOPA_SPEED
        elif self.state == "slide":
            self.vx = self.dir * SHELL_SPEED
        else:
            self.vx = 0.0
            self.wake -= 1
            if self.wake <= 0 and fits(world, self.x, self.y - (Koopa.WALK_H - self.h),
                                       self.w, Koopa.WALK_H):
                self._to_walk()

        if move_x(world, self, self.vx):
            self.dir = -self.dir
        move_y(world, self, self.vy)
        if self.y > world.height * TILE + 32:
            self.alive = False


# --------------------------------------------------------------------------
# items
# --------------------------------------------------------------------------
class Mushroom(Entity):
    kind = "mushroom"

    def __init__(self, x, y):
        super().__init__(x, y, 14, 14)
        self.dir = 1
        self.emerge = 16          # rises out of the block first

    def update(self, world):
        if self.emerge > 0:
            self.emerge -= 1
            self.y -= 1.0
            return
        self.apply_gravity()
        self.vx = self.dir * MUSHROOM_SPEED
        if move_x(world, self, self.vx):
            self.dir = -self.dir
        move_y(world, self, self.vy)
        if self.y > world.height * TILE + 32:
            self.alive = False

    def collect(self, world):
        world.mario.grow(world, 1)


class FireFlower(Entity):
    kind = "flower"

    def __init__(self, x, y):
        super().__init__(x, y, 14, 14)
        self.emerge = 16
        self.anim = 0

    def update(self, world):
        self.anim += 1
        if self.emerge > 0:
            self.emerge -= 1
            self.y -= 1.0

    def collect(self, world):
        world.mario.grow(world, 2)


class Star(Entity):
    kind = "star"

    def __init__(self, x, y):
        super().__init__(x, y, 14, 14)
        self.dir = 1
        self.emerge = 16

    def update(self, world):
        if self.emerge > 0:
            self.emerge -= 1
            self.y -= 1.0
            return
        self.apply_gravity()
        self.vx = self.dir * STAR_SPEED
        if move_x(world, self, self.vx):
            self.dir = -self.dir
        move_y(world, self, self.vy)
        if self.on_ground:
            self.vy = STAR_BOUNCE
        if self.y > world.height * TILE + 32:
            self.alive = False

    def collect(self, world):
        world.mario.star = STAR_DURATION


class Fireball(Entity):
    kind = "fireball"

    def __init__(self, x, y, direction):
        super().__init__(x, y, 8, 8)
        self.dir = direction
        self.life = FIREBALL_LIFE
        self.anim = 0

    def update(self, world):
        self.anim += 1
        self.life -= 1
        if self.life <= 0:
            self.alive = False
            return
        self.apply_gravity()
        self.vx = self.dir * FIREBALL_SPEED
        if move_x(world, self, self.vx):
            self.alive = False
            return
        move_y(world, self, self.vy)
        if self.on_ground:
            self.vy = FIREBALL_BOUNCE
        if self.y > world.height * TILE + 32:
            self.alive = False


class BlockCoin(Entity):
    """The coin that pops out of a struck block -- purely cosmetic."""

    kind = "blockcoin"

    def __init__(self, x, y):
        super().__init__(x, y, 10, 14)
        self.vy = -7.0
        self.life = 26

    def update(self, world):
        self.life -= 1
        self.vy += 0.55
        self.y += self.vy
        if self.life <= 0:
            self.alive = False


class Bump(Entity):
    """Short-lived visual for a bumped block, plus brick debris."""

    kind = "bump"

    def __init__(self, tx, ty, debris=False):
        super().__init__(tx * TILE, ty * TILE, TILE, TILE)
        self.tx, self.ty = tx, ty
        self.life = 14 if not debris else 24
        self.debris = debris
        self.offset = 6.0

    def update(self, world):
        self.life -= 1
        self.offset = max(0.0, self.offset - 0.6)
        if self.life <= 0:
            self.alive = False
