"""Shared constants for the Super Mario World 1-1 clone and its RL observation."""

# ------------------------------------------------------------------ geometry
TILE = 16
VIEW_TILES_W = 16
VIEW_TILES_H = 15
VIEW_W = VIEW_TILES_W * TILE          # 256 px, the classic NES width
VIEW_H = VIEW_TILES_H * TILE          # 240 px

OBS_SIZE = 84                          # CNN input is 84x84 grayscale

# ------------------------------------------------------------------ tile ids
T_EMPTY = 0
T_GROUND = 1
T_BRICK = 2
T_QUESTION = 3
T_USED = 4
T_PIPE = 5
T_STAIR = 6
T_FLAGPOLE = 7
T_CASTLE = 8
T_HARD = 9

SOLID_TILES = (T_GROUND, T_BRICK, T_QUESTION, T_USED, T_PIPE, T_STAIR, T_HARD)

SOLID_MASK = [False] * 16
for _t in SOLID_TILES:
    SOLID_MASK[_t] = True

# Grayscale value each tile gets in the 84x84 observation the CNN sees.
# Solids sit in a 90-140 band, interactables higher, Mario brightest.
TILE_SHADE = [
    0,      # empty
    90,     # ground
    140,    # brick
    190,    # question block
    60,     # used block
    110,    # pipe
    100,    # stair
    45,     # flagpole
    75,     # castle
    120,    # hard block
]

SHADE_ENEMY = 165
SHADE_SHELL = 175
SHADE_ITEM = 230
SHADE_COIN = 215
SHADE_FIRE = 245
SHADE_MARIO = 255

# ------------------------------------------------------------------ physics
# Matched to the original's pacing: max walk ~1.6 px/frame and max run
# ~2.6 px/frame, so crossing this 3392 px level flat out takes about 22 s
# rather than 16. A tapped jump clears ~1.8 tiles, a held one ~4.3, and a
# held run-jump ~5 -- the same reach the NES game gives you.
GRAVITY = 0.40
GRAVITY_HOLD = 0.16          # lighter gravity while the jump button is held
MAX_FALL = 5.0
JUMP_BASE = 4.7
JUMP_SPEED_BONUS = 0.12      # running makes you jump higher, like the original

WALK_ACC = 0.08
RUN_ACC = 0.10
AIR_ACC = 0.07
FRICTION = 0.07
MAX_WALK = 1.6
MAX_RUN = 2.6

COYOTE_FRAMES = 5            # grace period to jump after leaving a ledge
JUMP_BUFFER_FRAMES = 6       # grace period for pressing jump before landing
STOMP_BOUNCE = -4.0
DAMAGE_INVULN = 90

# ------------------------------------------------------------------ entities
GOOMBA_SPEED = 0.55
KOOPA_SPEED = 0.50
SHELL_SPEED = 3.5
SHELL_WAKE_FRAMES = 420
MUSHROOM_SPEED = 0.80
STAR_SPEED = 1.2
STAR_BOUNCE = -4.0
STAR_DURATION = 600
FIREBALL_SPEED = 4.0
FIREBALL_BOUNCE = -3.5
FIREBALL_LIFE = 220
MAX_FIREBALLS = 2

# ------------------------------------------------------------------ scoring
PTS_STOMP = 100
PTS_COIN = 200
PTS_POWERUP = 1000
PTS_BRICK = 50
PTS_FLAG = 5000

TIME_START = 400
FRAMES_PER_TIME_UNIT = 24

# ------------------------------------------------------------------ actions
# (left, right, jump, run/fire) -- the classic SIMPLE_MOVEMENT action set.
ACTIONS = [
    (False, False, False, False),   # 0  NOOP
    (False, True,  False, False),   # 1  right
    (False, True,  True,  False),   # 2  right + A
    (False, True,  False, True),    # 3  right + B
    (False, True,  True,  True),    # 4  right + A + B
    (False, False, True,  False),   # 5  A
    (True,  False, False, False),   # 6  left
]

ACTION_NAMES = ["NOOP", "RIGHT", "RIGHT+A", "RIGHT+B", "RIGHT+A+B", "A", "LEFT"]
N_ACTIONS = len(ACTIONS)
