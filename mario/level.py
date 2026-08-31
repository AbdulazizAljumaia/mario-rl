"""World 1-1: the layout data and the tilemap builder.

The level is a 212 x 15 tile grid, the same proportions as the NES original.
Rows 13 and 14 are the ground; anything above is air unless placed here.
The four pits, the four pipes, the block rows, the double staircase and the
flagpole are all laid out below so the whole level can be tweaked in one place.
"""

import numpy as np

from .constants import (
    T_BRICK,
    T_CASTLE,
    T_EMPTY,
    T_FLAGPOLE,
    T_GROUND,
    T_HARD,
    T_PIPE,
    T_QUESTION,
    T_STAIR,
    TILE,
)

LEVEL_W = 212
LEVEL_H = 15
GROUND_ROW = 13                       # rows 13..14 are solid ground
LEVEL_PX = LEVEL_W * TILE

# --------------------------------------------------------------------- ground
# Everything not covered by a segment is a pit Mario has to jump over.
GROUND_SEGMENTS = [(0, 68), (71, 85), (89, 121), (125, 152), (155, 211)]
PITS = [(69, 70), (86, 88), (122, 124), (153, 154)]

# ---------------------------------------------------------------------- pipes
# (left column, height in tiles); each pipe is two columns wide.
PIPES = [(28, 2), (38, 3), (46, 4), (57, 4)]

# --------------------------------------------------------------------- blocks
# Question blocks: (col, row, content). Content is one of
# 'coin' | 'mushroom' | 'star' | 'none'.  'mushroom' yields a super mushroom
# when Mario is small and a fire flower when he is already big, like the
# original. 'none' is an empty box -- it just bumps and turns into a used block.
QUESTION_BLOCKS = [
    (16, 9, "coin"),
    (21, 9, "mushroom"),
    (23, 9, "coin"),
    (22, 5, "coin"),
    (79, 9, "star"),
    (92, 9, "coin"),
    (93, 5, "mushroom"),
    (109, 9, "coin"),
    (110, 9, "none"),
    (111, 9, "coin"),
    (129, 9, "coin"),
    (141, 9, "mushroom"),
    (168, 9, "coin"),
]

# Breakable bricks. Big Mario smashes them, small Mario just bumps them.
BRICKS = [
    (20, 9), (22, 9), (24, 9),
    (77, 9), (78, 9), (80, 9),
    (91, 9), (93, 9),
    (91, 5), (92, 5), (94, 5), (95, 5),
    (100, 9), (101, 9),
    (128, 9), (130, 9),
    (140, 5), (141, 5), (142, 5), (143, 5),
    (160, 9), (161, 9), (162, 9),
]

# A handful of bricks hide a coin instead of shattering.
COIN_BRICKS = {(78, 9), (101, 9), (161, 9)}

# ------------------------------------------------------------------ staircases
# (start column, starting height, number of columns, step direction)
STAIRCASES = [
    (175, 1, 4, +1),     # up  1,2,3,4
    (181, 4, 4, -1),     # down 4,3,2,1
    (192, 1, 4, +1),     # the final climb before the flag
]

# -------------------------------------------------------------- floating coins
COINS = [
    (33, 9), (34, 9), (35, 9),
    (65, 9), (66, 9), (67, 9),
    (104, 8), (105, 8),
    (119, 9), (120, 9),
    (150, 9), (151, 9),
    (172, 9), (173, 9),
]

# -------------------------------------------------------------------- enemies
GOOMBAS = [22, 40, 51, 52, 80, 82, 97, 99, 114, 116, 128, 131, 145, 147, 165, 167, 170]
KOOPAS = [106, 137, 158]

# ----------------------------------------------------------------- goal pieces
FLAG_COL = 198
FLAG_TOP_ROW = 4
CASTLE_COL = 202
CASTLE_ROW = 8
GOAL_X = FLAG_COL * TILE


def build_tiles() -> np.ndarray:
    """Rasterise the layout above into a (LEVEL_H, LEVEL_W) uint8 tile grid."""
    tiles = np.full((LEVEL_H, LEVEL_W), T_EMPTY, dtype=np.uint8)

    for a, b in GROUND_SEGMENTS:
        tiles[GROUND_ROW:LEVEL_H, a : b + 1] = T_GROUND

    for col, height in PIPES:
        tiles[GROUND_ROW - height : GROUND_ROW, col : col + 2] = T_PIPE

    for col, h0, count, step in STAIRCASES:
        for i in range(count):
            height = h0 + step * i
            tiles[GROUND_ROW - height : GROUND_ROW, col + i] = T_STAIR

    for col, row in BRICKS:
        tiles[row, col] = T_BRICK

    for col, row, _content in QUESTION_BLOCKS:
        tiles[row, col] = T_QUESTION

    # Flagpole: a non-solid trigger column with a hard block at its base.
    tiles[FLAG_TOP_ROW:GROUND_ROW, FLAG_COL] = T_FLAGPOLE
    tiles[GROUND_ROW - 1, FLAG_COL] = T_HARD

    # Castle, drawn as decoration only (non-solid).
    tiles[CASTLE_ROW:GROUND_ROW, CASTLE_COL : CASTLE_COL + 5] = T_CASTLE

    return tiles


def question_contents() -> dict:
    """Map of (col, row) -> content string for every question block."""
    return {(c, r): content for c, r, content in QUESTION_BLOCKS}


def coin_positions() -> dict:
    """Map of col -> row for the free-floating coins."""
    return {c: r for c, r in COINS}
