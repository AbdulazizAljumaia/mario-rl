"""Turns a game state into the 84x84 grayscale frame the CNN actually sees.

This is deliberately *not* a screenshot of the pretty pygame window: it is a
fast pure-numpy rasteriser so thousands of training steps per second stay
affordable and training needs no display at all. The dashboard shows exactly
this array, so "what the network sees" on screen 2 is the literal input tensor.
"""

import numpy as np

from .constants import (
    OBS_SIZE,
    SHADE_COIN,
    SHADE_ENEMY,
    SHADE_FIRE,
    SHADE_ITEM,
    SHADE_MARIO,
    SHADE_SHELL,
    TILE,
    TILE_SHADE,
    VIEW_H,
    VIEW_W,
)

# Nearest-neighbour downsample indices, 256x240 -> 84x84.
_YS = (np.arange(OBS_SIZE) * VIEW_H) // OBS_SIZE
_XS = (np.arange(OBS_SIZE) * VIEW_W) // OBS_SIZE

_LUT = np.zeros(16, dtype=np.uint8)
_LUT[: len(TILE_SHADE)] = TILE_SHADE

_VIEW_COLS = VIEW_W // TILE + 2        # one extra column each side for scroll


def render_view(game) -> np.ndarray:
    """Full-resolution (240, 256) uint8 view of the current camera window."""
    cam = int(game.cam_x)
    t0 = cam // TILE
    sub = game.tiles[:, t0 : t0 + _VIEW_COLS]
    if sub.shape[1] < _VIEW_COLS:
        sub = np.pad(sub, ((0, 0), (0, _VIEW_COLS - sub.shape[1])))

    big = np.repeat(np.repeat(_LUT[sub], TILE, axis=0), TILE, axis=1)
    off = cam - t0 * TILE
    img = np.ascontiguousarray(big[:, off : off + VIEW_W])

    def blit(x, y, w, h, value):
        x0 = int(x) - cam
        y0 = int(y)
        x1 = min(x0 + int(w), VIEW_W)
        y1 = min(y0 + int(h), VIEW_H)
        x0 = max(x0, 0)
        y0 = max(y0, 0)
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = value

    # free-floating coins that are on screen
    if game.floating_coins:
        for tx, ty in game.floating_coins.items():
            px = tx * TILE - cam
            if -TILE <= px <= VIEW_W:
                blit(tx * TILE + 4, ty * TILE + 2, 8, 12, SHADE_COIN)

    for e in game.enemies:
        shade = SHADE_SHELL if (e.kind == "koopa" and e.state != "walk") else SHADE_ENEMY
        blit(e.x, e.y, e.w, e.h, shade)

    for it in game.items:
        blit(it.x, it.y, it.w, it.h, SHADE_ITEM)

    for fb in game.fireballs:
        blit(fb.x, fb.y, fb.w, fb.h, SHADE_FIRE)

    m = game.mario
    blit(m.x, m.y, m.w, m.h, SHADE_MARIO)
    return img


def render_obs(game) -> np.ndarray:
    """The (84, 84) uint8 observation fed to the convolutional network."""
    return render_view(game)[_YS][:, _XS]
