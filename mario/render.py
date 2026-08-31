"""Pygame renderer. Everything is drawn with primitives, so there are no assets.

Draws at the native 256x240 resolution; callers scale the surface up.
"""

import math

import pygame

from .constants import (
    TILE,
    T_BRICK,
    T_CASTLE,
    T_FLAGPOLE,
    T_GROUND,
    T_HARD,
    T_PIPE,
    T_QUESTION,
    T_STAIR,
    T_USED,
    VIEW_H,
    VIEW_W,
)
from .level import FLAG_COL, FLAG_TOP_ROW, GROUND_ROW

SKY = (92, 148, 252)
BRICK_A = (200, 76, 12)
BRICK_B = (228, 92, 16)
DARK = (0, 0, 0)
QUESTION_A = (252, 188, 60)
QUESTION_B = (228, 92, 16)
USED = (160, 80, 0)
PIPE_A = (0, 168, 0)
PIPE_B = (0, 216, 88)
WHITE = (252, 252, 252)
SKIN = (252, 188, 148)
RED = (216, 40, 0)
BLUE = (0, 88, 248)
BROWN = (139, 69, 19)
GOOMBA_A = (188, 106, 40)
COIN_Y = (252, 216, 60)
HILL = (0, 168, 0)
HILL_D = (0, 120, 0)
CLOUD = (252, 252, 252)

_HILLS = [(40, 3), (170, 2), (330, 3), (520, 2), (700, 3), (900, 2), (1120, 3)]
_CLOUDS = [(60, 40), (210, 28), (400, 52), (600, 34), (820, 46), (1040, 30)]


def _rect(surf, color, x, y, w, h):
    pygame.draw.rect(surf, color, pygame.Rect(int(x), int(y), int(w), int(h)))


# --------------------------------------------------------------------------
# background
# --------------------------------------------------------------------------
def _draw_background(surf, cam):
    surf.fill(SKY)
    par = cam * 0.5
    for hx, hh in _HILLS:
        x = hx - par % 1400
        base = GROUND_ROW * TILE
        h = hh * TILE
        pygame.draw.polygon(
            surf, HILL,
            [(x - h * 1.4, base), (x, base - h), (x + h * 1.4, base)],
        )
        pygame.draw.polygon(
            surf, HILL_D,
            [(x - h * 0.5, base), (x, base - h), (x + h * 0.5, base)],
        )
    par = cam * 0.35
    for cx, cy in _CLOUDS:
        x = cx - par % 1200
        for dx, dy, r in ((0, 0, 7), (9, -3, 9), (19, 0, 7)):
            pygame.draw.circle(surf, CLOUD, (int(x + dx), int(cy + dy)), r)
        _rect(surf, CLOUD, x - 6, cy, 32, 8)


# --------------------------------------------------------------------------
# tiles
# --------------------------------------------------------------------------
def _draw_tile(surf, tile, px, py, anim, bump=0.0, edges=(True, True)):
    py -= bump
    if tile == T_GROUND or tile == T_STAIR:
        _rect(surf, BRICK_B, px, py, TILE, TILE)
        _rect(surf, BRICK_A, px + 1, py + 1, TILE - 2, TILE - 2)
        _rect(surf, DARK, px, py + 7, TILE, 1)
        _rect(surf, DARK, px + 7, py, 1, 7)
        _rect(surf, DARK, px + 3, py + 8, 1, 8)
        _rect(surf, DARK, px + 11, py + 8, 1, 8)
    elif tile == T_BRICK:
        _rect(surf, DARK, px, py, TILE, TILE)
        _rect(surf, BRICK_A, px + 1, py + 1, TILE - 2, TILE - 2)
        for row in range(4):
            _rect(surf, DARK, px, py + row * 4 + 3, TILE, 1)
        for row in range(4):
            off = 0 if row % 2 == 0 else 8
            _rect(surf, DARK, px + off, py + row * 4, 1, 4)
    elif tile == T_QUESTION:
        blink = QUESTION_A if (anim // 12) % 4 else (252, 232, 160)
        _rect(surf, DARK, px, py, TILE, TILE)
        _rect(surf, blink, px + 1, py + 1, TILE - 2, TILE - 2)
        _rect(surf, QUESTION_B, px + 5, py + 3, 6, 2)
        _rect(surf, QUESTION_B, px + 9, py + 5, 2, 3)
        _rect(surf, QUESTION_B, px + 7, py + 8, 3, 2)
        _rect(surf, QUESTION_B, px + 7, py + 11, 2, 2)
    elif tile == T_USED:
        _rect(surf, DARK, px, py, TILE, TILE)
        _rect(surf, USED, px + 1, py + 1, TILE - 2, TILE - 2)
    elif tile == T_PIPE:
        _rect(surf, PIPE_A, px, py, TILE, TILE)
        if edges[0]:
            _rect(surf, PIPE_B, px + 2, py + 1, 3, TILE - 1)
            _rect(surf, DARK, px, py, 1, TILE)
        if edges[1]:
            _rect(surf, DARK, px + TILE - 1, py, 1, TILE)
    elif tile == T_HARD:
        _rect(surf, DARK, px, py, TILE, TILE)
        _rect(surf, (168, 168, 168), px + 1, py + 1, TILE - 2, TILE - 2)
    elif tile == T_CASTLE:
        _rect(surf, BRICK_A, px, py, TILE, TILE)
        _rect(surf, DARK, px, py + 7, TILE, 1)
        _rect(surf, DARK, px + 7, py, 1, TILE)
    elif tile == T_FLAGPOLE:
        _rect(surf, (0, 168, 0), px + 7, py, 2, TILE)


def _draw_tiles(surf, game, anim):
    cam = int(game.cam_x)
    t0 = cam // TILE
    bumps = {(b.tx, b.ty): b.offset for b in game.effects if b.kind == "bump"}
    t1 = min(t0 + VIEW_W // TILE + 2, game.width)
    for ty in range(game.height):
        for tx in range(t0, t1):
            tile = game.tiles[ty, tx]
            if not tile:
                continue
            # A pipe is two columns wide: only outline its outer edges, so the
            # two halves read as one pipe rather than two thin ones.
            edges = (True, True)
            if tile == T_PIPE:
                edges = (tx == 0 or game.tiles[ty, tx - 1] != T_PIPE,
                         tx + 1 >= game.width or game.tiles[ty, tx + 1] != T_PIPE)
            _draw_tile(surf, tile, tx * TILE - cam, ty * TILE, anim,
                       bumps.get((tx, ty), 0.0), edges)

    # pipe rims, drawn once per pipe from its left column
    for ty in range(game.height):
        for tx in range(t0, t1):
            if game.tiles[ty, tx] != T_PIPE:
                continue
            if ty > 0 and game.tiles[ty - 1, tx] == T_PIPE:
                continue
            if tx > 0 and game.tiles[ty, tx - 1] == T_PIPE:
                continue
            px = tx * TILE - cam
            _rect(surf, PIPE_A, px - 2, ty * TILE, TILE * 2 + 4, 7)
            _rect(surf, PIPE_B, px + 1, ty * TILE + 1, 4, 5)
            _rect(surf, DARK, px - 2, ty * TILE, 1, 7)
            _rect(surf, DARK, px + TILE * 2 + 1, ty * TILE, 1, 7)
            _rect(surf, DARK, px - 2, ty * TILE + 6, TILE * 2 + 4, 1)


def _draw_flag(surf, game, cam):
    px = FLAG_COL * TILE - cam
    if -32 < px < VIEW_W + 32:
        pygame.draw.circle(surf, (252, 252, 252), (px + 8, FLAG_TOP_ROW * TILE), 4)
        _rect(surf, (0, 216, 88), px - 12, FLAG_TOP_ROW * TILE + 4, 12, 10)


# --------------------------------------------------------------------------
# entities
# --------------------------------------------------------------------------
def _draw_mario(surf, m, cam, anim):
    if m.invuln > 0 and (anim // 3) % 2 == 0:
        return
    x = m.x - cam
    y = m.y
    body = RED
    trim = BLUE
    if m.power == 2:
        body, trim = WHITE, RED
    if m.star > 0 and (anim // 4) % 2:
        body, trim = COIN_Y, (252, 252, 252)

    if m.power == 0:
        _rect(surf, body, x + 1, y, 10, 4)          # cap
        _rect(surf, SKIN, x + 2, y + 4, 8, 4)       # face
        _rect(surf, DARK, x + 7, y + 5, 1, 2)       # eye
        _rect(surf, body, x, y + 8, 12, 4)          # shirt
        _rect(surf, trim, x + 2, y + 10, 8, 4)      # overalls
        step = int(m.walk_anim) % 2 if abs(m.vx) > 0.2 else 0
        _rect(surf, BROWN, x + (0 if step else 1), y + 14, 5, 2)
        _rect(surf, BROWN, x + (7 if step else 6), y + 14, 5, 2)
    else:
        _rect(surf, body, x + 1, y, 10, 4)
        _rect(surf, SKIN, x + 2, y + 4, 8, 5)
        _rect(surf, DARK, x + 7, y + 5, 1, 2)
        _rect(surf, body, x, y + 9, 12, 6)
        _rect(surf, trim, x + 2, y + 13, 8, 8)
        _rect(surf, SKIN, x - 1, y + 10, 3, 4)
        _rect(surf, SKIN, x + 10, y + 10, 3, 4)
        step = int(m.walk_anim) % 2 if abs(m.vx) > 0.2 else 0
        _rect(surf, BROWN, x + (0 if step else 1), y + 21, 5, 5)
        _rect(surf, BROWN, x + (7 if step else 6), y + 21, 5, 5)


def _draw_goomba(surf, e, cam, anim):
    x, y = e.x - cam, e.y
    if e.squash > 0:
        _rect(surf, GOOMBA_A, x, y + 8, e.w, 6)
        _rect(surf, DARK, x, y + 8, e.w, 1)
        return
    flip = -1 if e.flipped else 1
    if flip < 0:
        y += 2
    _rect(surf, GOOMBA_A, x + 1, y, e.w - 2, 10)
    _rect(surf, DARK, x + 3, y + 3, 2, 3)
    _rect(surf, DARK, x + 9, y + 3, 2, 3)
    _rect(surf, WHITE, x + 4, y + 3, 1, 2)
    _rect(surf, WHITE, x + 10, y + 3, 1, 2)
    step = (anim // 8) % 2
    _rect(surf, DARK, x + (0 if step else 2), y + 10, 5, 4)
    _rect(surf, DARK, x + (9 if step else 7), y + 10, 5, 4)


def _draw_koopa(surf, e, cam, anim):
    x, y = e.x - cam, e.y
    if e.state == "walk":
        _rect(surf, (252, 216, 60), x + 3, y, 8, 8)      # head
        _rect(surf, DARK, x + (9 if e.dir > 0 else 4), y + 2, 1, 2)
        _rect(surf, (0, 168, 0), x, y + 7, e.w, 11)      # shell
        _rect(surf, (0, 216, 88), x + 2, y + 9, e.w - 4, 5)
        step = (anim // 8) % 2
        _rect(surf, (252, 216, 60), x + (1 if step else 3), y + 18, 5, 4)
        _rect(surf, (252, 216, 60), x + (8 if step else 6), y + 18, 5, 4)
    else:
        spin = (anim // 2) % 4 if e.state == "slide" else 0
        _rect(surf, (0, 168, 0), x, y, e.w, e.h)
        _rect(surf, (0, 216, 88), x + 2, y + 3, e.w - 4, e.h - 6)
        _rect(surf, DARK, x + 2 + spin * 2, y + 4, 2, e.h - 8)


def _draw_item(surf, it, cam, anim):
    x, y = it.x - cam, it.y
    if it.kind == "mushroom":
        _rect(surf, RED, x, y, it.w, 8)
        _rect(surf, WHITE, x + 2, y + 2, 3, 3)
        _rect(surf, WHITE, x + 9, y + 2, 3, 3)
        _rect(surf, (252, 228, 180), x + 2, y + 8, it.w - 4, 6)
    elif it.kind == "flower":
        phase = (anim // 6) % 4
        cols = [(252, 60, 60), (252, 152, 56), (252, 252, 60), (252, 152, 56)]
        _rect(surf, cols[phase], x + 2, y, 10, 8)
        _rect(surf, WHITE, x + 5, y + 2, 4, 4)
        _rect(surf, (0, 168, 0), x + 5, y + 8, 4, 6)
    elif it.kind == "star":
        col = COIN_Y if (anim // 4) % 2 else (252, 152, 56)
        cx, cy = x + it.w / 2, y + it.h / 2
        pts = []
        for i in range(10):
            r = 7 if i % 2 == 0 else 3
            a = -math.pi / 2 + i * math.pi / 5
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        pygame.draw.polygon(surf, col, pts)


def _draw_coin(surf, px, py, anim, w=8, h=12):
    phase = (anim // 6) % 4
    widths = [w, w // 2, 2, w // 2]
    cw = max(2, widths[phase])
    pygame.draw.ellipse(surf, COIN_Y, pygame.Rect(int(px + (w - cw) / 2), int(py), cw, h))
    pygame.draw.ellipse(surf, (228, 148, 0), pygame.Rect(int(px + (w - cw) / 2), int(py), cw, h), 1)


def _draw_effects(surf, game, cam, anim):
    for fx in game.effects:
        if fx.kind == "blockcoin":
            _draw_coin(surf, fx.x - cam, fx.y, anim, 10, 14)
        elif fx.kind == "bump" and fx.debris:
            t = 24 - fx.life
            for sx, sy in ((-4, -1), (4, -1), (-4, 1), (4, 1)):
                _rect(surf, BRICK_A,
                      fx.x - cam + 6 + sx * t * 0.4,
                      fx.y + 6 + sy * t * 0.8 + t * t * 0.05, 4, 4)


# --------------------------------------------------------------------------
# HUD
# --------------------------------------------------------------------------
def draw_hud(surf, game, font, extra=""):
    def text(s, x, y, color=WHITE):
        surf.blit(font.render(s, False, color), (x, y))

    text(f"MARIO", 12, 6)
    text(f"{game.score:06d}", 12, 16)
    _draw_coin(surf, 88, 15, 0, 8, 10)
    text(f"x{game.coins:02d}", 100, 16)
    text("WORLD", 148, 6)
    text(" 1-1", 152, 16)
    text("TIME", 208, 6)
    text(f" {game.time:03d}", 208, 16)
    if extra:
        text(extra, 12, 28, COIN_Y)


def draw_game(surf, game, anim, font=None, hud=True, extra=""):
    """Render the whole 256x240 frame."""
    cam = int(game.cam_x)
    _draw_background(surf, cam)
    _draw_tiles(surf, game, anim)
    _draw_flag(surf, game, cam)

    for tx, ty in game.floating_coins.items():
        px = tx * TILE - cam
        if -TILE <= px <= VIEW_W:
            _draw_coin(surf, px + 4, ty * TILE + 2, anim)

    for e in game.enemies:
        if e.kind == "goomba":
            _draw_goomba(surf, e, cam, anim)
        else:
            _draw_koopa(surf, e, cam, anim)
    for it in game.items:
        _draw_item(surf, it, cam, anim)
    for fb in game.fireballs:
        col = (252, 152, 56) if (anim // 2) % 2 else (252, 216, 60)
        pygame.draw.circle(surf, col, (int(fb.x - cam + 4), int(fb.y + 4)), 4)
    _draw_effects(surf, game, cam, anim)
    _draw_mario(surf, game.mario, cam, anim)

    if hud and font is not None:
        draw_hud(surf, game, font, extra)
    return surf
