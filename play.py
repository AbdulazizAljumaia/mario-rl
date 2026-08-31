"""Play World 1-1 yourself -- useful for checking the level is fair.

    Arrows / WASD  move        Space / Z  jump (hold to jump higher)
    Shift / X      run + fire  R          restart      Esc  quit
"""

import argparse
import os
import sys

import pygame

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mario.constants import VIEW_H, VIEW_W        # noqa: E402
from mario.game import MarioGame                  # noqa: E402
from mario.render import draw_game                # noqa: E402


def action_from_keys(keys) -> int:
    left = keys[pygame.K_LEFT] or keys[pygame.K_a]
    right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
    jump = keys[pygame.K_SPACE] or keys[pygame.K_z] or keys[pygame.K_UP] or keys[pygame.K_w]
    run = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] or keys[pygame.K_x]

    # Map the key state onto the same 7 actions the agent uses.
    if left and not right:
        return 6
    if right:
        if jump and run:
            return 4
        if jump:
            return 2
        if run:
            return 3
        return 1
    if jump:
        return 5
    return 0


def main():
    p = argparse.ArgumentParser(description="Play the Mario level by hand")
    p.add_argument("--scale", type=int, default=3)
    args = p.parse_args()

    pygame.init()
    pygame.display.set_caption("Super Mario 1-1 -- human player")
    screen = pygame.display.set_mode((VIEW_W * args.scale, VIEW_H * args.scale))
    canvas = pygame.Surface((VIEW_W, VIEW_H))
    font = pygame.font.SysFont("consolas", 8, bold=True)
    clock = pygame.time.Clock()

    game = MarioGame()
    anim = 0
    hold = 0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game.reset()
                    hold = 0

        if not game.done:
            game.step(action_from_keys(pygame.key.get_pressed()))
        else:
            hold += 1
            if hold > 120:
                game.reset()
                hold = 0

        anim += 1
        banner = ""
        if game.result == "win":
            banner = "COURSE CLEAR!"
        elif game.result in ("death", "pit"):
            banner = "GAME OVER  -  R to retry"
        elif game.result == "time":
            banner = "TIME UP  -  R to retry"

        draw_game(canvas, game, anim, font, extra=banner)
        pygame.transform.scale(canvas, screen.get_size(), screen)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
