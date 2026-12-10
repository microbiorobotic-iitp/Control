"""
Zebrafish Feeder
----------------
Controls:  UP / DOWN arrow keys to move the fish
           SPACE or ENTER to restart after Game Over
           ESC to quit

Run:  pip install pygame
      python zebrafish_game.py
"""

import math
import random
import sys

import pygame

# ---------------------------------------------------------------- settings
WIDTH, HEIGHT = 900, 560
FPS = 60

FISH_X = 180                 # fish stays at a fixed horizontal position
FISH_SPEED_Y = 280           # pixels / second when pressing up/down
MAX_ENERGY = 100.0
ENERGY_DRAIN = 6.0           # energy lost per second
FOOD_ENERGY = 14.0           # energy gained per food particle
MISS_PENALTY = 3.0           # small penalty for each missed food particle

FOOD_BASE_SPEED = 170        # food speed (moving left), increases slowly
SPAWN_INTERVAL = 0.7         # seconds between food spawns (decreases slowly)

TOP_MARGIN = 70              # keep play area below the HUD
BOTTOM_MARGIN = 30

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Zebrafish Feeder")
clock = pygame.time.Clock()
font = pygame.font.SysFont("arial", 22, bold=True)
big_font = pygame.font.SysFont("arial", 60, bold=True)
small_font = pygame.font.SysFont("arial", 20)


# ---------------------------------------------------------------- helpers
def make_background():
    """Pre-render a vertical water gradient."""
    surf = pygame.Surface((WIDTH, HEIGHT))
    top, bottom = (40, 140, 190), (5, 40, 80)
    for y in range(HEIGHT):
        t = y / HEIGHT
        color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        pygame.draw.line(surf, color, (0, y), (WIDTH, y))
    return surf


BACKGROUND = make_background()


class Bubble:
    def __init__(self):
        self.reset(initial=True)

    def reset(self, initial=False):
        self.x = random.uniform(0, WIDTH)
        self.y = random.uniform(0, HEIGHT) if initial else HEIGHT + 10
        self.r = random.randint(2, 6)
        self.speed = random.uniform(15, 45)

    def update(self, dt):
        self.y -= self.speed * dt
        self.x -= 20 * dt
        if self.y < -10 or self.x < -10:
            self.reset()

    def draw(self, surf):
        pygame.draw.circle(surf, (170, 220, 245), (int(self.x), int(self.y)), self.r, 1)


class Food:
    def __init__(self, speed):
        self.x = WIDTH + 20
        self.y = random.uniform(TOP_MARGIN + 15, HEIGHT - BOTTOM_MARGIN - 15)
        self.r = random.randint(5, 8)
        self.speed = speed * random.uniform(0.9, 1.1)
        self.wobble = random.uniform(0, math.tau)

    def update(self, dt):
        self.x -= self.speed * dt
        self.wobble += dt * 4

    def draw(self, surf):
        y = self.y + math.sin(self.wobble) * 3
        pygame.draw.circle(surf, (210, 150, 60), (int(self.x), int(y)), self.r)
        pygame.draw.circle(surf, (250, 210, 120), (int(self.x) - 2, int(y) - 2), max(2, self.r // 3))

    @property
    def pos(self):
        return (self.x, self.y + math.sin(self.wobble) * 3)


class Zebrafish:
    LENGTH = 90
    HEIGHT = 34

    def __init__(self):
        self.x = FISH_X
        self.y = HEIGHT / 2
        self.tail_phase = 0.0
        self.vy = 0.0

    @property
    def mouth(self):
        return (self.x + self.LENGTH * 0.5, self.y)

    def update(self, dt, direction):
        self.vy = direction * FISH_SPEED_Y
        self.y += self.vy * dt
        self.y = max(TOP_MARGIN + self.HEIGHT / 2,
                     min(HEIGHT - BOTTOM_MARGIN - self.HEIGHT / 2, self.y))
        self.tail_phase += dt * 12

    def draw(self, surf):
        cx, cy = self.x, self.y
        L, H = self.LENGTH, self.HEIGHT

        # slight tilt when moving up/down
        tilt = max(-12, min(12, self.vy / FISH_SPEED_Y * 12))

        # draw the fish on its own surface so we can rotate it
        fish = pygame.Surface((L + 60, H + 40), pygame.SRCALPHA)
        fx, fy = (L + 60) // 2, (H + 40) // 2

        # tail (wiggles)
        wag = math.sin(self.tail_phase) * 10
        tail = [(fx - L * 0.40, fy),
                (fx - L * 0.68, fy - 16 + wag),
                (fx - L * 0.68, fy + 16 + wag)]
        pygame.draw.polygon(fish, (120, 160, 200), tail)

        # fins (dorsal + ventral)
        pygame.draw.polygon(fish, (130, 170, 210),
                            [(fx - 8, fy - H * 0.45), (fx - 24, fy - H * 0.85), (fx - 28, fy - H * 0.40)])
        pygame.draw.polygon(fish, (130, 170, 210),
                            [(fx - 8, fy + H * 0.45), (fx - 22, fy + H * 0.80), (fx - 28, fy + H * 0.40)])

        # body
        body_rect = pygame.Rect(0, 0, L, H)
        body_rect.center = (fx, fy)
        pygame.draw.ellipse(fish, (190, 215, 235), body_rect)

        # zebra stripes: dark horizontal stripes clipped to the body
        stripes = pygame.Surface(fish.get_size(), pygame.SRCALPHA)
        for i in range(-2, 3):
            sy = fy + i * 6
            pygame.draw.line(stripes, (30, 60, 140), (fx - L * 0.45, sy), (fx + L * 0.45, sy), 3)
        mask = pygame.Surface(fish.get_size(), pygame.SRCALPHA)
        pygame.draw.ellipse(mask, (255, 255, 255, 255), body_rect)
        stripes.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        fish.blit(stripes, (0, 0))

        # eye
        pygame.draw.circle(fish, (255, 255, 255), (int(fx + L * 0.30), int(fy - 5)), 5)
        pygame.draw.circle(fish, (0, 0, 0), (int(fx + L * 0.32), int(fy - 5)), 3)

        fish = pygame.transform.rotate(fish, -tilt)
        rect = fish.get_rect(center=(cx, cy))
        surf.blit(fish, rect)


# ---------------------------------------------------------------- game
def draw_energy_bar(surf, energy):
    x, y, w, h = 20, 18, 320, 24
    ratio = max(0.0, energy / MAX_ENERGY)

    # color goes green -> yellow -> red as energy falls
    if ratio > 0.5:
        color = (int(255 * (1 - ratio) * 2), 220, 60)
    else:
        color = (235, int(220 * ratio * 2), 50)

    pygame.draw.rect(surf, (20, 20, 30), (x - 3, y - 3, w + 6, h + 6), border_radius=8)
    pygame.draw.rect(surf, (60, 60, 75), (x, y, w, h), border_radius=6)
    if ratio > 0:
        pygame.draw.rect(surf, color, (x, y, int(w * ratio), h), border_radius=6)
    label = font.render(f"Energy {int(energy)}%", True, (255, 255, 255))
    surf.blit(label, (x + w + 15, y - 1))


def new_game():
    return {
        "fish": Zebrafish(),
        "foods": [],
        "energy": MAX_ENERGY,
        "score": 0,
        "time": 0.0,
        "spawn_timer": 0.0,
        "alive": True,
    }


def main():
    bubbles = [Bubble() for _ in range(30)]
    state = new_game()
    best = 0
    flash = 0.0  # green flash when eating

    while True:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                if not state["alive"] and event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    state = new_game()

        for b in bubbles:
            b.update(dt)

        if state["alive"]:
            fish = state["fish"]
            keys = pygame.key.get_pressed()
            direction = (keys[pygame.K_DOWN] - keys[pygame.K_UP])
            fish.update(dt, direction)

            state["time"] += dt
            difficulty = min(state["time"] / 60.0, 1.0)      # ramps up over 60 s
            food_speed = FOOD_BASE_SPEED * (1 + 0.8 * difficulty)
            spawn_interval = SPAWN_INTERVAL * (1 + 0.6 * difficulty)  # less food later

            # spawn food
            state["spawn_timer"] += dt
            if state["spawn_timer"] >= spawn_interval:
                state["spawn_timer"] = 0
                state["foods"].append(Food(food_speed))

            # update food + collisions
            mx, my = fish.mouth
            remaining = []
            for f in state["foods"]:
                f.update(dt)
                fx, fy = f.pos
                if math.hypot(fx - mx, fy - my) < f.r + 20:
                    state["energy"] = min(MAX_ENERGY, state["energy"] + FOOD_ENERGY)
                    state["score"] += 1
                    flash = 0.2
                elif f.x < -20:
                    state["energy"] -= MISS_PENALTY      # missed it
                else:
                    remaining.append(f)
            state["foods"] = remaining

            # energy drain
            state["energy"] -= ENERGY_DRAIN * dt
            if state["energy"] <= 0:
                state["energy"] = 0
                state["alive"] = False
                best = max(best, state["score"])

        flash = max(0.0, flash - dt)

        # ------------------------------------------------------------ draw
        screen.blit(BACKGROUND, (0, 0))
        for b in bubbles:
            b.draw(screen)

        # sandy floor
        pygame.draw.rect(screen, (150, 130, 90), (0, HEIGHT - 22, WIDTH, 22))
        pygame.draw.rect(screen, (120, 100, 70), (0, HEIGHT - 22, WIDTH, 4))

        for f in state["foods"]:
            f.draw(screen)

        fish = state["fish"]
        if state["alive"]:
            fish.draw(screen)
        else:
            # dead fish floats belly-up
            dead = pygame.Surface((220, 120), pygame.SRCALPHA)
            tmp_x, tmp_y = fish.x, fish.y
            fish.x, fish.y = 110, 60
            fish.draw(dead)
            fish.x, fish.y = tmp_x, tmp_y
            dead = pygame.transform.flip(dead, False, True)
            screen.blit(dead, dead.get_rect(center=(fish.x, max(TOP_MARGIN + 20, fish.y - 20))))

        # HUD
        pygame.draw.rect(screen, (0, 0, 0, 60), (0, 0, WIDTH, 60))
        draw_energy_bar(screen, state["energy"])
        score_txt = font.render(f"Food eaten: {state['score']}", True, (255, 255, 255))
        screen.blit(score_txt, (WIDTH - score_txt.get_width() - 20, 18))

        if flash > 0:
            glow = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            glow.fill((80, 255, 120, int(60 * flash / 0.2)))
            screen.blit(glow, (0, 0))

        if not state["alive"]:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 150))
            screen.blit(overlay, (0, 0))
            t1 = big_font.render("Your fish died!", True, (255, 90, 90))
            t2 = font.render(f"Food eaten: {state['score']}    Best: {best}", True, (255, 255, 255))
            t3 = small_font.render("Press SPACE to play again  |  ESC to quit", True, (220, 220, 220))
            screen.blit(t1, t1.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 50)))
            screen.blit(t2, t2.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 10)))
            screen.blit(t3, t3.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 55)))

        pygame.display.flip()


if __name__ == "__main__":
    main()