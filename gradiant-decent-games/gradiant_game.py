import math
import random
import sys
from dataclasses import dataclass

import pygame


# ------------------------------------------------------------
# Gradient Descent Arena
# ------------------------------------------------------------
# Controls
#   SPACE   -> take one gradient descent step
#   A       -> toggle auto-run
#   R       -> reset round with new spawn
#   N       -> reset with same spawn
#   UP/DOWN -> increase/decrease learning rate
#   LEFT/RIGHT -> decrease/increase momentum
#   1/2/3   -> switch objective function
#   ESC     -> quit
#
# Goal
#   Tune hyperparameters so the agent reaches the minimum quickly
#   without oscillating wildly or diverging.
# ------------------------------------------------------------

pygame.init()
pygame.display.set_caption("Gradient Descent Arena")

WIDTH, HEIGHT = 1100, 760
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
CLOCK = pygame.time.Clock()

FONT = pygame.font.SysFont("consolas", 20)
SMALL_FONT = pygame.font.SysFont("consolas", 16)
BIG_FONT = pygame.font.SysFont("consolas", 30, bold=True)

PLOT_RECT = pygame.Rect(30, 30, 700, 700)
PANEL_RECT = pygame.Rect(760, 30, 310, 700)

WORLD_MIN = -6.0
WORLD_MAX = 6.0

BG = (12, 16, 24)
PANEL = (22, 28, 40)
PANEL_BORDER = (70, 84, 110)
WHITE = (240, 245, 255)
MUTED = (180, 190, 210)
YELLOW = (255, 220, 100)
GREEN = (90, 220, 140)
RED = (255, 110, 110)
CYAN = (110, 220, 255)
PURPLE = (210, 140, 255)
ORANGE = (255, 170, 80)
GRID = (40, 46, 60)
PATH_COLOR = (255, 255, 255)
AGENT_COLOR = (255, 90, 90)
MINIMUM_COLOR = (80, 255, 140)

MAX_TRAIL = 400
AUTO_STEP_DELAY = 120  # ms


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def world_to_screen(x, y):
    sx = PLOT_RECT.left + (x - WORLD_MIN) / (WORLD_MAX - WORLD_MIN) * PLOT_RECT.width
    sy = PLOT_RECT.bottom - (y - WORLD_MIN) / (WORLD_MAX - WORLD_MIN) * PLOT_RECT.height
    return int(sx), int(sy)


def screen_to_world(sx, sy):
    x = WORLD_MIN + (sx - PLOT_RECT.left) / PLOT_RECT.width * (WORLD_MAX - WORLD_MIN)
    y = WORLD_MIN + (PLOT_RECT.bottom - sy) / PLOT_RECT.height * (WORLD_MAX - WORLD_MIN)
    return x, y


@dataclass
class Objective:
    name: str
    description: str

    def value(self, x, y):
        raise NotImplementedError

    def grad(self, x, y):
        raise NotImplementedError

    def minimum(self):
        return 0.0, 0.0


class Bowl(Objective):
    def __init__(self):
        super().__init__(
            name="1: Smooth Bowl",
            description="A convex quadratic. Stable and ideal for learning the basics.",
        )

    def value(self, x, y):
        return 0.18 * x * x + 0.10 * y * y

    def grad(self, x, y):
        return 0.36 * x, 0.20 * y


class Ravine(Objective):
    def __init__(self):
        super().__init__(
            name="2: Narrow Ravine",
            description="A steep valley. Too much learning rate causes side-to-side zig-zagging.",
        )

    def value(self, x, y):
        return 0.03 * x * x + 0.65 * y * y

    def grad(self, x, y):
        return 0.06 * x, 1.30 * y


class WavyBowl(Objective):
    def __init__(self):
        super().__init__(
            name="3: Wavy Surface",
            description="A bowl with sinusoidal ripples. Good for showing how optimization can get twitchy.",
        )

    def value(self, x, y):
        return 0.12 * x * x + 0.12 * y * y + 0.55 * math.sin(1.3 * x) * math.sin(1.3 * y)

    def grad(self, x, y):
        gx = 0.24 * x + 0.715 * math.cos(1.3 * x) * math.sin(1.3 * y)
        gy = 0.24 * y + 0.715 * math.sin(1.3 * x) * math.cos(1.3 * y)
        return gx, gy


OBJECTIVES = [Bowl(), Ravine(), WavyBowl()]


class Heatmap:
    def __init__(self, objective):
        self.objective = objective
        self.surface = pygame.Surface((PLOT_RECT.width, PLOT_RECT.height))
        self.rebuild(objective)

    def rebuild(self, objective):
        self.objective = objective
        values = []
        sample_grid = 120
        for iy in range(sample_grid):
            row = []
            y = lerp(WORLD_MAX, WORLD_MIN, iy / (sample_grid - 1))
            for ix in range(sample_grid):
                x = lerp(WORLD_MIN, WORLD_MAX, ix / (sample_grid - 1))
                row.append(objective.value(x, y))
            values.append(row)

        flat = [v for row in values for v in row]
        vmin = min(flat)
        vmax = max(flat)
        span = max(1e-6, vmax - vmin)

        cell_w = PLOT_RECT.width / sample_grid
        cell_h = PLOT_RECT.height / sample_grid

        self.surface.fill((0, 0, 0))
        for iy in range(sample_grid):
            for ix in range(sample_grid):
                t = (values[iy][ix] - vmin) / span
                color = self.value_to_color(t)
                rect = pygame.Rect(int(ix * cell_w), int(iy * cell_h), math.ceil(cell_w) + 1, math.ceil(cell_h) + 1)
                pygame.draw.rect(self.surface, color, rect)

    @staticmethod
    def value_to_color(t):
        # cool -> warm heatmap
        t = clamp(t, 0.0, 1.0)
        if t < 0.25:
            local = t / 0.25
            return (
                int(20 + 20 * local),
                int(40 + 120 * local),
                int(70 + 120 * local),
            )
        if t < 0.5:
            local = (t - 0.25) / 0.25
            return (
                int(40 + 80 * local),
                int(160 + 60 * local),
                int(190 - 80 * local),
            )
        if t < 0.75:
            local = (t - 0.5) / 0.25
            return (
                int(120 + 110 * local),
                int(220 - 70 * local),
                int(110 - 60 * local),
            )
        local = (t - 0.75) / 0.25
        return (
            int(230 + 20 * local),
            int(150 - 90 * local),
            int(50 - 20 * local),
        )

    def draw(self, target):
        target.blit(self.surface, PLOT_RECT.topleft)


class Game:
    def __init__(self):
        self.objective_index = 0
        self.objective = OBJECTIVES[self.objective_index]
        self.heatmap = Heatmap(self.objective)
        self.learning_rate = 0.35
        self.momentum = 0.0
        self.auto_run = False
        self.last_auto_step = 0
        self.same_spawn = None
        self.best_score = None
        self.reset(new_spawn=True)

    def reset(self, new_spawn=True):
        if new_spawn or self.same_spawn is None:
            angle = random.random() * math.tau
            radius = random.uniform(3.2, 5.0)
            self.x = math.cos(angle) * radius
            self.y = math.sin(angle) * radius
            self.same_spawn = (self.x, self.y)
        else:
            self.x, self.y = self.same_spawn

        self.vx = 0.0
        self.vy = 0.0
        self.steps = 0
        self.score = 0
        self.converged = False
        self.diverged = False
        self.trail = [(self.x, self.y)]
        self.message = "Tune lr and momentum, then descend to the minimum."

    def set_objective(self, idx):
        self.objective_index = idx
        self.objective = OBJECTIVES[idx]
        self.heatmap.rebuild(self.objective)
        self.reset(new_spawn=True)

    def current_cost(self):
        return self.objective.value(self.x, self.y)

    def current_grad(self):
        return self.objective.grad(self.x, self.y)

    def dist_to_minimum(self):
        mx, my = self.objective.minimum()
        return math.hypot(self.x - mx, self.y - my)

    def take_step(self):
        if self.converged or self.diverged:
            return

        gx, gy = self.current_grad()

        # Gradient descent with classical momentum
        self.vx = self.momentum * self.vx - self.learning_rate * gx
        self.vy = self.momentum * self.vy - self.learning_rate * gy
        self.x += self.vx
        self.y += self.vy

        self.steps += 1
        self.trail.append((self.x, self.y))
        if len(self.trail) > MAX_TRAIL:
            self.trail.pop(0)

        cost = self.current_cost()
        grad_mag = math.hypot(*self.current_grad())
        radius = self.dist_to_minimum()

        if abs(self.x) > 20 or abs(self.y) > 20 or cost > 200:
            self.diverged = True
            self.message = "Diverged: learning rate is too aggressive for this surface."
            return

        if radius < 0.12 and grad_mag < 0.08:
            self.converged = True
            self.score = max(0, int(1500 - self.steps * 20 - self.current_cost() * 100))
            if self.best_score is None or self.score > self.best_score:
                self.best_score = self.score
            self.message = "Converged: you reached the minimum basin."
            return

        if self.steps > 250:
            self.message = "Too slow: reduce zig-zagging or increase progress per step."
        else:
            self.message = "Descending..."

    def update(self):
        if self.auto_run and not (self.converged or self.diverged):
            now = pygame.time.get_ticks()
            if now - self.last_auto_step >= AUTO_STEP_DELAY:
                self.take_step()
                self.last_auto_step = now

    def draw_grid(self, target):
        for i in range(13):
            t = i / 12
            x = int(PLOT_RECT.left + t * PLOT_RECT.width)
            y = int(PLOT_RECT.top + t * PLOT_RECT.height)
            pygame.draw.line(target, GRID, (x, PLOT_RECT.top), (x, PLOT_RECT.bottom), 1)
            pygame.draw.line(target, GRID, (PLOT_RECT.left, y), (PLOT_RECT.right, y), 1)

        # axes
        zx1, zy1 = world_to_screen(0, WORLD_MIN)
        zx2, zy2 = world_to_screen(0, WORLD_MAX)
        pygame.draw.line(target, (100, 110, 130), (zx1, zy1), (zx2, zy2), 2)
        yx1, yy1 = world_to_screen(WORLD_MIN, 0)
        yx2, yy2 = world_to_screen(WORLD_MAX, 0)
        pygame.draw.line(target, (100, 110, 130), (yx1, yy1), (yx2, yy2), 2)

    def draw_path(self, target):
        if len(self.trail) >= 2:
            points = [world_to_screen(x, y) for x, y in self.trail]
            pygame.draw.lines(target, PATH_COLOR, False, points, 2)
            for i, p in enumerate(points[:-1]):
                if i % 6 == 0:
                    pygame.draw.circle(target, CYAN, p, 2)

    def draw_agent(self, target):
        mx, my = self.objective.minimum()
        min_pos = world_to_screen(mx, my)
        pygame.draw.circle(target, MINIMUM_COLOR, min_pos, 10)
        pygame.draw.circle(target, WHITE, min_pos, 15, 2)

        pos = world_to_screen(self.x, self.y)
        pygame.draw.circle(target, AGENT_COLOR, pos, 11)
        pygame.draw.circle(target, WHITE, pos, 16, 2)

        gx, gy = self.current_grad()
        scale = 0.45
        end = world_to_screen(self.x + gx * scale, self.y + gy * scale)
        pygame.draw.line(target, ORANGE, pos, end, 4)
        self.draw_arrow_head(target, pos, end, ORANGE)

        # velocity arrow for momentum intuition
        v_end = world_to_screen(self.x + self.vx * 2.0, self.y + self.vy * 2.0)
        pygame.draw.line(target, PURPLE, pos, v_end, 3)
        self.draw_arrow_head(target, pos, v_end, PURPLE)

    @staticmethod
    def draw_arrow_head(target, start, end, color):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        if length < 1:
            return
        ux, uy = dx / length, dy / length
        left = (end[0] - 12 * ux + 6 * uy, end[1] - 12 * uy - 6 * ux)
        right = (end[0] - 12 * ux - 6 * uy, end[1] - 12 * uy + 6 * ux)
        pygame.draw.polygon(target, color, [end, left, right])

    def draw_panel(self, target):
        pygame.draw.rect(target, PANEL, PANEL_RECT, border_radius=16)
        pygame.draw.rect(target, PANEL_BORDER, PANEL_RECT, 2, border_radius=16)

        x = PANEL_RECT.left + 18
        y = PANEL_RECT.top + 18

        def line(text, color=WHITE, font=FONT, dy=28):
            nonlocal y
            surf = font.render(text, True, color)
            target.blit(surf, (x, y))
            y += dy

        line("Gradient Descent Arena", YELLOW, BIG_FONT, 42)
        line(self.objective.name, CYAN)
        wrapped = wrap_text(self.objective.description, SMALL_FONT, PANEL_RECT.width - 36)
        for segment in wrapped:
            line(segment, MUTED, SMALL_FONT, 20)
        y += 10

        line(f"Learning rate     : {self.learning_rate:.3f}")
        line(f"Momentum          : {self.momentum:.2f}")
        line(f"Steps taken       : {self.steps}")
        line(f"Current cost      : {self.current_cost():.4f}")
        gx, gy = self.current_grad()
        line(f"Gradient magnitude: {math.hypot(gx, gy):.4f}")
        line(f"Distance to min   : {self.dist_to_minimum():.4f}")
        line(f"Auto-run          : {'ON' if self.auto_run else 'OFF'}")
        line(f"Round score       : {self.score}")
        line(f"Best score        : {self.best_score if self.best_score is not None else '-'}")
        y += 12

        status_color = GREEN if self.converged else RED if self.diverged else WHITE
        status = "Converged" if self.converged else "Diverged" if self.diverged else "In progress"
        line(f"Status: {status}", status_color)

        y += 8
        for segment in wrap_text(self.message, SMALL_FONT, PANEL_RECT.width - 36):
            line(segment, MUTED, SMALL_FONT, 20)

        y += 18
        line("Controls", YELLOW)
        controls = [
            "SPACE  step once",
            "A      toggle auto-run",
            "R      new random spawn",
            "N      retry same spawn",
            "UP/DOWN adjust learning rate",
            "LEFT/RIGHT adjust momentum",
            "1/2/3  switch surface",
            "ESC    quit",
        ]
        for c in controls:
            line(c, MUTED, SMALL_FONT, 22)

        y += 12
        line("Legend", YELLOW)
        legends = [
            (AGENT_COLOR, "agent position"),
            (MINIMUM_COLOR, "target minimum"),
            (ORANGE, "gradient direction"),
            (PURPLE, "momentum/velocity"),
            (CYAN, "descent path"),
        ]
        for color, label in legends:
            pygame.draw.circle(target, color, (x + 8, y + 10), 6)
            surf = SMALL_FONT.render(label, True, MUTED)
            target.blit(surf, (x + 24, y))
            y += 22

    def draw(self, target):
        target.fill(BG)
        self.heatmap.draw(target)
        self.draw_grid(target)
        pygame.draw.rect(target, WHITE, PLOT_RECT, 2, border_radius=6)
        self.draw_path(target)
        self.draw_agent(target)
        self.draw_plot_labels(target)
        self.draw_panel(target)

    def draw_plot_labels(self, target):
        title = BIG_FONT.render("Optimization Surface", True, WHITE)
        target.blit(title, (PLOT_RECT.left + 16, PLOT_RECT.top + 10))

        xlab = SMALL_FONT.render("x", True, MUTED)
        ylab = SMALL_FONT.render("y", True, MUTED)
        target.blit(xlab, (PLOT_RECT.right - 20, world_to_screen(WORLD_MAX, 0)[1] + 8))
        target.blit(ylab, (world_to_screen(0, WORLD_MAX)[0] + 8, PLOT_RECT.top + 6))

        note = SMALL_FONT.render("Lower cost = cooler colors near the center basin", True, MUTED)
        target.blit(note, (PLOT_RECT.left + 16, PLOT_RECT.bottom - 26))


def wrap_text(text, font, max_width):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = word if not current else current + " " + word
        if font.size(candidate)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def main():
    game = Game()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                elif event.key == pygame.K_SPACE:
                    game.take_step()
                elif event.key == pygame.K_a:
                    game.auto_run = not game.auto_run
                elif event.key == pygame.K_r:
                    game.reset(new_spawn=True)
                elif event.key == pygame.K_n:
                    game.reset(new_spawn=False)
                elif event.key == pygame.K_UP:
                    game.learning_rate = clamp(game.learning_rate + 0.02, 0.01, 2.0)
                elif event.key == pygame.K_DOWN:
                    game.learning_rate = clamp(game.learning_rate - 0.02, 0.01, 2.0)
                elif event.key == pygame.K_RIGHT:
                    game.momentum = clamp(game.momentum + 0.05, 0.0, 0.98)
                elif event.key == pygame.K_LEFT:
                    game.momentum = clamp(game.momentum - 0.05, 0.0, 0.98)
                elif event.key == pygame.K_1:
                    game.set_objective(0)
                elif event.key == pygame.K_2:
                    game.set_objective(1)
                elif event.key == pygame.K_3:
                    game.set_objective(2)

        game.update()
        game.draw(SCREEN)
        pygame.display.flip()
        CLOCK.tick(60)


if __name__ == "__main__":
    main()
