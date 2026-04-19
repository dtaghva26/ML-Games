import math
import random
import sys
from dataclasses import dataclass

import pygame


# ============================================================
# Single Variable Gradient Descent Lab
# ============================================================
# A Pygame teaching game for understanding gradient descent on
# single-variable functions such as f(x) = x^10.
#
# Menu controls
#   UP / DOWN        choose function
#   ENTER            select function
#   ESC              quit
#
# Simulation controls
#   SPACE            take one gradient descent step
#   A                toggle auto-run
#   R                random restart
#   N                retry same spawn
#   UP / DOWN        increase / decrease learning rate
#   LEFT / RIGHT     decrease / increase momentum
#   W / S            increase / decrease weight decay
#   C                toggle gradient clipping
#   Z / X            zoom in / zoom out
#   [ / ]            decrease / increase auto-step delay
#   TAB              return to function menu
#   ESC              quit
# ============================================================

pygame.init()
pygame.display.set_caption("Single Variable Gradient Descent Lab")

WIDTH, HEIGHT = 1280, 820
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
CLOCK = pygame.time.Clock()

FONT = pygame.font.SysFont("consolas", 20)
SMALL = pygame.font.SysFont("consolas", 16)
H1 = pygame.font.SysFont("consolas", 28, bold=True)
TITLE = pygame.font.SysFont("consolas", 34, bold=True)

BG = (10, 14, 22)
PANEL = (22, 28, 42)
PANEL_ALT = (28, 36, 54)
BORDER = (74, 92, 120)
TEXT = (240, 245, 255)
MUTED = (182, 192, 212)
WHITE = (255, 255, 255)
GRID = (40, 48, 64)
ACCENT = (110, 220, 255)
YELLOW = (255, 220, 110)
GREEN = (100, 240, 150)
RED = (255, 110, 110)
ORANGE = (255, 175, 90)
PURPLE = (210, 150, 255)
CYAN = (110, 255, 240)

GRAPH_RECT = pygame.Rect(30, 30, 800, 760)
SIDE_RECT = pygame.Rect(860, 30, 390, 760)
MENU_RECT = pygame.Rect(80, 70, 1120, 680)

STATE_MENU = "menu"
STATE_SIM = "sim"
TRAIL_LIMIT = 600


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def wrap_text(text, font, width):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = word if not current else current + " " + word
        if font.size(candidate)[0] <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


@dataclass
class SingleVarFunction:
    name: str
    formula: str
    description: str
    hint: str
    default_x_range: tuple

    def value(self, x):
        raise NotImplementedError

    def grad(self, x):
        raise NotImplementedError

    def minima(self):
        return [0.0]

    def suggested_lr(self):
        return 0.01

    def spawn_range(self):
        return (-2.0, 2.0)


class XSquared(SingleVarFunction):
    def __init__(self):
        super().__init__(
            name="Quadratic",
            formula="f(x) = x^2",
            description="The simplest convex objective. Great for learning the mechanics of 1D gradient descent.",
            hint="A moderate learning rate converges quickly and smoothly.",
            default_x_range=(-3.0, 3.0),
        )

    def value(self, x):
        return x * x

    def grad(self, x):
        return 2 * x

    def suggested_lr(self):
        return 0.18

    def spawn_range(self):
        return (-2.5, 2.5)


class XFourth(SingleVarFunction):
    def __init__(self):
        super().__init__(
            name="Quartic",
            formula="f(x) = x^4",
            description="A flatter minimum than x². This helps show slower progress near convergence.",
            hint="Near zero, the gradient shrinks quickly, so the last part of convergence feels slow.",
            default_x_range=(-2.5, 2.5),
        )

    def value(self, x):
        return x ** 4

    def grad(self, x):
        return 4 * x ** 3

    def suggested_lr(self):
        return 0.08

    def spawn_range(self):
        return (-1.8, 1.8)


class XTenth(SingleVarFunction):
    def __init__(self):
        super().__init__(
            name="Tenth Power",
            formula="f(x) = x^10",
            description="A classic extreme-shape example: huge gradients away from zero and tiny gradients near the minimum.",
            hint="Too large a learning rate explodes. Too small a rate crawls near x = 0.",
            default_x_range=(-1.8, 1.8),
        )

    def value(self, x):
        return x ** 10

    def grad(self, x):
        return 10 * x ** 9

    def suggested_lr(self):
        return 0.012

    def spawn_range(self):
        return (-1.6, 1.6)


class DoubleWell(SingleVarFunction):
    def __init__(self):
        super().__init__(
            name="Double Well",
            formula="f(x) = x^4 - 3x^2 + 1",
            description="A non-convex function with two low basins. Good for showing how the starting point affects which minimum is reached.",
            hint="The agent will usually fall into the nearest basin depending on where it starts.",
            default_x_range=(-2.5, 2.5),
        )

    def value(self, x):
        return x ** 4 - 3 * x ** 2 + 1

    def grad(self, x):
        return 4 * x ** 3 - 6 * x

    def minima(self):
        m = math.sqrt(1.5)
        return [-m, m]

    def suggested_lr(self):
        return 0.05

    def spawn_range(self):
        return (-2.0, 2.0)


class SinusoidalBowl(SingleVarFunction):
    def __init__(self):
        super().__init__(
            name="Wavy Bowl",
            formula="f(x) = sin(2x) + 0.15x^2",
            description="A smooth curve with ripples. This shows how local oscillations can slow or complicate descent.",
            hint="Momentum may help carry the agent across shallow wiggles, but can also overshoot.",
            default_x_range=(-6.0, 6.0),
        )

    def value(self, x):
        return math.sin(2 * x) + 0.15 * x * x

    def grad(self, x):
        return 2 * math.cos(2 * x) + 0.30 * x

    def minima(self):
        xs = []
        for guess in [i * 0.25 for i in range(-20, 21)]:
            x = guess
            for _ in range(30):
                g = self.grad(x)
                h = -4 * math.sin(2 * x) + 0.30
                if abs(h) < 1e-8:
                    break
                x = x - g / h
            if -6 <= x <= 6:
                if all(abs(x - y) > 0.05 for y in xs):
                    h = -4 * math.sin(2 * x) + 0.30
                    if h > 0:
                        xs.append(x)
        xs.sort()
        return xs[:6]

    def suggested_lr(self):
        return 0.04

    def spawn_range(self):
        return (-5.0, 5.0)


FUNCTIONS = [XSquared(), XFourth(), XTenth(), DoubleWell(), SinusoidalBowl()]


class SingleVarGame:
    def __init__(self):
        self.state = STATE_MENU
        self.menu_index = 0
        self.func = FUNCTIONS[0]

        self.learning_rate = self.func.suggested_lr()
        self.momentum = 0.0
        self.weight_decay = 0.0
        self.clip_enabled = True
        self.clip_value = 12.0
        self.zoom = 1.0
        self.auto_run = False
        self.auto_delay_ms = 110
        self.last_auto = 0
        self.best_score = None
        self.spawn_memory = None
        self.message = "Choose a single-variable function to begin."

        self.reset(new_spawn=True)

    def choose_function(self):
        self.func = FUNCTIONS[self.menu_index]
        self.learning_rate = self.func.suggested_lr()
        self.momentum = 0.0
        self.weight_decay = 0.0
        self.clip_enabled = True
        self.zoom = 1.0
        self.auto_run = False
        self.spawn_memory = None
        self.reset(new_spawn=True)
        self.state = STATE_SIM
        self.message = "Selected function. Tune the optimizer and make x converge."

    def x_range(self):
        lo, hi = self.func.default_x_range
        center = (lo + hi) / 2
        half = (hi - lo) / 2 / self.zoom
        return center - half, center + half

    def y_range(self):
        xlo, xhi = self.x_range()
        samples = []
        for i in range(500):
            x = lerp(xlo, xhi, i / 499)
            try:
                y = self.func.value(x)
            except OverflowError:
                continue
            if math.isfinite(y):
                samples.append(y)
        if not samples:
            return -1, 1
        ymin = min(samples)
        ymax = max(samples)
        pad = max(0.2, (ymax - ymin) * 0.12)
        if abs(ymax - ymin) < 1e-6:
            pad = 1.0
        return ymin - pad, ymax + pad

    def graph_to_screen(self, x, y):
        xlo, xhi = self.x_range()
        ylo, yhi = self.y_range()
        sx = GRAPH_RECT.left + (x - xlo) / (xhi - xlo) * GRAPH_RECT.width
        sy = GRAPH_RECT.bottom - (y - ylo) / (yhi - ylo) * GRAPH_RECT.height
        return int(sx), int(sy)

    def reset(self, new_spawn=True):
        if new_spawn or self.spawn_memory is None:
            lo, hi = self.func.spawn_range()
            while True:
                x = random.uniform(lo, hi)
                if all(abs(x - m) > 0.35 for m in self.func.minima()[:2] or [0.0]):
                    break
            self.spawn_memory = x
        else:
            x = self.spawn_memory

        self.x = x
        self.v = 0.0
        self.steps = 0
        self.score = 0
        self.trail = [self.x]
        self.converged = False
        self.diverged = False
        self.last_dx = 0.0

    def raw_gradient(self):
        return self.func.grad(self.x) + self.weight_decay * self.x

    def used_gradient(self):
        g = self.raw_gradient()
        if self.clip_enabled:
            g = clamp(g, -self.clip_value, self.clip_value)
        return g

    def nearest_minimum(self):
        minima = self.func.minima()
        if not minima:
            return 0.0
        return min(minima, key=lambda m: abs(self.x - m))

    def distance_to_minimum(self):
        return abs(self.x - self.nearest_minimum())

    def take_step(self):
        if self.converged or self.diverged:
            return

        g = self.used_gradient()
        self.v = self.momentum * self.v - self.learning_rate * g
        self.last_dx = self.v
        self.x += self.v
        self.steps += 1
        self.trail.append(self.x)
        if len(self.trail) > TRAIL_LIMIT:
            self.trail.pop(0)

        try:
            y = self.func.value(self.x)
        except OverflowError:
            self.diverged = True
            self.message = "Diverged. Numerical values exploded."
            return

        if not math.isfinite(self.x) or not math.isfinite(y) or abs(self.x) > 1e4 or abs(y) > 1e8:
            self.diverged = True
            self.message = "Diverged. The learning rate is too aggressive for this function."
            return

        dist = self.distance_to_minimum()
        grad_mag = abs(self.raw_gradient())
        if dist < 0.02 and grad_mag < 0.03 and abs(self.last_dx) < 0.02:
            self.converged = True
            self.score = max(0, int(2500 - self.steps * 20 - abs(y) * 80))
            if self.best_score is None or self.score > self.best_score:
                self.best_score = self.score
            self.message = "Converged. x settled near a minimum of the selected function."
            return

        if self.steps > 360:
            self.message = "Still descending. Try changing the learning rate, momentum, or clipping."
        else:
            self.message = "Optimization in progress."

    def update(self, dt, keys):
        if self.state == STATE_SIM:
            self.apply_continuous_controls(dt, keys)
            if self.auto_run and not (self.converged or self.diverged):
                now = pygame.time.get_ticks()
                if now - self.last_auto >= self.auto_delay_ms:
                    self.take_step()
                    self.last_auto = now

    def apply_continuous_controls(self, dt, keys):
        # Smooth hold-to-adjust behavior for hyperparameters.
        # dt is in seconds, so these rates feel similar across frame rates.
        lr_rate = 0.65
        momentum_rate = 0.90
        decay_rate = 0.08
        zoom_rate = 1.45
        delay_rate = 180.0

        if keys[pygame.K_UP]:
            self.learning_rate = clamp(self.learning_rate + lr_rate * dt, 0.001, 1.0)
        if keys[pygame.K_DOWN]:
            self.learning_rate = clamp(self.learning_rate - lr_rate * dt, 0.001, 1.0)
        if keys[pygame.K_RIGHT]:
            self.momentum = clamp(self.momentum + momentum_rate * dt, 0.0, 0.98)
        if keys[pygame.K_LEFT]:
            self.momentum = clamp(self.momentum - momentum_rate * dt, 0.0, 0.98)
        if keys[pygame.K_w]:
            self.weight_decay = clamp(self.weight_decay + decay_rate * dt, 0.0, 0.30)
        if keys[pygame.K_s]:
            self.weight_decay = clamp(self.weight_decay - decay_rate * dt, 0.0, 0.30)
        if keys[pygame.K_z]:
            self.zoom = clamp(self.zoom * (zoom_rate ** dt), 0.4, 12.0)
        if keys[pygame.K_x]:
            self.zoom = clamp(self.zoom / (zoom_rate ** dt), 0.4, 12.0)
        if keys[pygame.K_LEFTBRACKET]:
            self.auto_delay_ms = int(clamp(self.auto_delay_ms - delay_rate * dt, 20, 500))
        if keys[pygame.K_RIGHTBRACKET]:
            self.auto_delay_ms = int(clamp(self.auto_delay_ms + delay_rate * dt, 20, 500))

    def handle_keydown(self, key):
        if self.state == STATE_MENU:
            self.handle_menu(key)
        else:
            self.handle_sim(key)

    def handle_menu(self, key):
        if key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit()
        elif key == pygame.K_UP:
            self.menu_index = (self.menu_index - 1) % len(FUNCTIONS)
        elif key == pygame.K_DOWN:
            self.menu_index = (self.menu_index + 1) % len(FUNCTIONS)
        elif key == pygame.K_RETURN:
            self.choose_function()

    def handle_sim(self, key):
        if key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit()
        elif key == pygame.K_TAB:
            self.state = STATE_MENU
            self.auto_run = False
            self.message = "Returned to the function menu."
        elif key == pygame.K_SPACE:
            self.take_step()
        elif key == pygame.K_a:
            self.auto_run = not self.auto_run
        elif key == pygame.K_r:
            self.reset(new_spawn=True)
        elif key == pygame.K_n:
            self.reset(new_spawn=False)
        elif key == pygame.K_c:
            self.clip_enabled = not self.clip_enabled

    def draw(self, target):
        target.fill(BG)
        if self.state == STATE_MENU:
            self.draw_menu(target)
        else:
            self.draw_sim(target)

    def draw_menu(self, target):
        pygame.draw.rect(target, PANEL, MENU_RECT, border_radius=18)
        pygame.draw.rect(target, BORDER, MENU_RECT, 2, border_radius=18)

        target.blit(TITLE.render("Single Variable Gradient Descent Lab", True, YELLOW), (MENU_RECT.left + 28, MENU_RECT.top + 26))
        target.blit(FONT.render("Pick a 1D function, then tune gradient descent and watch x move along the curve.", True, MUTED), (MENU_RECT.left + 28, MENU_RECT.top + 72))

        list_x = MENU_RECT.left + 30
        list_y = MENU_RECT.top + 130
        list_w = 420
        detail_x = MENU_RECT.left + 490
        detail_y = list_y

        for i, func in enumerate(FUNCTIONS):
            rect = pygame.Rect(list_x, list_y + i * 92, list_w, 76)
            selected = i == self.menu_index
            fill = PANEL_ALT if selected else (18, 24, 36)
            border = ACCENT if selected else (55, 68, 92)
            pygame.draw.rect(target, fill, rect, border_radius=12)
            pygame.draw.rect(target, border, rect, 2, border_radius=12)
            target.blit(H1.render(func.name, True, WHITE), (rect.x + 16, rect.y + 10))
            target.blit(SMALL.render(func.formula, True, CYAN if selected else MUTED), (rect.x + 16, rect.y + 44))

        selected = FUNCTIONS[self.menu_index]
        detail_rect = pygame.Rect(detail_x, detail_y, 620, 500)
        pygame.draw.rect(target, PANEL_ALT, detail_rect, border_radius=14)
        pygame.draw.rect(target, BORDER, detail_rect, 2, border_radius=14)

        x = detail_rect.left + 20
        y = detail_rect.top + 20
        target.blit(H1.render(selected.name, True, ACCENT), (x, y))
        y += 46
        target.blit(FONT.render(selected.formula, True, YELLOW), (x, y))
        y += 40
        for line in wrap_text(selected.description, FONT, detail_rect.width - 40):
            target.blit(FONT.render(line, True, TEXT), (x, y))
            y += 28
        y += 14
        target.blit(FONT.render("Optimizer hint", True, GREEN), (x, y))
        y += 30
        for line in wrap_text(selected.hint, FONT, detail_rect.width - 40):
            target.blit(FONT.render(line, True, MUTED), (x, y))
            y += 28
        y += 18
        target.blit(FONT.render(f"Suggested learning rate: {selected.suggested_lr():.3f}", True, WHITE), (x, y))
        y += 34
        mins = ", ".join(f"{m:.3f}" for m in selected.minima()[:5])
        target.blit(FONT.render(f"Known minima near x = {mins}", True, WHITE), (x, y))
        y += 34
        target.blit(FONT.render(f"Recommended start range: [{selected.spawn_range()[0]:.2f}, {selected.spawn_range()[1]:.2f}]", True, WHITE), (x, y))

        footer = pygame.Rect(detail_x, detail_y + 530, 620, 90)
        pygame.draw.rect(target, (18, 24, 36), footer, border_radius=12)
        pygame.draw.rect(target, BORDER, footer, 2, border_radius=12)
        target.blit(FONT.render("Controls", True, YELLOW), (footer.x + 18, footer.y + 14))
        target.blit(FONT.render("UP/DOWN to choose a function", True, MUTED), (footer.x + 18, footer.y + 46))
        target.blit(FONT.render("ENTER to open the 1D descent lab", True, MUTED), (footer.x + 320, footer.y + 46))

    def draw_sim(self, target):
        self.draw_graph_panel(target)
        self.draw_side_panel(target)

    def draw_graph_panel(self, target):
        pygame.draw.rect(target, PANEL, GRAPH_RECT, border_radius=16)
        pygame.draw.rect(target, BORDER, GRAPH_RECT, 2, border_radius=16)

        xlo, xhi = self.x_range()
        ylo, yhi = self.y_range()

        for i in range(11):
            t = i / 10
            x = int(GRAPH_RECT.left + t * GRAPH_RECT.width)
            y = int(GRAPH_RECT.top + t * GRAPH_RECT.height)
            pygame.draw.line(target, GRID, (x, GRAPH_RECT.top), (x, GRAPH_RECT.bottom), 1)
            pygame.draw.line(target, GRID, (GRAPH_RECT.left, y), (GRAPH_RECT.right, y), 1)

        if xlo <= 0 <= xhi:
            sx, _ = self.graph_to_screen(0, ylo)
            pygame.draw.line(target, (96, 106, 126), (sx, GRAPH_RECT.top), (sx, GRAPH_RECT.bottom), 2)
        if ylo <= 0 <= yhi:
            _, sy = self.graph_to_screen(xlo, 0)
            pygame.draw.line(target, (96, 106, 126), (GRAPH_RECT.left, sy), (GRAPH_RECT.right, sy), 2)

        pts = []
        for i in range(GRAPH_RECT.width):
            x = lerp(xlo, xhi, i / (GRAPH_RECT.width - 1))
            try:
                y = self.func.value(x)
            except OverflowError:
                continue
            if math.isfinite(y):
                pts.append(self.graph_to_screen(x, y))
        if len(pts) > 1:
            pygame.draw.lines(target, CYAN, False, pts, 3)

        minima = self.func.minima()
        for m in minima[:8]:
            try:
                my = self.func.value(m)
            except OverflowError:
                continue
            if xlo <= m <= xhi and ylo <= my <= yhi:
                mp = self.graph_to_screen(m, my)
                pygame.draw.circle(target, GREEN, mp, 8)
                pygame.draw.circle(target, WHITE, mp, 12, 2)

        trail_points = []
        for tx in self.trail:
            try:
                ty = self.func.value(tx)
            except OverflowError:
                continue
            if math.isfinite(ty):
                trail_points.append(self.graph_to_screen(tx, ty))
        if len(trail_points) > 1:
            pygame.draw.lines(target, WHITE, False, trail_points, 2)
            for i, p in enumerate(trail_points[:-1]):
                if i % 5 == 0:
                    pygame.draw.circle(target, PURPLE, p, 2)

        y = self.func.value(self.x)
        pos = self.graph_to_screen(self.x, y)
        pygame.draw.circle(target, RED, pos, 10)
        pygame.draw.circle(target, WHITE, pos, 15, 2)

        g = self.used_gradient()
        tangent_dx = 0.25 * (xhi - xlo) / 8
        x1 = self.x - tangent_dx
        x2 = self.x + tangent_dx
        y1 = y + self.raw_gradient() * (x1 - self.x)
        y2 = y + self.raw_gradient() * (x2 - self.x)
        p1 = self.graph_to_screen(x1, y1)
        p2 = self.graph_to_screen(x2, y2)
        pygame.draw.line(target, ORANGE, p1, p2, 3)

        dir_end = self.graph_to_screen(self.x - g * 0.12, y)
        pygame.draw.line(target, ORANGE, pos, dir_end, 4)
        self.draw_arrow_head(target, pos, dir_end, ORANGE)

        vel_end = self.graph_to_screen(self.x + self.v * 1.8, y)
        pygame.draw.line(target, PURPLE, pos, vel_end, 3)
        self.draw_arrow_head(target, pos, vel_end, PURPLE)

        target.blit(H1.render("1D Function View", True, WHITE), (GRAPH_RECT.left + 18, GRAPH_RECT.top + 12))
        target.blit(SMALL.render("Red = current position, green = minima, orange = descent/tangent cues", True, MUTED), (GRAPH_RECT.left + 18, GRAPH_RECT.bottom - 26))

    def draw_arrow_head(self, target, start, end, color):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        mag = math.hypot(dx, dy)
        if mag < 1:
            return
        ux, uy = dx / mag, dy / mag
        left = (end[0] - 12 * ux + 6 * uy, end[1] - 12 * uy - 6 * ux)
        right = (end[0] - 12 * ux - 6 * uy, end[1] - 12 * uy + 6 * ux)
        pygame.draw.polygon(target, color, [end, left, right])

    def draw_side_panel(self, target):
        pygame.draw.rect(target, PANEL, SIDE_RECT, border_radius=16)
        pygame.draw.rect(target, BORDER, SIDE_RECT, 2, border_radius=16)

        x = SIDE_RECT.left + 16
        y = SIDE_RECT.top + 16

        def line(msg, color=TEXT, font=FONT, dy=28):
            nonlocal y
            target.blit(font.render(msg, True, color), (x, y))
            y += dy

        line("Selected Function", YELLOW, H1, 42)
        line(self.func.name, ACCENT)
        line(self.func.formula, CYAN, SMALL, 24)
        y += 8

        for seg in wrap_text(self.func.description, SMALL, SIDE_RECT.width - 32):
            line(seg, MUTED, SMALL, 20)

        y += 12
        line("Optimizer Settings", YELLOW)
        line(f"Learning rate : {self.learning_rate:.3f}")
        line(f"Momentum      : {self.momentum:.2f}")
        line(f"Weight decay  : {self.weight_decay:.3f}")
        line(f"Clipping      : {'ON' if self.clip_enabled else 'OFF'}")
        if self.clip_enabled:
            line(f"Clip value    : ±{self.clip_value:.1f}")
        line(f"Zoom          : {self.zoom:.2f}x")
        line(f"Auto-step ms  : {self.auto_delay_ms}")
        y += 8

        raw_g = self.raw_gradient()
        used_g = self.used_gradient()
        fx = self.func.value(self.x)
        line("Current State", YELLOW)
        line(f"x             : {self.x:.6f}")
        line(f"f(x)          : {fx:.6f}")
        line(f"Raw grad      : {raw_g:.6f}")
        line(f"Used grad     : {used_g:.6f}")
        line(f"Velocity      : {self.v:.6f}")
        line(f"Delta x       : {self.last_dx:.6f}")
        line(f"Distance      : {self.distance_to_minimum():.6f}")
        line(f"Steps         : {self.steps}")
        line(f"Auto-run      : {'ON' if self.auto_run else 'OFF'}")
        status = "Converged" if self.converged else "Diverged" if self.diverged else "Running"
        color = GREEN if self.converged else RED if self.diverged else WHITE
        line(f"Status        : {status}", color)
        line(f"Round score   : {self.score}")
        line(f"Best score    : {self.best_score if self.best_score is not None else '-'}")
        y += 8

        line("Update Rule", YELLOW)
        line("g = f'(x) + decay·x", WHITE, SMALL, 22)
        line("if clipping: g = clip(g)", WHITE, SMALL, 22)
        line("v = m·v - lr·g", WHITE, SMALL, 22)
        line("x = x + v", WHITE, SMALL, 22)
        y += 8

        eq = f"x_new = {self.x:.4f} + ({self.v:.4f})"
        line(eq, ACCENT, SMALL, 24)

        for seg in wrap_text(self.message, SMALL, SIDE_RECT.width - 32):
            line(seg, MUTED, SMALL, 20)

        y += 14
        line("Controls", YELLOW)
        controls = [
            "SPACE  one descent step",
            "A      auto-run on/off",
            "R      random restart",
            "N      retry same spawn",
            "UP/DOWN   learning rate",
            "LEFT/RIGHT momentum",
            "W/S       weight decay",
            "C         toggle clipping",
            "Z/X       zoom in/out",
            "[/]       auto-step speed",
            "TAB       back to menu",
            "ESC       quit",
        ]
        for c in controls:
            line(c, MUTED, SMALL, 20)


def main():
    game = SingleVarGame()
    while True:
        dt = CLOCK.tick(60) / 1000.0
        keys = pygame.key.get_pressed()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                game.handle_keydown(event.key)

        game.update(dt, keys)
        game.draw(SCREEN)
        pygame.display.flip()


if __name__ == "__main__":
    main()
