import math
import random
import sys
from dataclasses import dataclass

import pygame


# ============================================================
# Function Convergence Lab
# ============================================================
# A Pygame teaching game for understanding gradient descent.
#
# Flow:
#   1) User sees a list of available functions.
#   2) User selects a function.
#   3) User enters the optimizer lab, where gradient descent
#      runs on the chosen 2D surface.
#
# Controls (menu)
#   UP / DOWN     navigate function list
#   ENTER         select function
#   ESC           quit
#
# Controls (simulation)
#   SPACE         take one gradient descent step
#   A             toggle auto-run
#   R             random restart
#   N             retry same spawn
#   UP / DOWN     increase / decrease learning rate
#   LEFT / RIGHT  decrease / increase momentum
#   W / S         increase / decrease weight decay
#   [ / ]         decrease / increase step delay
#   TAB           return to function menu
#   ESC           quit
# ============================================================

pygame.init()
pygame.display.set_caption("Function Convergence Lab")

WIDTH, HEIGHT = 1280, 820
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
CLOCK = pygame.time.Clock()

FONT = pygame.font.SysFont("consolas", 20)
SMALL = pygame.font.SysFont("consolas", 16)
TITLE = pygame.font.SysFont("consolas", 34, bold=True)
H1 = pygame.font.SysFont("consolas", 28, bold=True)

BG = (10, 14, 22)
PANEL = (22, 28, 42)
PANEL_2 = (28, 36, 54)
BORDER = (74, 92, 120)
TEXT = (240, 245, 255)
MUTED = (180, 192, 210)
ACCENT = (110, 220, 255)
YELLOW = (255, 220, 110)
GREEN = (100, 240, 150)
RED = (255, 110, 110)
PURPLE = (208, 150, 255)
ORANGE = (255, 170, 85)
CYAN = (110, 255, 240)
GRID = (42, 48, 64)
WHITE = (255, 255, 255)

PLOT_RECT = pygame.Rect(30, 30, 760, 760)
SIDE_RECT = pygame.Rect(820, 30, 430, 760)
MENU_RECT = pygame.Rect(80, 70, 1120, 680)

WORLD_MIN = -6.0
WORLD_MAX = 6.0
TRAIL_MAX = 500

STATE_MENU = "menu"
STATE_SIM = "simulation"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def world_to_screen(x, y):
    sx = PLOT_RECT.left + (x - WORLD_MIN) / (WORLD_MAX - WORLD_MIN) * PLOT_RECT.width
    sy = PLOT_RECT.bottom - (y - WORLD_MIN) / (WORLD_MAX - WORLD_MIN) * PLOT_RECT.height
    return int(sx), int(sy)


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
class SurfaceFunction:
    name: str
    formula: str
    description: str
    hint: str

    def value(self, x, y):
        raise NotImplementedError

    def grad(self, x, y):
        raise NotImplementedError

    def suggested_lr(self):
        return 0.15

    def minimum(self):
        return 0.0, 0.0


class QuadraticBowl(SurfaceFunction):
    def __init__(self):
        super().__init__(
            name="Quadratic Bowl",
            formula="f(x, y) = 0.15x² + 0.09y²",
            description="A smooth convex function. Best for learning the basic mechanics of gradient descent.",
            hint="Try a medium learning rate first. Convergence should be stable and direct.",
        )

    def value(self, x, y):
        return 0.15 * x * x + 0.09 * y * y

    def grad(self, x, y):
        return 0.30 * x, 0.18 * y

    def suggested_lr(self):
        return 0.45


class OffsetBasin(SurfaceFunction):
    def __init__(self):
        super().__init__(
            name="Offset Basin",
            formula="f(x, y) = 0.12(x-2)² + 0.18(y+1.5)²",
            description="A shifted minimum. Useful for showing that gradient descent is not always heading toward the origin.",
            hint="Notice the target minimum is not at (0, 0). Watch how the gradients point into the basin.",
        )

    def value(self, x, y):
        return 0.12 * (x - 2.0) ** 2 + 0.18 * (y + 1.5) ** 2

    def grad(self, x, y):
        return 0.24 * (x - 2.0), 0.36 * (y + 1.5)

    def suggested_lr(self):
        return 0.35

    def minimum(self):
        return 2.0, -1.5


class NarrowValley(SurfaceFunction):
    def __init__(self):
        super().__init__(
            name="Narrow Valley",
            formula="f(x, y) = 0.02x² + 0.75y²",
            description="A long ravine with very different curvature along x and y. Classic zig-zag behavior appears here.",
            hint="Use smaller learning rates or add momentum carefully to reduce oscillation.",
        )

    def value(self, x, y):
        return 0.02 * x * x + 0.75 * y * y

    def grad(self, x, y):
        return 0.04 * x, 1.50 * y

    def suggested_lr(self):
        return 0.12


class RippledSurface(SurfaceFunction):
    def __init__(self):
        super().__init__(
            name="Rippled Surface",
            formula="f(x, y) = 0.10x² + 0.10y² + 0.45sin(1.4x)sin(1.4y)",
            description="A bowl with ripples. This surface demonstrates how local structure can complicate optimization.",
            hint="A high learning rate may bounce across ripples. Momentum can help or hurt, depending on your settings.",
        )

    def value(self, x, y):
        return 0.10 * x * x + 0.10 * y * y + 0.45 * math.sin(1.4 * x) * math.sin(1.4 * y)

    def grad(self, x, y):
        gx = 0.20 * x + 0.63 * math.cos(1.4 * x) * math.sin(1.4 * y)
        gy = 0.20 * y + 0.63 * math.sin(1.4 * x) * math.cos(1.4 * y)
        return gx, gy

    def suggested_lr(self):
        return 0.16


class SaddleDemo(SurfaceFunction):
    def __init__(self):
        super().__init__(
            name="Saddle Demo",
            formula="f(x, y) = 0.16x² - 0.10y² + 0.04y⁴",
            description="A saddle-like landscape. Great for showing directions with opposite behavior and flatter unstable regions.",
            hint="Observe how the path behaves near the central flat area before settling into a basin.",
        )

    def value(self, x, y):
        return 0.16 * x * x - 0.10 * y * y + 0.04 * y ** 4

    def grad(self, x, y):
        return 0.32 * x, -0.20 * y + 0.16 * y ** 3

    def suggested_lr(self):
        return 0.10


FUNCTIONS = [
    QuadraticBowl(),
    OffsetBasin(),
    NarrowValley(),
    RippledSurface(),
    SaddleDemo(),
]


class Heatmap:
    def __init__(self, func):
        self.surface = pygame.Surface((PLOT_RECT.width, PLOT_RECT.height))
        self.rebuild(func)

    def rebuild(self, func):
        size = 140
        vals = []
        for j in range(size):
            row = []
            y = lerp(WORLD_MAX, WORLD_MIN, j / (size - 1))
            for i in range(size):
                x = lerp(WORLD_MIN, WORLD_MAX, i / (size - 1))
                row.append(func.value(x, y))
            vals.append(row)

        flat = [v for row in vals for v in row]
        vmin = min(flat)
        vmax = max(flat)
        span = max(vmax - vmin, 1e-6)

        cell_w = PLOT_RECT.width / size
        cell_h = PLOT_RECT.height / size

        for j in range(size):
            for i in range(size):
                t = (vals[j][i] - vmin) / span
                color = self.color_map(t)
                rect = pygame.Rect(int(i * cell_w), int(j * cell_h), math.ceil(cell_w) + 1, math.ceil(cell_h) + 1)
                pygame.draw.rect(self.surface, color, rect)

    @staticmethod
    def color_map(t):
        t = clamp(t, 0.0, 1.0)
        if t < 0.25:
            u = t / 0.25
            return (20 + int(20 * u), 45 + int(110 * u), 80 + int(110 * u))
        if t < 0.50:
            u = (t - 0.25) / 0.25
            return (40 + int(90 * u), 155 + int(65 * u), 190 - int(70 * u))
        if t < 0.75:
            u = (t - 0.50) / 0.25
            return (130 + int(100 * u), 220 - int(70 * u), 120 - int(70 * u))
        u = (t - 0.75) / 0.25
        return (230 + int(20 * u), 150 - int(95 * u), 50 - int(20 * u))

    def draw(self, target):
        target.blit(self.surface, PLOT_RECT.topleft)


class ConvergenceGame:
    def __init__(self):
        self.state = STATE_MENU
        self.menu_index = 0
        self.selected_function = FUNCTIONS[0]
        self.heatmap = Heatmap(self.selected_function)

        self.learning_rate = self.selected_function.suggested_lr()
        self.momentum = 0.0
        self.weight_decay = 0.0
        self.auto_run = False
        self.auto_delay_ms = 120
        self.last_auto = 0
        self.best_score = None

        self.spawn_memory = None
        self.message = "Choose a function to begin."
        self.reset(new_spawn=True)

    def choose_function(self):
        self.selected_function = FUNCTIONS[self.menu_index]
        self.learning_rate = self.selected_function.suggested_lr()
        self.momentum = 0.0
        self.weight_decay = 0.0
        self.auto_run = False
        self.heatmap.rebuild(self.selected_function)
        self.reset(new_spawn=True)
        self.state = STATE_SIM
        self.message = "Selected function. Tune optimizer settings and make the agent converge."

    def reset(self, new_spawn=True):
        if new_spawn or self.spawn_memory is None:
            while True:
                x = random.uniform(WORLD_MIN + 1.0, WORLD_MAX - 1.0)
                y = random.uniform(WORLD_MIN + 1.0, WORLD_MAX - 1.0)
                mx, my = self.selected_function.minimum()
                if math.hypot(x - mx, y - my) > 2.5:
                    break
            self.spawn_memory = (x, y)
        else:
            x, y = self.spawn_memory

        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.steps = 0
        self.score = 0
        self.path = [(self.x, self.y)]
        self.converged = False
        self.diverged = False

    def current_cost(self):
        return self.selected_function.value(self.x, self.y)

    def gradient(self):
        gx, gy = self.selected_function.grad(self.x, self.y)
        gx += self.weight_decay * self.x
        gy += self.weight_decay * self.y
        return gx, gy

    def distance_to_min(self):
        mx, my = self.selected_function.minimum()
        return math.hypot(self.x - mx, self.y - my)

    def take_step(self):
        if self.converged or self.diverged:
            return

        gx, gy = self.gradient()
        self.vx = self.momentum * self.vx - self.learning_rate * gx
        self.vy = self.momentum * self.vy - self.learning_rate * gy
        self.x += self.vx
        self.y += self.vy
        self.steps += 1

        self.path.append((self.x, self.y))
        if len(self.path) > TRAIL_MAX:
            self.path.pop(0)

        cost = self.current_cost()
        grad_mag = math.hypot(*self.gradient())
        dist = self.distance_to_min()

        if abs(self.x) > 25 or abs(self.y) > 25 or abs(cost) > 500:
            self.diverged = True
            self.message = "Diverged. The update step is too aggressive for this function."
            return

        if dist < 0.14 and grad_mag < 0.08:
            self.converged = True
            self.score = max(0, int(2200 - self.steps * 18 - abs(cost) * 120))
            if self.best_score is None or self.score > self.best_score:
                self.best_score = self.score
            self.message = "Converged. The agent settled near the selected function minimum."
            return

        if self.steps > 320:
            self.message = "Still running. Adjust learning rate, momentum, or decay to improve convergence."
        else:
            self.message = "Optimization in progress."

    def update(self):
        if self.state == STATE_SIM and self.auto_run and not (self.converged or self.diverged):
            now = pygame.time.get_ticks()
            if now - self.last_auto >= self.auto_delay_ms:
                self.take_step()
                self.last_auto = now

    def handle_keydown(self, key):
        if self.state == STATE_MENU:
            self.handle_menu_keydown(key)
        else:
            self.handle_sim_keydown(key)

    def handle_menu_keydown(self, key):
        if key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit()
        elif key == pygame.K_UP:
            self.menu_index = (self.menu_index - 1) % len(FUNCTIONS)
        elif key == pygame.K_DOWN:
            self.menu_index = (self.menu_index + 1) % len(FUNCTIONS)
        elif key == pygame.K_RETURN:
            self.choose_function()

    def handle_sim_keydown(self, key):
        if key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit()
        elif key == pygame.K_TAB:
            self.state = STATE_MENU
            self.auto_run = False
            self.message = "Returned to menu. Select a function to start another round."
        elif key == pygame.K_SPACE:
            self.take_step()
        elif key == pygame.K_a:
            self.auto_run = not self.auto_run
        elif key == pygame.K_r:
            self.reset(new_spawn=True)
        elif key == pygame.K_n:
            self.reset(new_spawn=False)
        elif key == pygame.K_UP:
            self.learning_rate = clamp(self.learning_rate + 0.01, 0.01, 2.00)
        elif key == pygame.K_DOWN:
            self.learning_rate = clamp(self.learning_rate - 0.01, 0.01, 2.00)
        elif key == pygame.K_RIGHT:
            self.momentum = clamp(self.momentum + 0.05, 0.0, 0.98)
        elif key == pygame.K_LEFT:
            self.momentum = clamp(self.momentum - 0.05, 0.0, 0.98)
        elif key == pygame.K_w:
            self.weight_decay = clamp(self.weight_decay + 0.005, 0.0, 0.30)
        elif key == pygame.K_s:
            self.weight_decay = clamp(self.weight_decay - 0.005, 0.0, 0.30)
        elif key == pygame.K_LEFTBRACKET:
            self.auto_delay_ms = int(clamp(self.auto_delay_ms - 10, 20, 500))
        elif key == pygame.K_RIGHTBRACKET:
            self.auto_delay_ms = int(clamp(self.auto_delay_ms + 10, 20, 500))

    def draw(self, target):
        target.fill(BG)
        if self.state == STATE_MENU:
            self.draw_menu(target)
        else:
            self.draw_simulation(target)

    def draw_menu(self, target):
        pygame.draw.rect(target, PANEL, MENU_RECT, border_radius=18)
        pygame.draw.rect(target, BORDER, MENU_RECT, 2, border_radius=18)

        title = TITLE.render("Function Convergence Lab", True, YELLOW)
        target.blit(title, (MENU_RECT.left + 28, MENU_RECT.top + 26))

        subtitle = FONT.render("Pick a target function, then tune gradient descent to converge on it.", True, MUTED)
        target.blit(subtitle, (MENU_RECT.left + 28, MENU_RECT.top + 72))

        list_x = MENU_RECT.left + 30
        list_y = MENU_RECT.top + 130
        list_w = 420
        detail_x = MENU_RECT.left + 490
        detail_y = list_y

        for i, func in enumerate(FUNCTIONS):
            item_rect = pygame.Rect(list_x, list_y + i * 88, list_w, 72)
            selected = i == self.menu_index
            fill = PANEL_2 if selected else (18, 24, 36)
            border = ACCENT if selected else (55, 68, 92)
            pygame.draw.rect(target, fill, item_rect, border_radius=12)
            pygame.draw.rect(target, border, item_rect, 2, border_radius=12)

            name_color = WHITE if selected else TEXT
            target.blit(H1.render(func.name, True, name_color), (item_rect.x + 16, item_rect.y + 10))
            target.blit(SMALL.render(func.formula, True, CYAN if selected else MUTED), (item_rect.x + 16, item_rect.y + 42))

        selected = FUNCTIONS[self.menu_index]
        detail_rect = pygame.Rect(detail_x, detail_y, 620, 470)
        pygame.draw.rect(target, PANEL_2, detail_rect, border_radius=14)
        pygame.draw.rect(target, BORDER, detail_rect, 2, border_radius=14)

        y = detail_rect.top + 20
        x = detail_rect.left + 20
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

        y += 22
        target.blit(FONT.render(f"Suggested learning rate: {selected.suggested_lr():.2f}", True, WHITE), (x, y))
        y += 36
        target.blit(FONT.render(f"Known minimum near: ({selected.minimum()[0]:.2f}, {selected.minimum()[1]:.2f})", True, WHITE), (x, y))

        footer = pygame.Rect(detail_x, detail_y + 500, 620, 100)
        pygame.draw.rect(target, (18, 24, 36), footer, border_radius=12)
        pygame.draw.rect(target, BORDER, footer, 2, border_radius=12)
        target.blit(FONT.render("Controls", True, YELLOW), (footer.x + 18, footer.y + 14))
        target.blit(FONT.render("UP/DOWN to choose a function", True, MUTED), (footer.x + 18, footer.y + 46))
        target.blit(FONT.render("ENTER to open the 2D gradient descent lab", True, MUTED), (footer.x + 320, footer.y + 46))

    def draw_simulation(self, target):
        self.heatmap.draw(target)
        self.draw_grid(target)
        pygame.draw.rect(target, WHITE, PLOT_RECT, 2, border_radius=6)
        self.draw_path(target)
        self.draw_markers(target)
        self.draw_side_panel(target)
        self.draw_plot_title(target)

    def draw_grid(self, target):
        for i in range(13):
            t = i / 12
            x = int(PLOT_RECT.left + t * PLOT_RECT.width)
            y = int(PLOT_RECT.top + t * PLOT_RECT.height)
            pygame.draw.line(target, GRID, (x, PLOT_RECT.top), (x, PLOT_RECT.bottom), 1)
            pygame.draw.line(target, GRID, (PLOT_RECT.left, y), (PLOT_RECT.right, y), 1)

        x1, y1 = world_to_screen(0, WORLD_MIN)
        x2, y2 = world_to_screen(0, WORLD_MAX)
        pygame.draw.line(target, (96, 106, 126), (x1, y1), (x2, y2), 2)
        x3, y3 = world_to_screen(WORLD_MIN, 0)
        x4, y4 = world_to_screen(WORLD_MAX, 0)
        pygame.draw.line(target, (96, 106, 126), (x3, y3), (x4, y4), 2)

    def draw_path(self, target):
        if len(self.path) > 1:
            pts = [world_to_screen(x, y) for x, y in self.path]
            pygame.draw.lines(target, WHITE, False, pts, 2)
            for i, p in enumerate(pts[:-1]):
                if i % 5 == 0:
                    pygame.draw.circle(target, CYAN, p, 2)

    def draw_markers(self, target):
        mx, my = self.selected_function.minimum()
        mpos = world_to_screen(mx, my)
        apos = world_to_screen(self.x, self.y)

        pygame.draw.circle(target, GREEN, mpos, 10)
        pygame.draw.circle(target, WHITE, mpos, 15, 2)

        pygame.draw.circle(target, RED, apos, 11)
        pygame.draw.circle(target, WHITE, apos, 16, 2)

        gx, gy = self.gradient()
        gend = world_to_screen(self.x + gx * 0.45, self.y + gy * 0.45)
        self.draw_arrow(target, apos, gend, ORANGE, 4)

        vend = world_to_screen(self.x + self.vx * 2.0, self.y + self.vy * 2.0)
        self.draw_arrow(target, apos, vend, PURPLE, 3)

    def draw_arrow(self, target, start, end, color, width):
        pygame.draw.line(target, color, start, end, width)
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        mag = math.hypot(dx, dy)
        if mag < 1:
            return
        ux, uy = dx / mag, dy / mag
        left = (end[0] - 12 * ux + 6 * uy, end[1] - 12 * uy - 6 * ux)
        right = (end[0] - 12 * ux - 6 * uy, end[1] - 12 * uy + 6 * ux)
        pygame.draw.polygon(target, color, [end, left, right])

    def draw_plot_title(self, target):
        target.blit(H1.render("2D Gradient Descent View", True, WHITE), (PLOT_RECT.left + 18, PLOT_RECT.top + 12))
        target.blit(SMALL.render("Cooler colors indicate lower objective values", True, MUTED), (PLOT_RECT.left + 18, PLOT_RECT.bottom - 26))

    def draw_side_panel(self, target):
        pygame.draw.rect(target, PANEL, SIDE_RECT, border_radius=18)
        pygame.draw.rect(target, BORDER, SIDE_RECT, 2, border_radius=18)

        x = SIDE_RECT.left + 18
        y = SIDE_RECT.top + 18

        def line(msg, color=TEXT, font=FONT, dy=28):
            nonlocal y
            target.blit(font.render(msg, True, color), (x, y))
            y += dy

        line("Selected Function", YELLOW, H1, 42)
        line(self.selected_function.name, ACCENT)
        line(self.selected_function.formula, CYAN, SMALL, 24)
        y += 10

        for piece in wrap_text(self.selected_function.description, SMALL, SIDE_RECT.width - 36):
            line(piece, MUTED, SMALL, 20)

        y += 12
        line("Optimizer Controls", YELLOW)
        line(f"Learning rate : {self.learning_rate:.3f}")
        line(f"Momentum      : {self.momentum:.2f}")
        line(f"Weight decay  : {self.weight_decay:.3f}")
        line(f"Auto-step ms  : {self.auto_delay_ms}")
        y += 8

        gx, gy = self.gradient()
        status = "Converged" if self.converged else "Diverged" if self.diverged else "Running"
        status_color = GREEN if self.converged else RED if self.diverged else WHITE
        line("Metrics", YELLOW)
        line(f"Steps         : {self.steps}")
        line(f"Current cost  : {self.current_cost():.5f}")
        line(f"|Gradient|    : {math.hypot(gx, gy):.5f}")
        line(f"Distance      : {self.distance_to_min():.5f}")
        line(f"Auto-run      : {'ON' if self.auto_run else 'OFF'}")
        line(f"Status        : {status}", status_color)
        line(f"Round score   : {self.score}")
        line(f"Best score    : {self.best_score if self.best_score is not None else '-'}")
        y += 8

        line("Update Rule", YELLOW)
        line("v = m·v - lr·∇f(x, y)", WHITE, SMALL, 22)
        line("(x, y) = (x, y) + v", WHITE, SMALL, 22)
        if self.weight_decay > 0:
            line("∇f includes decay·(x, y)", WHITE, SMALL, 22)
        y += 10

        for piece in wrap_text(self.message, SMALL, SIDE_RECT.width - 36):
            line(piece, MUTED, SMALL, 20)

        y += 16
        line("Controls", YELLOW)
        controls = [
            "SPACE  single GD step",
            "A      auto-run on/off",
            "R      random restart",
            "N      retry same spawn",
            "UP/DOWN   learning rate",
            "LEFT/RIGHT momentum",
            "W/S       weight decay",
            "[/]       auto-step speed",
            "TAB       back to function menu",
            "ESC       quit",
        ]
        for c in controls:
            line(c, MUTED, SMALL, 22)


def main():
    game = ConvergenceGame()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                game.handle_keydown(event.key)

        game.update()
        game.draw(SCREEN)
        pygame.display.flip()
        CLOCK.tick(60)


if __name__ == "__main__":
    main()
