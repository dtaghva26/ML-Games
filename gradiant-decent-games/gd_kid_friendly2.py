import math
import random
import sys
from dataclasses import dataclass

import pygame


# ============================================================
# Treasure Trail: Explore or Climb?
# ============================================================
# Kid-friendly Pygame game for teaching exploration vs exploitation.
#
# Idea:
#   - Exploit: move to the best nearby square.
#   - Explore: use a limited special move to try something different.
#
# Controls
#   Arrow keys / WASD : move normally
#   Q                : auto-pick the best nearby move (exploit)
#   E                : explore move (random nearby move), limited uses
#   H                : hint
#   R                : restart same map and same start
#   N                : same map, new starting spot
#   1 / 2 / 3        : Easy / Tricky / Big Treasure
#   SPACE            : next map after result
#   ESC              : quit
# ============================================================

pygame.init()
pygame.display.set_caption("Treasure Trail: Explore or Climb?")

WIDTH, HEIGHT = 1280, 820
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
CLOCK = pygame.time.Clock()

FONT = pygame.font.SysFont("arial", 24)
SMALL = pygame.font.SysFont("arial", 18)
BIG = pygame.font.SysFont("arial", 34, bold=True)
TITLE = pygame.font.SysFont("arial", 42, bold=True)

BG = (136, 206, 235)
PANEL = (248, 244, 229)
PANEL_BORDER = (156, 126, 88)
TEXT = (38, 40, 50)
MUTED = (94, 96, 112)
WHITE = (255, 255, 255)
BLACK = (22, 22, 22)
GREEN = (90, 190, 108)
DARK_GREEN = (46, 122, 66)
LIGHT_GREEN = (179, 226, 142)
RED = (235, 105, 105)
BLUE = (88, 168, 255)
PURPLE = (170, 120, 255)
ORANGE = (255, 162, 72)
YELLOW = (255, 224, 96)
GOLD = (255, 196, 60)
BROWN = (140, 98, 60)
LIGHT_BROWN = (205, 164, 102)
GRID = (255, 255, 255)
FOG = (82, 92, 110)

BOARD_RECT = pygame.Rect(30, 30, 760, 760)
SIDE_RECT = pygame.Rect(820, 30, 430, 760)
CELL_SIZE = 95
GRID_SIZE = 8

DIRS = {
    pygame.K_UP: (0, -1),
    pygame.K_w: (0, -1),
    pygame.K_DOWN: (0, 1),
    pygame.K_s: (0, 1),
    pygame.K_LEFT: (-1, 0),
    pygame.K_a: (-1, 0),
    pygame.K_RIGHT: (1, 0),
    pygame.K_d: (1, 0),
}


@dataclass
class ModeInfo:
    name: str
    description: str
    tip: str
    explore_uses: int


MODES = {
    1: ModeInfo(
        "Easy Adventure",
        "A friendly map. Usually the biggest nearby step is a good idea.",
        "Try Q to auto-climb or use the arrow keys to move yourself.",
        2,
    ),
    2: ModeInfo(
        "Tricky Choice",
        "There may be a small nearby hill and a bigger hidden treasure elsewhere.",
        "Use explore wisely. A risky move can reveal a better path.",
        3,
    ),
    3: ModeInfo(
        "Big Hidden Treasure",
        "The best treasure is far away. Playing too safely may miss it.",
        "Exploring at the right time can beat always climbing.",
        4,
    ),
}


class TerrainFactory:
    @staticmethod
    def easy(size):
        peak_x = random.uniform(2.2, 5.5)
        peak_y = random.uniform(2.0, 5.3)
        grid = []
        for y in range(size):
            row = []
            for x in range(size):
                d2 = (x - peak_x) ** 2 + (y - peak_y) ** 2
                h = 100 - d2 * 7 + random.uniform(-1.2, 1.2)
                row.append(max(1, int(h)))
            grid.append(row)
        return TerrainFactory.normalize(grid)

    @staticmethod
    def tricky(size):
        small_peak = (random.uniform(1.2, 2.4), random.uniform(4.2, 5.8), 76)
        big_peak = (random.uniform(5.0, 6.2), random.uniform(1.2, 2.5), 100)
        grid = []
        for y in range(size):
            row = []
            for x in range(size):
                d1 = (x - small_peak[0]) ** 2 + (y - small_peak[1]) ** 2
                d2 = (x - big_peak[0]) ** 2 + (y - big_peak[1]) ** 2
                h1 = small_peak[2] - d1 * 10
                h2 = big_peak[2] - d2 * 8
                waves = math.sin(x * 1.4) * 2 + math.cos(y * 1.1) * 2
                row.append(max(1, int(max(h1, h2) + waves)))
            grid.append(row)
        return TerrainFactory.normalize(grid)

    @staticmethod
    def big_hidden(size):
        grid = [[20 for _ in range(size)] for _ in range(size)]
        for y in range(size):
            for x in range(size):
                local_peak = 75 - ((x - 1.8) ** 2 * 11 + (y - 5.6) ** 2 * 11)
                global_peak = 100 - ((x - 6.1) ** 2 * 8 + (y - 1.7) ** 2 * 9)
                ridge = -12 if 3 <= x <= 4 and y != 3 else 0
                path = 8 if (y == 3 and 2 <= x <= 5) else 0
                row_val = max(local_peak, global_peak) + ridge + path + math.sin(y * 0.8) * 1.5
                grid[y][x] = max(1, int(row_val))
        return TerrainFactory.normalize(grid)

    @staticmethod
    def normalize(grid):
        vals = [v for row in grid for v in row]
        lo, hi = min(vals), max(vals)
        span = max(1, hi - lo)
        out = []
        for row in grid:
            out.append([5 + int((v - lo) / span * 95) for v in row])
        return out


class Game:
    def __init__(self):
        self.mode = 1
        self.total_moves = 0
        self.total_explores = 0
        self.best_height_seen = 0
        self.message = "Welcome! Sometimes the best nearby step is not the best long-term plan."
        self.stars = []
        self.show_result_overlay = False
        self.result_title = ""
        self.result_lines = []
        self.make_mode(self.mode)

    def make_mode(self, mode):
        self.mode = mode
        if mode == 1:
            self.grid = TerrainFactory.easy(GRID_SIZE)
        elif mode == 2:
            self.grid = TerrainFactory.tricky(GRID_SIZE)
        else:
            self.grid = TerrainFactory.big_hidden(GRID_SIZE)

        self.global_best = max(max(row) for row in self.grid)
        self.global_best_cells = [
            (x, y)
            for y in range(GRID_SIZE)
            for x in range(GRID_SIZE)
            if self.grid[y][x] == self.global_best
        ]
        self.restart_count = 0
        self.explore_left = MODES[self.mode].explore_uses
        self.round_moves = 0
        self.exploit_moves = 0
        self.explore_moves = 0
        self.show_result_overlay = False
        self.pick_start()
        self.message = MODES[self.mode].tip

    def pick_start(self):
        while True:
            x = random.randint(0, GRID_SIZE - 1)
            y = random.randint(0, GRID_SIZE - 1)
            if self.grid[y][x] < self.global_best - 12:
                break
        self.start_pos = (x, y)
        self.player_x, self.player_y = self.start_pos
        self.visited = [(self.player_x, self.player_y)]
        self.best_height_seen = max(self.best_height_seen, self.current_height())

    def restart(self, new_start=False):
        if new_start:
            self.restart_count += 1
            self.pick_start()
            self.message = "New starting spot! See if exploring or climbing works better from here."
        else:
            self.player_x, self.player_y = self.start_pos
            self.visited = [(self.player_x, self.player_y)]
            self.message = "Back to your starting spot. Want to try a safer plan or a riskier one?"
        self.explore_left = MODES[self.mode].explore_uses
        self.round_moves = 0
        self.exploit_moves = 0
        self.explore_moves = 0
        self.show_result_overlay = False

    def current_height(self):
        return self.grid[self.player_y][self.player_x]

    def cell_rect(self, x, y):
        return pygame.Rect(
            BOARD_RECT.left + x * CELL_SIZE,
            BOARD_RECT.top + y * CELL_SIZE,
            CELL_SIZE,
            CELL_SIZE,
        )

    def cell_center(self, x, y):
        rect = self.cell_rect(x, y)
        return rect.centerx, rect.centery

    def cell_color(self, value):
        t = value / 100.0
        if t < 0.25:
            return (194, 160, 104)
        if t < 0.45:
            return (156, 198, 106)
        if t < 0.65:
            return (110, 184, 96)
        if t < 0.85:
            return (72, 153, 83)
        return (250, 214, 90)

    def visible_cells(self):
        cells = {(self.player_x, self.player_y)}
        for nx, ny, _ in self.neighbors():
            cells.add((nx, ny))
        return cells

    def neighbors(self):
        out = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx = self.player_x + dx
            ny = self.player_y + dy
            if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
                out.append((nx, ny, self.grid[ny][nx]))
        return out

    def best_neighbor(self):
        ns = self.neighbors()
        if not ns:
            return None
        return max(ns, key=lambda item: item[2])

    def is_local_max(self):
        cur = self.current_height()
        return all(h <= cur for _, _, h in self.neighbors())

    def move_to(self, nx, ny, move_type="normal"):
        if self.show_result_overlay:
            return
        self.player_x = nx
        self.player_y = ny
        self.visited.append((nx, ny))
        self.total_moves += 1
        self.round_moves += 1
        self.best_height_seen = max(self.best_height_seen, self.current_height())

        if move_type == "exploit":
            self.exploit_moves += 1
        elif move_type == "explore":
            self.explore_moves += 1
            self.total_explores += 1

        cur = self.current_height()
        best = self.best_neighbor()
        if best and best[2] > cur:
            if move_type == "explore":
                self.message = "You explored! Now check if this new area has a better path."
            elif move_type == "exploit":
                self.message = "You climbed to the best nearby square. Nice exploiting!"
            else:
                self.message = "Good move! Now choose between climbing safely or exploring."
        else:
            self.finish_round()

    def manual_move(self, dx, dy):
        nx, ny = self.player_x + dx, self.player_y + dy
        if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
            self.message = "Oops! That move goes off the map."
            return
        self.move_to(nx, ny, move_type="normal")

    def exploit_move(self):
        if self.show_result_overlay:
            return
        best = self.best_neighbor()
        if best is None:
            return
        self.move_to(best[0], best[1], move_type="exploit")

    def explore_move(self):
        if self.show_result_overlay:
            return
        if self.explore_left <= 0:
            self.message = "No explore energy left this round."
            return
        ns = self.neighbors()
        if not ns:
            return

        cur = self.current_height()
        non_best = [n for n in ns if n != self.best_neighbor()]
        lower_or_side = [n for n in ns if n[2] <= cur]

        if lower_or_side:
            choice = random.choice(lower_or_side)
        elif non_best:
            choice = random.choice(non_best)
        else:
            choice = random.choice(ns)

        self.explore_left -= 1
        self.move_to(choice[0], choice[1], move_type="explore")

    def finish_round(self):
        self.show_result_overlay = True
        cur = self.current_height()
        if cur == self.global_best:
            self.result_title = "You found the tallest treasure!"
            if self.explore_moves > 0:
                self.result_lines = [
                    f"Treasure height: {cur}",
                    f"You used {self.explore_moves} explore move(s) and {self.exploit_moves} exploit move(s).",
                    "Great balance! Exploring helped you find a strong path.",
                    "Press SPACE for a new map.",
                ]
            else:
                self.result_lines = [
                    f"Treasure height: {cur}",
                    "Excellent! This time, safe climbing was enough to win.",
                    "On harder maps, exploring may matter more.",
                    "Press SPACE for a new map.",
                ]
            self.message = "Victory! You reached the tallest treasure."
            self.spawn_stars(28)
        else:
            self.result_title = "You found a hill, but not the tallest one"
            if self.explore_moves == 0:
                self.result_lines = [
                    f"Your hill height: {cur}",
                    f"Tallest hill height: {self.global_best}",
                    "You mostly played safely and climbed nearby good steps.",
                    "Try exploring next time to search for a hidden bigger treasure.",
                ]
            else:
                self.result_lines = [
                    f"Your hill height: {cur}",
                    f"Tallest hill height: {self.global_best}",
                    "You explored, but not enough to find the biggest hill this time.",
                    "Try a different moment to explore or a new starting place.",
                ]
            self.message = "Sometimes a safe choice misses the biggest reward."

    def spawn_stars(self, count):
        px, py = self.cell_center(self.player_x, self.player_y)
        for _ in range(count):
            self.stars.append({
                "x": px,
                "y": py,
                "vx": random.uniform(-3.5, 3.5),
                "vy": random.uniform(-6.0, -1.0),
                "life": random.randint(25, 55),
                "size": random.randint(3, 6),
            })

    def update(self):
        for s in self.stars[:]:
            s["x"] += s["vx"]
            s["y"] += s["vy"]
            s["vy"] += 0.18
            s["life"] -= 1
            if s["life"] <= 0:
                self.stars.remove(s)

    def hint(self):
        best = self.best_neighbor()
        if best is None:
            self.message = "No hint right now."
            return
        direction = self.direction_name(best[0] - self.player_x, best[1] - self.player_y)
        cur = self.current_height()
        if best[2] > cur:
            self.message = f"Hint: The best nearby climb is {direction} at height {best[2]}."
        else:
            self.message = "Hint: No nearby square is higher. A new start or exploring earlier may help."

    def direction_name(self, dx, dy):
        if dx == 1:
            return "RIGHT"
        if dx == -1:
            return "LEFT"
        if dy == 1:
            return "DOWN"
        return "UP"

    def handle_key(self, key):
        if key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit()

        if key in (pygame.K_1, pygame.K_2, pygame.K_3):
            self.make_mode(int(pygame.key.name(key)))
            return
        if key == pygame.K_h:
            self.hint()
            return
        if key == pygame.K_r:
            self.restart(new_start=False)
            return
        if key == pygame.K_n:
            self.restart(new_start=True)
            return
        if key == pygame.K_q:
            self.exploit_move()
            return
        if key == pygame.K_e:
            self.explore_move()
            return
        if key == pygame.K_SPACE and self.show_result_overlay:
            self.make_mode(self.mode)
            return
        if key in DIRS:
            dx, dy = DIRS[key]
            self.manual_move(dx, dy)

    def draw(self, screen):
        screen.fill(BG)
        self.draw_clouds(screen)
        self.draw_board(screen)
        self.draw_side_panel(screen)
        self.draw_stars(screen)
        if self.show_result_overlay:
            self.draw_overlay(screen)

    def draw_clouds(self, screen):
        for cx, cy, r in [(110, 90, 26), (155, 100, 20), (190, 92, 24), (980, 86, 24), (1020, 96, 18), (1060, 84, 26)]:
            pygame.draw.circle(screen, WHITE, (cx, cy), r)
        pygame.draw.ellipse(screen, (250, 245, 220), (1140, 50, 90, 90))

    def draw_board(self, screen):
        pygame.draw.rect(screen, PANEL, BOARD_RECT, border_radius=18)
        pygame.draw.rect(screen, PANEL_BORDER, BOARD_RECT, 3, border_radius=18)
        screen.blit(TITLE.render("Treasure Trail: Explore or Climb?", True, BROWN), (BOARD_RECT.left + 18, BOARD_RECT.top - 6))

        visible = self.visible_cells()
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                rect = self.cell_rect(x, y)
                inner = rect.inflate(-6, -6)
                if (x, y) in visible:
                    val = self.grid[y][x]
                    pygame.draw.rect(screen, self.cell_color(val), inner, border_radius=16)
                    pygame.draw.rect(screen, WHITE, inner, 2, border_radius=16)
                    txt = FONT.render(str(val), True, BLACK)
                    screen.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - 12))
                else:
                    pygame.draw.rect(screen, FOG, inner, border_radius=16)
                    pygame.draw.rect(screen, (185, 194, 210), inner, 2, border_radius=16)
                    q = BIG.render("?", True, WHITE)
                    screen.blit(q, (rect.centerx - q.get_width() // 2, rect.centery - q.get_height() // 2 - 2))

        for i in range(GRID_SIZE + 1):
            x = BOARD_RECT.left + i * CELL_SIZE
            y = BOARD_RECT.top + i * CELL_SIZE
            pygame.draw.line(screen, GRID, (x, BOARD_RECT.top), (x, BOARD_RECT.bottom), 2)
            pygame.draw.line(screen, GRID, (BOARD_RECT.left, y), (BOARD_RECT.right, y), 2)

        self.draw_path(screen)
        self.draw_neighbor_glow(screen)
        self.draw_player(screen)

    def draw_path(self, screen):
        if len(self.visited) < 2:
            return
        points = [self.cell_center(x, y) for x, y in self.visited]
        pygame.draw.lines(screen, PURPLE, False, points, 6)
        for p in points:
            pygame.draw.circle(screen, WHITE, p, 4)

    def draw_neighbor_glow(self, screen):
        cur = self.current_height()
        best = self.best_neighbor()
        for nx, ny, h in self.neighbors():
            rect = self.cell_rect(nx, ny).inflate(-16, -16)
            if best and (nx, ny) == (best[0], best[1]):
                pygame.draw.rect(screen, GREEN, rect, 5, border_radius=14)
            elif h <= cur:
                pygame.draw.rect(screen, ORANGE, rect, 3, border_radius=14)
            else:
                pygame.draw.rect(screen, BLUE, rect, 3, border_radius=14)

    def draw_player(self, screen):
        cx, cy = self.cell_center(self.player_x, self.player_y)
        pygame.draw.circle(screen, ORANGE, (cx, cy - 10), 20)
        pygame.draw.rect(screen, BLUE, (cx - 16, cy + 6, 32, 28), border_radius=8)
        pygame.draw.line(screen, BLACK, (cx - 7, cy - 14), (cx - 2, cy - 14), 2)
        pygame.draw.line(screen, BLACK, (cx + 2, cy - 14), (cx + 7, cy - 14), 2)
        pygame.draw.arc(screen, BLACK, (cx - 9, cy - 8, 18, 12), math.radians(15), math.radians(165), 2)
        pygame.draw.line(screen, BLACK, (cx - 8, cy + 34), (cx - 12, cy + 48), 3)
        pygame.draw.line(screen, BLACK, (cx + 8, cy + 34), (cx + 12, cy + 48), 3)
        pygame.draw.line(screen, BLACK, (cx - 16, cy + 16), (cx - 28, cy + 10), 3)
        pygame.draw.line(screen, BLACK, (cx + 16, cy + 16), (cx + 28, cy + 10), 3)
        pygame.draw.circle(screen, WHITE, (cx, cy - 10), 24, 3)

    def draw_side_panel(self, screen):
        pygame.draw.rect(screen, PANEL, SIDE_RECT, border_radius=18)
        pygame.draw.rect(screen, PANEL_BORDER, SIDE_RECT, 3, border_radius=18)

        x = SIDE_RECT.left + 18
        y = SIDE_RECT.top + 18

        def line(text, color=TEXT, font=FONT, dy=30):
            nonlocal y
            surf = font.render(text, True, color)
            screen.blit(surf, (x, y))
            y += dy

        info = MODES[self.mode]
        line("Mode", BROWN, BIG, 40)
        line(info.name, BLUE)
        for part in wrap_text(info.description, SMALL, SIDE_RECT.width - 36):
            line(part, MUTED, SMALL, 22)
        y += 10

        line("Your mission", BROWN, BIG, 38)
        explain = [
            "Climb = pick the best nearby square.",
            "Explore = try a risky nearby square.",
            "Can you balance both to find the tallest treasure?",
        ]
        for item in explain:
            line(item, TEXT, SMALL, 24)
        y += 10

        line("Explorer Stats", BROWN, BIG, 38)
        line(f"Current height: {self.current_height()}")
        line(f"Best height seen: {self.best_height_seen}")
        line(f"Moves this round: {self.round_moves}")
        line(f"Climb moves: {self.exploit_moves}")
        line(f"Explore moves: {self.explore_moves}")
        line(f"Explore energy: {'⚡' * self.explore_left if self.explore_left > 0 else 'none'}")
        y += 8

        line("Nearby squares", BROWN, BIG, 38)
        cur = self.current_height()
        best = self.best_neighbor()
        for nx, ny, h in self.neighbors():
            direction = self.direction_name(nx - self.player_x, ny - self.player_y)
            tag = "  ⭐ best climb" if best and (nx, ny) == (best[0], best[1]) else ""
            color = GREEN if h > cur else ORANGE
            line(f"{direction}: {h}{tag}", color, SMALL, 24)
        y += 10

        bubble = pygame.Rect(x, y, SIDE_RECT.width - 36, 120)
        pygame.draw.rect(screen, (255, 252, 240), bubble, border_radius=16)
        pygame.draw.rect(screen, LIGHT_BROWN, bubble, 3, border_radius=16)
        by = y + 12
        for part in wrap_text(self.message, FONT, bubble.width - 18):
            screen.blit(FONT.render(part, True, TEXT), (x + 9, by))
            by += 28
        y += 136

        line("Controls", BROWN, BIG, 38)
        controls = [
            "Arrow keys / WASD: move yourself",
            "Q: auto-climb best nearby square",
            "E: explore random nearby square",
            "H: hint",
            "R: restart same start",
            "N: new start on same map",
            "1 / 2 / 3: switch mode",
            "SPACE: next map after result",
            "ESC: quit",
        ]
        for item in controls:
            line(item, MUTED, SMALL, 24)

    def draw_stars(self, screen):
        for s in self.stars:
            x = int(s["x"])
            y = int(s["y"])
            size = s["size"]
            pygame.draw.line(screen, YELLOW, (x - size, y), (x + size, y), 2)
            pygame.draw.line(screen, YELLOW, (x, y - size), (x, y + size), 2)
            pygame.draw.line(screen, YELLOW, (x - size + 1, y - size + 1), (x + size - 1, y + size - 1), 2)
            pygame.draw.line(screen, YELLOW, (x - size + 1, y + size - 1), (x + size - 1, y - size + 1), 2)

    def draw_overlay(self, screen):
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((20, 20, 30, 145))
        screen.blit(overlay, (0, 0))

        box = pygame.Rect(210, 170, 860, 320)
        pygame.draw.rect(screen, (255, 250, 236), box, border_radius=22)
        pygame.draw.rect(screen, PANEL_BORDER, box, 4, border_radius=22)

        title_color = GREEN if self.current_height() == self.global_best else RED
        title = BIG.render(self.result_title, True, title_color)
        screen.blit(title, (box.centerx - title.get_width() // 2, box.top + 28))

        y = box.top + 96
        for line_text in self.result_lines:
            for part in wrap_text(line_text, FONT, box.width - 60):
                surf = FONT.render(part, True, TEXT)
                screen.blit(surf, (box.left + 30, y))
                y += 32

        footer = SMALL.render("Press SPACE for a new map, N for a new start, or 1 / 2 / 3 to switch mode.", True, MUTED)
        screen.blit(footer, (box.centerx - footer.get_width() // 2, box.bottom - 42))


def wrap_text(text, font, width):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        test = word if not current else current + " " + word
        if font.size(test)[0] <= width:
            current = test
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
            elif event.type == pygame.KEYDOWN:
                game.handle_key(event.key)

        game.update()
        game.draw(SCREEN)
        pygame.display.flip()
        CLOCK.tick(60)


if __name__ == "__main__":
    main()
