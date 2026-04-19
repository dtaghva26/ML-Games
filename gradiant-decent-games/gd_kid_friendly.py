import math
import random
import sys
from dataclasses import dataclass

import pygame


# ============================================================
# Treasure Hill Explorer
# ============================================================
# Kid-friendly hill climbing game for ages 8-12.
#
# Goal:
#   Help the explorer climb toward treasure by always checking
#   nearby spots and choosing where to move next.
#
# What it teaches:
#   - Hill climbing picks the best nearby move
#   - A nearby best move is not always the best overall move
#   - You can get stuck on a small hill (local maximum)
#   - Trying a new starting point can help (random restart)
#
# Controls
#   Arrow keys / WASD : choose a move
#   SPACE             : next round after win/stuck
#   R                 : restart current level
#   N                 : random new start on same level
#   1 / 2 / 3         : Easy / Tricky / Maze Hills
#   H                 : show hint
#   ESC               : quit
# ============================================================

pygame.init()
pygame.display.set_caption("Treasure Hill Explorer")

WIDTH, HEIGHT = 1280, 820
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
CLOCK = pygame.time.Clock()

FONT = pygame.font.SysFont("arial", 24)
SMALL = pygame.font.SysFont("arial", 18)
BIG = pygame.font.SysFont("arial", 34, bold=True)
TITLE = pygame.font.SysFont("arial", 42, bold=True)

BG = (135, 206, 235)
PANEL = (247, 243, 229)
PANEL_BORDER = (160, 130, 90)
TEXT = (40, 40, 50)
MUTED = (90, 90, 110)
WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
GREEN = (86, 188, 108)
DARK_GREEN = (40, 120, 60)
LIGHT_GREEN = (173, 223, 137)
YELLOW = (255, 222, 89)
GOLD = (255, 196, 61)
BROWN = (142, 98, 57)
LIGHT_BROWN = (201, 160, 98)
RED = (236, 101, 101)
BLUE = (88, 168, 255)
PURPLE = (170, 120, 255)
ORANGE = (255, 160, 70)
GRID = (255, 255, 255)
SHADOW = (0, 0, 0, 50)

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
class LevelInfo:
    name: str
    description: str
    tip: str


class TerrainFactory:
    @staticmethod
    def easy(size):
        peak_x = random.uniform(2.3, 5.6)
        peak_y = random.uniform(2.0, 5.2)
        grid = []
        for y in range(size):
            row = []
            for x in range(size):
                d2 = (x - peak_x) ** 2 + (y - peak_y) ** 2
                h = 100 - d2 * 7 + random.uniform(-1.5, 1.5)
                row.append(max(1, int(h)))
            grid.append(row)
        return TerrainFactory.normalize(grid)

    @staticmethod
    def tricky(size):
        peak1 = (random.uniform(1.2, 2.8), random.uniform(1.2, 2.8), 82)
        peak2 = (random.uniform(4.6, 6.2), random.uniform(4.2, 6.0), 100)
        grid = []
        for y in range(size):
            row = []
            for x in range(size):
                d1 = (x - peak1[0]) ** 2 + (y - peak1[1]) ** 2
                d2 = (x - peak2[0]) ** 2 + (y - peak2[1]) ** 2
                h1 = peak1[2] - d1 * 10
                h2 = peak2[2] - d2 * 7.5
                waves = math.sin(x * 1.3) * 3 + math.cos(y * 1.1) * 2
                h = max(h1, h2) + waves
                row.append(max(1, int(h)))
            grid.append(row)
        return TerrainFactory.normalize(grid)

    @staticmethod
    def maze(size):
        # Large peak separated by a ridge and shallow basin.
        grid = [[20 for _ in range(size)] for _ in range(size)]
        for y in range(size):
            for x in range(size):
                big_peak = 100 - ((x - 6.0) ** 2 * 8 + (y - 1.5) ** 2 * 10)
                small_peak = 72 - ((x - 1.5) ** 2 * 11 + (y - 5.5) ** 2 * 11)
                valley = -18 if 3 <= x <= 4 else 0
                bridge = 10 if (y == 3 and 2 <= x <= 5) else 0
                h = max(big_peak, small_peak) + valley + bridge
                if x in (3, 4) and y != 3:
                    h -= 12
                grid[y][x] = max(1, int(h))
        return TerrainFactory.normalize(grid)

    @staticmethod
    def normalize(grid):
        flat = [v for row in grid for v in row]
        lo = min(flat)
        hi = max(flat)
        span = max(1, hi - lo)
        out = []
        for row in grid:
            new_row = []
            for v in row:
                scaled = 5 + int((v - lo) / span * 95)
                new_row.append(scaled)
            out.append(new_row)
        return out


LEVELS = {
    1: LevelInfo(
        "Easy Hills",
        "One main mountain. Usually, the best nearby move leads to the treasure.",
        "Try moving to the biggest nearby number.",
    ),
    2: LevelInfo(
        "Tricky Hills",
        "There may be a small hill and a bigger hidden mountain somewhere else.",
        "Getting stuck on a smaller hill is part of the lesson.",
    ),
    3: LevelInfo(
        "Maze Hills",
        "The biggest treasure may need a smart restart from a different place.",
        "If you get stuck, try a new starting point on the same map.",
    ),
}


class Game:
    def __init__(self):
        self.level = 1
        self.hint_timer = 0
        self.message = "Welcome, explorer! Only nearby squares are visible, so explore carefully."
        self.star_particles = []
        self.total_moves = 0
        self.round_moves = 0
        self.best_height = 0
        self.restart_count = 0
        self.show_result_overlay = False
        self.result_title = ""
        self.result_text = []
        self.make_level(self.level)

    def make_level(self, level):
        self.level = level
        if level == 1:
            self.grid = TerrainFactory.easy(GRID_SIZE)
        elif level == 2:
            self.grid = TerrainFactory.tricky(GRID_SIZE)
        else:
            self.grid = TerrainFactory.maze(GRID_SIZE)

        self.global_best = max(max(row) for row in self.grid)
        self.global_best_cells = [
            (x, y)
            for y in range(GRID_SIZE)
            for x in range(GRID_SIZE)
            if self.grid[y][x] == self.global_best
        ]
        self.pick_start(randomize=True)
        self.round_moves = 0
        self.show_result_overlay = False
        self.message = LEVELS[self.level].tip

    def pick_start(self, randomize=True):
        while True:
            x = random.randint(0, GRID_SIZE - 1)
            y = random.randint(0, GRID_SIZE - 1)
            if self.grid[y][x] < self.global_best - 10:
                break
        self.start_pos = (x, y)
        self.player_x, self.player_y = self.start_pos
        self.visited = [(self.player_x, self.player_y)]
        self.best_height = max(self.best_height, self.current_height())

    def restart_same_level(self, new_start=False):
        if new_start:
            self.restart_count += 1
            self.pick_start(randomize=True)
            self.message = "New starting spot! Can this explorer reach a taller treasure?"
        else:
            self.player_x, self.player_y = self.start_pos
            self.visited = [(self.player_x, self.player_y)]
            self.message = "Back to your first spot on this map. Try a different path."
        self.round_moves = 0
        self.show_result_overlay = False

    def current_height(self):
        return self.grid[self.player_y][self.player_x]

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

    def valid_neighbors(self):
        out = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx = self.player_x + dx
            ny = self.player_y + dy
            if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
                out.append((nx, ny, self.grid[ny][nx]))
        return out

    def best_neighbor(self):
        neighbors = self.valid_neighbors()
        if not neighbors:
            return None
        return max(neighbors, key=lambda item: item[2])

    def is_local_max(self):
        current = self.current_height()
        return all(h <= current for _, _, h in self.valid_neighbors())

    def move_player(self, dx, dy):
        if self.show_result_overlay:
            return
        nx = self.player_x + dx
        ny = self.player_y + dy
        if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
            self.message = "Bonk! That move goes off the map."
            return

        self.player_x = nx
        self.player_y = ny
        self.visited.append((nx, ny))
        self.total_moves += 1
        self.round_moves += 1
        self.best_height = max(self.best_height, self.current_height())

        current = self.current_height()
        best = self.best_neighbor()
        if best and best[2] > current:
            self.message = "Nice move! Look around again. Is there an even taller spot nearby?"
        else:
            self.finish_round()

    def finish_round(self):
        current = self.current_height()
        self.show_result_overlay = True
        if current == self.global_best:
            self.result_title = "You found the tallest treasure!"
            self.result_text = [
                f"Peak height: {current}",
                "Amazing! Hill climbing reached the biggest mountain on this map.",
                "Press SPACE for a new map, or try another level.",
            ]
            self.message = "Victory! You reached the tallest treasure hill."
            self.spawn_stars(25)
        else:
            self.result_title = "You got stuck on a smaller hill"
            self.result_text = [
                f"Your hill height: {current}",
                f"Tallest hill height: {self.global_best}",
                "This is called a local maximum: the best nearby spot, but not the best overall.",
                "Press N to try a new starting spot, or SPACE for a new map.",
            ]
            self.message = "That hill looked great nearby, but a taller treasure was somewhere else."

    def spawn_stars(self, count):
        px, py = self.cell_center(self.player_x, self.player_y)
        for _ in range(count):
            self.star_particles.append({
                "x": px,
                "y": py,
                "vx": random.uniform(-3.5, 3.5),
                "vy": random.uniform(-6.0, -1.0),
                "life": random.randint(25, 55),
                "size": random.randint(3, 6),
            })

    def update(self):
        if self.hint_timer > 0:
            self.hint_timer -= 1
        for particle in self.star_particles[:]:
            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]
            particle["vy"] += 0.18
            particle["life"] -= 1
            if particle["life"] <= 0:
                self.star_particles.remove(particle)

    def show_hint(self):
        best = self.best_neighbor()
        if best is None:
            self.message = "No hint right now."
        else:
            bx, by, bh = best
            direction = self.direction_name(bx - self.player_x, by - self.player_y)
            self.message = f"Hint: The tallest nearby spot is {direction} at height {bh}."
        self.hint_timer = 180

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
            self.make_level(int(pygame.key.name(key)))
            return

        if key == pygame.K_h:
            self.show_hint()
            return

        if key == pygame.K_r:
            self.restart_same_level(new_start=False)
            return

        if key == pygame.K_n:
            self.restart_same_level(new_start=True)
            return

        if key == pygame.K_SPACE and self.show_result_overlay:
            self.make_level(self.level)
            return

        if key in DIRS:
            dx, dy = DIRS[key]
            self.move_player(dx, dy)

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

    def draw(self, screen):
        screen.fill(BG)
        self.draw_clouds(screen)
        self.draw_board(screen)
        self.draw_side_panel(screen)
        self.draw_particles(screen)
        if self.show_result_overlay:
            self.draw_overlay(screen)

    def draw_clouds(self, screen):
        for cx, cy, r in [(110, 90, 26), (155, 100, 20), (190, 92, 24), (980, 86, 24), (1020, 96, 18), (1060, 84, 26)]:
            pygame.draw.circle(screen, WHITE, (cx, cy), r)
        pygame.draw.ellipse(screen, (250, 245, 220), (1140, 50, 90, 90))

    def draw_board(self, screen):
        pygame.draw.rect(screen, PANEL, BOARD_RECT, border_radius=18)
        pygame.draw.rect(screen, PANEL_BORDER, BOARD_RECT, 3, border_radius=18)
        screen.blit(TITLE.render("Treasure Hill Explorer", True, BROWN), (BOARD_RECT.left + 22, BOARD_RECT.top - 6))

        visible_cells = {(self.player_x, self.player_y)}
        for nx, ny, _ in self.valid_neighbors():
            visible_cells.add((nx, ny))

        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                rect = self.cell_rect(x, y)
                inner = rect.inflate(-6, -6)

                if (x, y) in visible_cells:
                    value = self.grid[y][x]
                    color = self.cell_color(value)
                    pygame.draw.rect(screen, color, inner, border_radius=16)
                    pygame.draw.rect(screen, WHITE, inner, 2, border_radius=16)

                    if (x, y) in self.global_best_cells and (x, y) != (self.player_x, self.player_y):
                        pygame.draw.circle(screen, GOLD, (rect.right - 20, rect.top + 18), 12)
                        pygame.draw.circle(screen, YELLOW, (rect.right - 20, rect.top + 18), 12, 2)

                    txt = FONT.render(str(value), True, BLACK)
                    screen.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - 12))
                else:
                    pygame.draw.rect(screen, (82, 92, 110), inner, border_radius=16)
                    pygame.draw.rect(screen, (180, 190, 210), inner, 2, border_radius=16)
                    q = BIG.render("?", True, WHITE)
                    screen.blit(q, (rect.centerx - q.get_width() // 2, rect.centery - q.get_height() // 2 - 2))

        for i in range(GRID_SIZE + 1):
            x = BOARD_RECT.left + i * CELL_SIZE
            y = BOARD_RECT.top + i * CELL_SIZE
            pygame.draw.line(screen, GRID, (x, BOARD_RECT.top), (x, BOARD_RECT.bottom), 2)
            pygame.draw.line(screen, GRID, (BOARD_RECT.left, y), (BOARD_RECT.right, y), 2)

        self.draw_path(screen)
        self.draw_player(screen)
        self.draw_neighbor_glow(screen)

    def draw_path(self, screen):
        if len(self.visited) < 2:
            return
        points = [self.cell_center(x, y) for x, y in self.visited]
        pygame.draw.lines(screen, PURPLE, False, points, 6)
        for p in points:
            pygame.draw.circle(screen, WHITE, p, 4)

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

    def draw_neighbor_glow(self, screen):
        current = self.current_height()
        best = self.best_neighbor()
        for nx, ny, h in self.valid_neighbors():
            rect = self.cell_rect(nx, ny).inflate(-16, -16)
            color = GREEN if h > current else RED
            width = 5 if best and (nx, ny) == (best[0], best[1]) else 3
            pygame.draw.rect(screen, color, rect, width, border_radius=14)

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

        info = LEVELS[self.level]
        line("Level", BROWN, BIG, 40)
        line(info.name, BLUE)
        for piece in wrap_text(info.description, SMALL, SIDE_RECT.width - 36):
            line(piece, MUTED, SMALL, 22)
        y += 10

        line("Explorer Stats", BROWN, BIG, 38)
        line(f"Current height: {self.current_height()}")
        line(f"Best height found: {self.best_height}")
        line(f"Moves this round: {self.round_moves}")
        line(f"Total moves: {self.total_moves}")
        line(f"Restarts used: {self.restart_count}")
        y += 8

        line("Nearby Choices", BROWN, BIG, 38)
        current = self.current_height()
        best = self.best_neighbor()
        for nx, ny, h in self.valid_neighbors():
            arrow = self.direction_name(nx - self.player_x, ny - self.player_y)
            tag = "  ⭐ best nearby" if best and (nx, ny) == (best[0], best[1]) else ""
            color = GREEN if h > current else RED
            line(f"{arrow}: {h}{tag}", color, SMALL, 24)
        y += 8

        line("What hill climbing does", BROWN, BIG, 38)
        explain = [
            "1. Look at the 4 nearby spots.",
            "2. Move to the best nearby one.",
            "3. Stop when no nearby spot is higher.",
        ]
        for item in explain:
            line(item, TEXT, SMALL, 24)
        y += 10

        bubble_rect = pygame.Rect(x, y, SIDE_RECT.width - 36, 110)
        pygame.draw.rect(screen, (255, 252, 240), bubble_rect, border_radius=16)
        pygame.draw.rect(screen, LIGHT_BROWN, bubble_rect, 3, border_radius=16)
        bubble_y = y + 12
        for piece in wrap_text(self.message, FONT, bubble_rect.width - 20):
            screen.blit(FONT.render(piece, True, TEXT), (x + 10, bubble_y))
            bubble_y += 28
        y += 126

        line("Controls", BROWN, BIG, 38)
        controls = [
            "Only nearby squares are visible",
            "Arrow keys / WASD: move explorer",
            "H: hint",
            "R: restart same spot",
            "N: new start on same map",
            "1 / 2 / 3: switch level",
            "SPACE: next map after result",
            "ESC: quit",
        ]
        for item in controls:
            line(item, MUTED, SMALL, 24)

    def draw_particles(self, screen):
        for p in self.star_particles:
            x = int(p["x"])
            y = int(p["y"])
            size = p["size"]
            pygame.draw.line(screen, YELLOW, (x - size, y), (x + size, y), 2)
            pygame.draw.line(screen, YELLOW, (x, y - size), (x, y + size), 2)
            pygame.draw.line(screen, YELLOW, (x - size + 1, y - size + 1), (x + size - 1, y + size - 1), 2)
            pygame.draw.line(screen, YELLOW, (x - size + 1, y + size - 1), (x + size - 1, y - size + 1), 2)

    def draw_overlay(self, screen):
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((20, 20, 30, 145))
        screen.blit(overlay, (0, 0))

        box = pygame.Rect(220, 180, 840, 300)
        pygame.draw.rect(screen, (255, 250, 236), box, border_radius=22)
        pygame.draw.rect(screen, PANEL_BORDER, box, 4, border_radius=22)

        title_color = GREEN if self.current_height() == self.global_best else RED
        title = BIG.render(self.result_title, True, title_color)
        screen.blit(title, (box.centerx - title.get_width() // 2, box.top + 28))

        y = box.top + 92
        for line_text in self.result_text:
            for piece in wrap_text(line_text, FONT, box.width - 60):
                surf = FONT.render(piece, True, TEXT)
                screen.blit(surf, (box.left + 30, y))
                y += 32

        footer = SMALL.render("Press SPACE for a new map, N for a new start, or 1 / 2 / 3 to switch levels.", True, MUTED)
        screen.blit(footer, (box.centerx - footer.get_width() // 2, box.bottom - 40))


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
