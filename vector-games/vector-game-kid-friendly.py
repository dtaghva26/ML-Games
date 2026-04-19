import random
import sys
from dataclasses import dataclass

import pygame


# ============================================================
# Vector Treasure Trail
# A simpler, kid-friendly vector game
# ============================================================
# Goal:
#   Pick arrow moves to help the explorer land on the treasure.
#
# Teaches:
#   - vectors are moves
#   - combining moves changes your final position
#   - planning ahead helps
#
# Controls:
#   1 / 2 / 3 / 4   choose a move card
#   R               restart level
#   N               next level
#   ESC             quit
#   Mouse click     choose a move card
# ============================================================

pygame.init()
pygame.display.set_caption("Vector Treasure Trail")

WIDTH, HEIGHT = 1200, 760
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
CLOCK = pygame.time.Clock()
FPS = 60

FONT = pygame.font.SysFont("arial", 24)
SMALL = pygame.font.SysFont("arial", 18)
BIG = pygame.font.SysFont("arial", 34, bold=True)
TITLE = pygame.font.SysFont("arial", 42, bold=True)

SKY = (142, 214, 255)
GROUND = (223, 246, 198)
PANEL = (250, 246, 235)
BORDER = (157, 124, 88)
TEXT = (40, 42, 54)
MUTED = (90, 96, 110)
WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
GRID_LIGHT = (214, 232, 255)
GRID_DARK = (155, 190, 235)
PLAYER = (84, 195, 127)
TARGET = (255, 105, 130)
BLUE = (90, 166, 255)
ORANGE = (255, 169, 76)
PURPLE = (177, 125, 255)
YELLOW = (255, 220, 90)
RED = (233, 110, 110)
GREEN = (100, 220, 145)

GRID_SIZE = 8
CELL = 70
BOARD_X = 430
BOARD_Y = 80
BOARD_W = GRID_SIZE * CELL
BOARD_H = GRID_SIZE * CELL
CARD_W = 160
CARD_H = 86


@dataclass
class MoveCard:
    label: str
    dx: int
    dy: int
    color: tuple


@dataclass
class Level:
    name: str
    tip: str
    start: tuple
    target: tuple
    cards: list
    move_limit: int


class LevelFactory:
    COLORS = [BLUE, ORANGE, PURPLE, GREEN]

    @staticmethod
    def build_levels():
        rng = random.Random()
        levels = []
        for i in range(6):
            levels.append(LevelFactory.make_level(rng, i + 1))
        return levels

    @staticmethod
    def make_level(rng, number):
        start = (0, 0)

        card_pool = [
            (1, 0),
            (2, 0),
            (0, 1),
            (0, 2),
            (1, 1),
            (2, 1),
            (1, 2),
            (-1, 0),
            (0, -1),
        ]

        good = rng.sample(card_pool[:7], 2)
        target = (good[0][0] + good[1][0], good[0][1] + good[1][1])

        while not (2 <= target[0] <= 6 and 2 <= target[1] <= 6):
            good = rng.sample(card_pool[:7], 2)
            target = (good[0][0] + good[1][0], good[0][1] + good[1][1])

        decoys = []
        while len(decoys) < 2:
            candidate = rng.choice(card_pool)
            if candidate not in good and candidate not in decoys:
                decoys.append(candidate)

        all_cards = good + decoys
        rng.shuffle(all_cards)

        cards = []
        for idx, (dx, dy) in enumerate(all_cards):
            label = chr(ord("A") + idx)
            cards.append(MoveCard(label, dx, dy, LevelFactory.COLORS[idx % len(LevelFactory.COLORS)]))

        tip = rng.choice([
            "Try two moves that match the treasure square.",
            "Think: right and up make a new place together.",
            "Plan before you move.",
            "Vectors are like step arrows.",
        ])

        return Level(
            name=f"Level {number}",
            tip=tip,
            start=start,
            target=target,
            cards=cards,
            move_limit=3,
        )


class Game:
    def __init__(self):
        self.levels = LevelFactory.build_levels()
        self.level_index = 0
        self.hover_index = None
        self.reset_level()

    def reset_level(self):
        self.level = self.levels[self.level_index]
        self.player = list(self.level.start)
        self.history = []
        self.message = "Pick arrow cards to reach the treasure."
        self.won = False
        self.lost = False

    def next_level(self):
        self.level_index = (self.level_index + 1) % len(self.levels)
        self.reset_level()

    def apply_card(self, index):
        if self.won or self.lost:
            return
        if not (0 <= index < len(self.level.cards)):
            return

        card = self.level.cards[index]
        self.player[0] += card.dx
        self.player[1] += card.dy
        self.history.append(card)

        if self.player[0] == self.level.target[0] and self.player[1] == self.level.target[1]:
            self.won = True
            self.message = "You found the treasure! Press N for the next level."
            return

        if len(self.history) >= self.level.move_limit:
            self.lost = True
            self.message = "Out of moves. Press R to try again."
            return

        self.message = "Nice move. Keep going!"

    def board_rect(self):
        return pygame.Rect(BOARD_X, BOARD_Y, BOARD_W, BOARD_H)

    def card_rects(self):
        rects = []
        start_x = 430
        y = 655
        gap = 18
        for i in range(4):
            rects.append(pygame.Rect(start_x + i * (CARD_W + gap), y, CARD_W, CARD_H))
        return rects

    def grid_to_screen(self, gx, gy):
        x = BOARD_X + gx * CELL + CELL // 2
        y = BOARD_Y + BOARD_H - (gy * CELL + CELL // 2)
        return x, y

    def draw(self):
        SCREEN.fill(SKY)
        pygame.draw.rect(SCREEN, GROUND, (0, HEIGHT - 170, WIDTH, 170))
        self.draw_clouds()
        self.draw_left_panel()
        self.draw_board()
        self.draw_cards()
        self.draw_message_bar()

    def draw_clouds(self):
        for cx, cy, r in [(120, 80, 24), (155, 92, 18), (185, 78, 22), (990, 72, 24), (1030, 85, 18), (1060, 72, 22)]:
            pygame.draw.circle(SCREEN, WHITE, (cx, cy), r)

    def draw_left_panel(self):
        panel = pygame.Rect(30, 30, 360, 700)
        pygame.draw.rect(SCREEN, PANEL, panel, border_radius=24)
        pygame.draw.rect(SCREEN, BORDER, panel, 3, border_radius=24)

        x = panel.x + 20
        y = panel.y + 18

        def line(text, color=TEXT, font=FONT, dy=30):
            nonlocal y
            img = font.render(text, True, color)
            SCREEN.blit(img, (x, y))
            y += dy

        line("Vector Treasure Trail", BORDER, BIG, 44)
        line(self.level.name, BLUE, FONT, 34)
        line(f"Level {self.level_index + 1} of {len(self.levels)}", MUTED, SMALL, 26)
        y += 10

        line("Your mission", BORDER, FONT, 32)
        for txt in [
            "Use move cards to land on the treasure square.",
            "Each card is a vector move.",
            "Two or three moves can combine into a new place.",
        ]:
            for wrapped in wrap_text(txt, 30):
                line(wrapped, TEXT, SMALL, 24)
        y += 10

        line("Treasure", BORDER, FONT, 32)
        line(f"Target square: ({self.level.target[0]}, {self.level.target[1]})", RED, FONT, 30)
        line(f"Your square: ({self.player[0]}, {self.player[1]})", GREEN, FONT, 30)
        line(f"Moves used: {len(self.history)} / {self.level.move_limit}", TEXT, FONT, 30)
        y += 10

        line("Tip", BORDER, FONT, 32)
        for wrapped in wrap_text(self.level.tip, 30):
            line(wrapped, TEXT, SMALL, 24)
        y += 10

        line("Controls", BORDER, FONT, 32)
        for txt in [
            "1 2 3 4  = use cards",
            "Mouse    = click cards",
            "R        = restart",
            "N        = next level",
            "ESC      = quit",
        ]:
            line(txt, MUTED, SMALL, 24)

        y += 12
        line("Move trail", BORDER, FONT, 32)
        if not self.history:
            line("No moves yet.", MUTED, SMALL, 24)
        else:
            for card in self.history[-6:]:
                line(f"{card.label}: ({card.dx}, {card.dy})", TEXT, SMALL, 24)

    def draw_board(self):
        board = self.board_rect()
        pygame.draw.rect(SCREEN, PANEL, board.inflate(30, 30), border_radius=26)
        pygame.draw.rect(SCREEN, BORDER, board.inflate(30, 30), 3, border_radius=26)

        for gx in range(GRID_SIZE + 1):
            x = BOARD_X + gx * CELL
            pygame.draw.line(SCREEN, GRID_DARK, (x, BOARD_Y), (x, BOARD_Y + BOARD_H), 2)
        for gy in range(GRID_SIZE + 1):
            y = BOARD_Y + gy * CELL
            pygame.draw.line(SCREEN, GRID_DARK, (BOARD_X, y), (BOARD_X + BOARD_W, y), 2)

        for gx in range(GRID_SIZE):
            for gy in range(GRID_SIZE):
                rect = pygame.Rect(BOARD_X + gx * CELL, BOARD_Y + (GRID_SIZE - 1 - gy) * CELL, CELL, CELL)
                fill = GRID_LIGHT if (gx + gy) % 2 == 0 else WHITE
                pygame.draw.rect(SCREEN, fill, rect)

        for gx in range(GRID_SIZE):
            num = SMALL.render(str(gx), True, MUTED)
            SCREEN.blit(num, (BOARD_X + gx * CELL + CELL // 2 - num.get_width() // 2, BOARD_Y + BOARD_H + 8))
        for gy in range(GRID_SIZE):
            num = SMALL.render(str(gy), True, MUTED)
            sy = BOARD_Y + BOARD_H - (gy * CELL + CELL // 2) - num.get_height() // 2
            SCREEN.blit(num, (BOARD_X - 22, sy))

        tx, ty = self.grid_to_screen(*self.level.target)
        pygame.draw.circle(SCREEN, TARGET, (tx, ty), 20)
        pygame.draw.circle(SCREEN, WHITE, (tx, ty), 26, 3)
        pygame.draw.line(SCREEN, WHITE, (tx - 28, ty), (tx + 28, ty), 3)
        pygame.draw.line(SCREEN, WHITE, (tx, ty - 28), (tx, ty + 28), 3)

        if self.history:
            current = list(self.level.start)
            for card in self.history:
                nx = current[0] + card.dx
                ny = current[1] + card.dy
                self.draw_arrow_between(current, (nx, ny), card.color)
                current = [nx, ny]

        px, py = self.grid_to_screen(*self.player)
        pygame.draw.circle(SCREEN, PLAYER, (px, py), 18)
        pygame.draw.circle(SCREEN, WHITE, (px, py), 23, 3)
        pygame.draw.circle(SCREEN, WHITE, (px - 4, py - 5), 4)

        title = TITLE.render("Reach the treasure!", True, TEXT)
        SCREEN.blit(title, (BOARD_X, 24))

    def draw_arrow_between(self, start_cell, end_cell, color):
        x1, y1 = self.grid_to_screen(*start_cell)
        x2, y2 = self.grid_to_screen(*end_cell)
        pygame.draw.line(SCREEN, color, (x1, y1), (x2, y2), 6)

        dx = x2 - x1
        dy = y2 - y1
        length = max(1, (dx ** 2 + dy ** 2) ** 0.5)
        ux = dx / length
        uy = dy / length
        px = -uy
        py = ux
        head = 14
        p1 = (x2, y2)
        p2 = (x2 - ux * head + px * head * 0.6, y2 - uy * head + py * head * 0.6)
        p3 = (x2 - ux * head - px * head * 0.6, y2 - uy * head - py * head * 0.6)
        pygame.draw.polygon(SCREEN, color, [p1, p2, p3])

    def draw_cards(self):
        mouse = pygame.mouse.get_pos()
        self.hover_index = None
        for i, (rect, card) in enumerate(zip(self.card_rects(), self.level.cards)):
            hovered = rect.collidepoint(mouse)
            if hovered:
                self.hover_index = i
            fill = brighten(card.color, 25) if hovered else card.color
            pygame.draw.rect(SCREEN, fill, rect, border_radius=20)
            pygame.draw.rect(SCREEN, WHITE, rect, 3, border_radius=20)

            badge = pygame.Rect(rect.x + 12, rect.y + 12, 30, 30)
            pygame.draw.rect(SCREEN, WHITE, badge, border_radius=10)
            num = FONT.render(str(i + 1), True, BLACK)
            SCREEN.blit(num, (badge.centerx - num.get_width() // 2, badge.centery - num.get_height() // 2))

            label = BIG.render(card.label, True, WHITE)
            SCREEN.blit(label, (rect.x + 54, rect.y + 10))
            move = FONT.render(f"({card.dx}, {card.dy})", True, WHITE)
            SCREEN.blit(move, (rect.x + 54, rect.y + 46))

            cx = rect.right - 34
            cy = rect.centery
            pygame.draw.line(SCREEN, WHITE, (cx - 22, cy + 12), (cx + card.dx * 10, cy - card.dy * 10), 4)
            endx = cx + card.dx * 10
            endy = cy - card.dy * 10
            pygame.draw.circle(SCREEN, WHITE, (int(endx), int(endy)), 5)

    def draw_message_bar(self):
        bar = pygame.Rect(430, 30 + BOARD_H + 40, 700, 56)
        pygame.draw.rect(SCREEN, PANEL, bar, border_radius=18)
        pygame.draw.rect(SCREEN, BORDER, bar, 3, border_radius=18)

        color = GREEN if self.won else RED if self.lost else TEXT
        txt = FONT.render(self.message, True, color)
        SCREEN.blit(txt, (bar.x + 18, bar.y + 15))

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()
            elif event.key == pygame.K_r:
                self.reset_level()
            elif event.key == pygame.K_n:
                self.next_level()
            elif pygame.K_1 <= event.key <= pygame.K_4:
                self.apply_card(event.key - pygame.K_1)

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, rect in enumerate(self.card_rects()):
                if rect.collidepoint(event.pos):
                    self.apply_card(i)
                    break


def brighten(color, amount):
    return tuple(min(255, c + amount) for c in color)


def wrap_text(text, max_chars):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        test = word if not current else current + " " + word
        if len(test) <= max_chars:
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
            game.handle_event(event)

        game.draw()
        pygame.display.flip()
        CLOCK.tick(FPS)


if __name__ == "__main__":
    main()
