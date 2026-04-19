import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import random
import pygame


# ============================================================
# Vector Arena - Expandable Pygame Starter
# ============================================================
# Architecture goals:
# - Clean separation of engine, scene, entity, UI, and level data
# - Easy to add new mechanics (projection gates, matrix transforms, etc.)
# - Minimal coupling between gameplay rules and rendering
# - Modern rendering layer with reusable drawing utilities
# ============================================================


# -----------------------------
# Configuration
# -----------------------------
SCREEN_WIDTH = 1440
SCREEN_HEIGHT = 860
FPS = 60
TITLE = "Vector Arena"

PALETTE = {
    "bg_top": (12, 18, 32),
    "bg_bottom": (6, 9, 18),
    "grid_minor": (35, 48, 78),
    "grid_major": (58, 78, 122),
    "axis": (115, 135, 190),
    "text": (236, 242, 255),
    "muted": (156, 171, 205),
    "panel": (17, 24, 40),
    "panel_border": (58, 78, 122),
    "panel_glow": (90, 120, 255),
    "player": (92, 240, 180),
    "player_glow": (92, 240, 180),
    "target": (255, 110, 140),
    "target_glow": (255, 120, 160),
    "accent": (112, 190, 255),
    "accent_2": (176, 132, 255),
    "warning": (255, 166, 92),
    "success": (112, 240, 158),
    "danger": (255, 120, 120),
    "shadow": (4, 6, 14),
}

WORLD_ORIGIN = pygame.Vector2(SCREEN_WIDTH * 0.61, SCREEN_HEIGHT * 0.50)
GRID_SPACING = 40
MAJOR_GRID_EVERY = 4
PLAYER_RADIUS = 14
TARGET_RADIUS = 18
PLAYFIELD_MARGIN = 36
VECTOR_CARD_HEIGHT = 86


# -----------------------------
# Helpers
# -----------------------------
def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return (
        int(lerp(c1[0], c2[0], t)),
        int(lerp(c1[1], c2[1], t)),
        int(lerp(c1[2], c2[2], t)),
    )


def draw_text(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    pos: Tuple[int, int],
    color: Tuple[int, int, int] = (236, 242, 255),
) -> None:
    rendered = font.render(text, True, color)
    surface.blit(rendered, pos)


def draw_text_centered(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    rect: pygame.Rect,
    color: Tuple[int, int, int],
) -> None:
    rendered = font.render(text, True, color)
    text_rect = rendered.get_rect(center=rect.center)
    surface.blit(rendered, text_rect)


def world_to_screen(v: pygame.Vector2) -> pygame.Vector2:
    return pygame.Vector2(WORLD_ORIGIN.x + v.x, WORLD_ORIGIN.y - v.y)


def rounded_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fill: Tuple[int, int, int],
    border: Tuple[int, int, int],
    radius: int = 24,
    shadow_offset: Tuple[int, int] = (0, 12),
) -> None:
    shadow_rect = rect.move(shadow_offset)
    shadow_surf = pygame.Surface((shadow_rect.width + 40, shadow_rect.height + 40), pygame.SRCALPHA)
    pygame.draw.rect(
        shadow_surf,
        (*PALETTE["shadow"], 110),
        pygame.Rect(20, 20, shadow_rect.width, shadow_rect.height),
        border_radius=radius,
    )
    shadow_surf = pygame.transform.smoothscale(shadow_surf, shadow_surf.get_size())
    surface.blit(shadow_surf, (shadow_rect.x - 20, shadow_rect.y - 20))
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, border, rect, 2, border_radius=radius)


def draw_vertical_gradient(surface: pygame.Surface, top: Tuple[int, int, int], bottom: Tuple[int, int, int]) -> None:
    width, height = surface.get_size()
    for y in range(height):
        t = y / max(1, height - 1)
        pygame.draw.line(surface, lerp_color(top, bottom, t), (0, y), (width, y))


def draw_glow_circle(
    surface: pygame.Surface,
    center: Tuple[int, int],
    radius: int,
    color: Tuple[int, int, int],
    alpha: int = 110,
    layers: int = 4,
) -> None:
    glow_size = radius * (2 + layers)
    glow = pygame.Surface((glow_size * 2, glow_size * 2), pygame.SRCALPHA)
    glow_center = (glow.get_width() // 2, glow.get_height() // 2)
    for i in range(layers, 0, -1):
        r = radius + i * 10
        a = max(10, alpha // (i + 1))
        pygame.draw.circle(glow, (*color, a), glow_center, r)
    surface.blit(glow, (center[0] - glow_center[0], center[1] - glow_center[1]), special_flags=pygame.BLEND_ALPHA_SDL2)


def draw_arrow(
    surface: pygame.Surface,
    start: pygame.Vector2,
    end: pygame.Vector2,
    color: Tuple[int, int, int],
    width: int = 4,
    head_size: int = 12,
    glow: bool = False,
) -> None:
    if glow:
        glow_surf = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        pygame.draw.line(glow_surf, (*color, 80), start, end, width + 8)
        surface.blit(glow_surf, (0, 0))
    pygame.draw.line(surface, color, start, end, width)
    direction = end - start
    if direction.length_squared() == 0:
        return
    direction = direction.normalize()
    perp = pygame.Vector2(-direction.y, direction.x)
    p1 = end
    p2 = end - direction * head_size + perp * (head_size * 0.62)
    p3 = end - direction * head_size - perp * (head_size * 0.62)
    pygame.draw.polygon(surface, color, [p1, p2, p3])


def wrap_text(text: str, max_chars: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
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


# -----------------------------
# Data Models
# -----------------------------
@dataclass
class MoveVector:
    label: str
    value: pygame.Vector2
    color: Tuple[int, int, int] = PALETTE["accent"]


@dataclass
class LevelObjective:
    description: str
    completion_check: Callable[["LevelState"], bool]


@dataclass
class LevelData:
    name: str
    intro_text: str
    player_start: pygame.Vector2
    target: pygame.Vector2
    move_vectors: List[MoveVector]
    objective: LevelObjective
    allowed_moves: Optional[int] = None
    show_resultant: bool = True
    metadata: Dict = field(default_factory=dict)


@dataclass
class LevelState:
    level: LevelData
    player_pos: pygame.Vector2
    move_history: List[MoveVector] = field(default_factory=list)
    completed: bool = False
    failed: bool = False

    def reset(self) -> None:
        self.player_pos = self.level.player_start.copy()
        self.move_history.clear()
        self.completed = False
        self.failed = False

    def apply_move(self, move_vector: MoveVector) -> None:
        if self.completed or self.failed:
            return
        self.player_pos += move_vector.value
        self.move_history.append(move_vector)
        if self.level.allowed_moves is not None and len(self.move_history) > self.level.allowed_moves:
            self.failed = True
        self.completed = self.level.objective.completion_check(self)

    @property
    def resultant(self) -> pygame.Vector2:
        total = pygame.Vector2(0, 0)
        for mv in self.move_history:
            total += mv.value
        return total


# -----------------------------
# Entities
# -----------------------------
class Player:
    def __init__(self, position: pygame.Vector2):
        self.position = position
        self.radius = PLAYER_RADIUS
        self.color = PALETTE["player"]

    def sync(self, level_state: LevelState) -> None:
        self.position = level_state.player_pos.copy()

    def draw(self, surface: pygame.Surface) -> None:
        screen_pos = world_to_screen(self.position)
        center = (int(screen_pos.x), int(screen_pos.y))
        draw_glow_circle(surface, center, self.radius + 2, PALETTE["player_glow"], alpha=120, layers=4)
        pygame.draw.circle(surface, (255, 255, 255), center, self.radius + 3)
        pygame.draw.circle(surface, self.color, center, self.radius)
        pygame.draw.circle(surface, (220, 255, 240), (center[0] - 4, center[1] - 4), 4)


class Target:
    def __init__(self, position: pygame.Vector2):
        self.position = position
        self.radius = TARGET_RADIUS
        self.color = PALETTE["target"]

    def draw(self, surface: pygame.Surface) -> None:
        screen_pos = world_to_screen(self.position)
        center = (int(screen_pos.x), int(screen_pos.y))
        draw_glow_circle(surface, center, self.radius + 2, PALETTE["target_glow"], alpha=100, layers=4)
        pygame.draw.circle(surface, self.color, center, self.radius, 2)
        pygame.draw.circle(surface, self.color, center, self.radius // 2, 2)
        pygame.draw.line(surface, self.color, (center[0] - self.radius - 8, center[1]), (center[0] + self.radius + 8, center[1]), 2)
        pygame.draw.line(surface, self.color, (center[0], center[1] - self.radius - 8), (center[0], center[1] + self.radius + 8), 2)


# -----------------------------
# Level Logic
# -----------------------------
def objective_reach_target(threshold: float = 10.0) -> LevelObjective:
    def check(state: LevelState) -> bool:
        return state.player_pos.distance_to(state.level.target) <= threshold

    return LevelObjective(
        description="Use vectors to land exactly on the target position.",
        completion_check=check,
    )

class LevelFactory:
    COLORS = [
        PALETTE["accent"],
        PALETTE["warning"],
        PALETTE["accent_2"],
        PALETTE["success"],
        PALETTE["danger"],
    ]

    LEVEL_SPECS = [
        {
            "name": "Level 1 · Vector Addition",
            "intro": "Combine vectors to reach the target. This first level is always solvable in 2 moves, but you get 3.",
            "concept": "vector_addition",
            "required_moves": 2,
            "allowed_moves": 3,
            "vector_count": 4,
        },
        {
            "name": "Level 2 · Multiple Paths",
            "intro": "The target is still solvable in 2 moves, but the vector set changes every run.",
            "concept": "resultant_vector",
            "required_moves": 2,
            "allowed_moves": 3,
            "vector_count": 5,
        },
        {
            "name": "Level 3 · Three-Step Composition",
            "intro": "Now the target is built from 3 vectors. Think in components.",
            "concept": "vector_composition",
            "required_moves": 3,
            "allowed_moves": 4,
            "vector_count": 6,
        },
        {
            "name": "Level 4 · Longer Resultants",
            "intro": "This target requires 4 moves. Plan before committing.",
            "concept": "planning",
            "required_moves": 4,
            "allowed_moves": 5,
            "vector_count": 7,
        },
    ]

    @classmethod
    def build_levels(cls, seed: Optional[int] = None) -> List[LevelData]:
        rng = random.Random(seed)
        return [cls._build_level_from_spec(spec, rng, i) for i, spec in enumerate(cls.LEVEL_SPECS)]

    @classmethod
    def _build_level_from_spec(
        cls,
        spec: Dict,
        rng: random.Random,
        level_index: int,
    ) -> LevelData:
        required_moves = spec["required_moves"]
        allowed_moves = spec["allowed_moves"]
        vector_count = max(spec["vector_count"], required_moves + 1)

        solution_vectors = cls._generate_solution_vectors(required_moves, rng, level_index)
        target = sum(solution_vectors, pygame.Vector2(0, 0))

        decoy_count = vector_count - required_moves
        decoy_vectors = cls._generate_decoy_vectors(
            target=target,
            existing=solution_vectors,
            count=decoy_count,
            rng=rng,
            allowed_moves=allowed_moves,
        )

        all_vectors = solution_vectors + decoy_vectors
        rng.shuffle(all_vectors)

        move_vectors = [
            MoveVector(
                label=chr(ord("A") + i),
                value=vec,
                color=cls.COLORS[i % len(cls.COLORS)],
            )
            for i, vec in enumerate(all_vectors)
        ]

        return LevelData(
            name=spec["name"],
            intro_text=spec["intro"],
            player_start=pygame.Vector2(0, 0),
            target=target,
            move_vectors=move_vectors,
            objective=objective_reach_target(),
            allowed_moves=allowed_moves,
            metadata={
                "concept": spec["concept"],
                "required_moves": required_moves,
                "solution_vectors": [tuple(map(int, v)) for v in solution_vectors],
            },
        )

    @classmethod
    def _generate_solution_vectors(
        cls,
        required_moves: int,
        rng: random.Random,
        level_index: int,
    ) -> List[pygame.Vector2]:
        """
        Generate a hidden exact solution with the desired number of moves.
        We keep vectors grid-aligned and sized to fit the current playfield.
        """
        step_choices = [40, 80, 120]
        max_attempts = 500

        for _ in range(max_attempts):
            vectors: List[pygame.Vector2] = []

            for _move in range(required_moves):
                x = rng.choice(step_choices) * rng.choice([-1, 1])
                y = rng.choice(step_choices) * rng.choice([-1, 1])

                # Avoid zero vectors and keep some variety.
                if rng.random() < 0.35:
                    x = 0
                if rng.random() < 0.35:
                    y = 0
                if x == 0 and y == 0:
                    x = rng.choice(step_choices)

                vectors.append(pygame.Vector2(x, y))

            target = sum(vectors, pygame.Vector2(0, 0))

            # Avoid tiny or oversized targets.
            if target.length() < 80:
                continue
            if abs(target.x) > 320 or abs(target.y) > 240:
                continue

            # Prefer nontrivial targets.
            if len({(int(v.x), int(v.y)) for v in vectors}) < max(2, required_moves - 1):
                continue

            return vectors

        # Safe fallback
        fallback = [
            pygame.Vector2(80, 0),
            pygame.Vector2(0, 80),
            pygame.Vector2(40, 40),
            pygame.Vector2(-40, 80),
            pygame.Vector2(120, -40),
        ]
        return fallback[:required_moves]

    @classmethod
    def _generate_decoy_vectors(
        cls,
        target: pygame.Vector2,
        existing: List[pygame.Vector2],
        count: int,
        rng: random.Random,
        allowed_moves: int,
    ) -> List[pygame.Vector2]:
        """
        Add vectors that look plausible but are not identical to the hidden solution vectors.
        This does NOT mathematically guarantee there is only one valid solution length,
        but it works well for a prototype and keeps the generator simple.
        """
        decoys: List[pygame.Vector2] = []
        existing_set = {(int(v.x), int(v.y)) for v in existing}
        step_choices = [40, 80, 120]

        attempts = 0
        while len(decoys) < count and attempts < 1000:
            attempts += 1

            x = rng.choice(step_choices) * rng.choice([-1, 1])
            y = rng.choice(step_choices) * rng.choice([-1, 1])

            if rng.random() < 0.4:
                x = 0
            if rng.random() < 0.4:
                y = 0
            if x == 0 and y == 0:
                continue

            candidate = pygame.Vector2(x, y)
            key = (int(candidate.x), int(candidate.y))

            if key in existing_set:
                continue
            if key in {(int(v.x), int(v.y)) for v in decoys}:
                continue

            # Avoid adding the exact target as a one-move shortcut.
            if candidate == target:
                continue

            # Avoid obvious “complete the puzzle instantly” reverse complements.
            if any(candidate == target - v for v in existing):
                continue

            decoys.append(candidate)

        # If we somehow fail to fill, add a few simple safe vectors.
        fallback_pool = [
            pygame.Vector2(40, 0),
            pygame.Vector2(0, 40),
            pygame.Vector2(-40, 0),
            pygame.Vector2(0, -40),
            pygame.Vector2(80, 40),
            pygame.Vector2(-80, 40),
        ]
        for vec in fallback_pool:
            if len(decoys) >= count:
                break
            key = (int(vec.x), int(vec.y))
            if key not in existing_set and key not in {(int(v.x), int(v.y)) for v in decoys} and vec != target:
                decoys.append(vec)

        return decoys[:count]


# -----------------------------
# UI Components
# -----------------------------
class VectorButton:
    def __init__(self, rect: pygame.Rect, move_vector: MoveVector, index: int):
        self.rect = rect
        self.move_vector = move_vector
        self.index = index
        self.hovered = False

    def update(self, mouse_pos: Tuple[int, int]) -> None:
        self.hovered = self.rect.collidepoint(mouse_pos)

    def draw(self, surface: pygame.Surface, fonts: Dict[str, pygame.font.Font]) -> None:
        fill = lerp_color(PALETTE["panel"], self.move_vector.color, 0.18 if self.hovered else 0.10)
        border = self.move_vector.color if self.hovered else lerp_color(self.move_vector.color, (255, 255, 255), 0.25)
        rounded_panel(surface, self.rect, fill, border, radius=20, shadow_offset=(0, 10))

        badge_rect = pygame.Rect(self.rect.x + 14, self.rect.y + 14, 36, 28)
        pygame.draw.rect(surface, self.move_vector.color, badge_rect, border_radius=10)
        draw_text_centered(surface, str(self.index + 1), fonts["small"], badge_rect, (10, 14, 22))

        label_pos = (self.rect.x + 62, self.rect.y + 12)
        draw_text(surface, self.move_vector.label, fonts["body"], label_pos, PALETTE["text"])
        coord_text = f"({int(self.move_vector.value.x)}, {int(self.move_vector.value.y)})"
        draw_text(surface, coord_text, fonts["small"], (self.rect.x + 62, self.rect.y + 42), PALETTE["muted"])

        preview_start = pygame.Vector2(self.rect.right - 72, self.rect.centery)
        preview_end = preview_start + pygame.Vector2(clamp(self.move_vector.value.x, -32, 32), -clamp(self.move_vector.value.y, -22, 22))
        draw_arrow(surface, preview_start, preview_end, self.move_vector.color, width=3, head_size=10, glow=self.hovered)

    def is_clicked(self, mouse_pos: Tuple[int, int]) -> bool:
        return self.rect.collidepoint(mouse_pos)


class HUD:
    def __init__(self, fonts: Dict[str, pygame.font.Font]):
        self.fonts = fonts

    def draw(self, surface: pygame.Surface, level_state: LevelState, level_index: int, level_count: int) -> None:
        panel_rect = pygame.Rect(24, 24, 392, SCREEN_HEIGHT - 48)
        rounded_panel(surface, panel_rect, PALETTE["panel"], PALETTE["panel_border"], radius=28)

        x = panel_rect.x + 22
        y = panel_rect.y + 20

        draw_text(surface, "VECTOR ARENA", self.fonts["eyebrow"], (x, y), PALETTE["accent"])
        y += 26
        draw_text(surface, level_state.level.name, self.fonts["title"], (x, y), PALETTE["text"])
        y += 42

        pill_rect = pygame.Rect(x, y, 108, 28)
        pygame.draw.rect(surface, lerp_color(PALETTE["accent"], PALETTE["panel"], 0.72), pill_rect, border_radius=14)
        draw_text_centered(surface, f"{level_index + 1} / {level_count}", self.fonts["small"], pill_rect, PALETTE["text"])
        y += 44

        draw_text(surface, "Concept", self.fonts["small_bold"], (x, y), PALETTE["muted"])
        y += 24
        for line in wrap_text(level_state.level.intro_text, 40):
            draw_text(surface, line, self.fonts["small"], (x, y), PALETTE["text"])
            y += 24

        y += 12
        draw_text(surface, "Objective", self.fonts["small_bold"], (x, y), PALETTE["muted"])
        y += 24
        for line in wrap_text(level_state.level.objective.description, 40):
            draw_text(surface, line, self.fonts["small"], (x, y), PALETTE["text"])
            y += 24

        y += 14
        stat_height = 92
        stat_width = 164
        stats = [
            (pygame.Rect(x, y, stat_width, stat_height), "Position", f"({int(level_state.player_pos.x)}, {int(level_state.player_pos.y)})"),
            (pygame.Rect(x + stat_width + 16, y, stat_width, stat_height), "Resultant", f"({int(level_state.resultant.x)}, {int(level_state.resultant.y)})"),
        ]
        for rect, label, value in stats:
            pygame.draw.rect(surface, lerp_color(PALETTE["panel"], PALETTE["panel_border"], 0.18), rect, border_radius=20)
            pygame.draw.rect(surface, PALETTE["panel_border"], rect, 1, border_radius=20)
            draw_text(surface, label, self.fonts["small"], (rect.x + 14, rect.y + 14), PALETTE["muted"])
            draw_text(surface, value, self.fonts["body"], (rect.x + 14, rect.y + 44), PALETTE["text"])
        y += stat_height + 18

        if level_state.level.allowed_moves is not None:
            meter_rect = pygame.Rect(x, y, panel_rect.width - 44, 20)
            pygame.draw.rect(surface, (32, 40, 62), meter_rect, border_radius=10)
            progress = clamp(len(level_state.move_history) / max(1, level_state.level.allowed_moves), 0, 1)
            fill_width = int(meter_rect.width * progress)
            if fill_width > 0:
                pygame.draw.rect(surface, PALETTE["accent"], pygame.Rect(meter_rect.x, meter_rect.y, fill_width, meter_rect.height), border_radius=10)
            draw_text(surface, f"Moves {len(level_state.move_history)} / {level_state.level.allowed_moves}", self.fonts["small"], (x, y + 28), PALETTE["text"])
            y += 68

        draw_text(surface, "Controls", self.fonts["small_bold"], (x, y), PALETTE["muted"])
        y += 28
        controls = [
            "1-9  Apply vector",
            "R    Reset level",
            "N    Next level",
            "ESC  Quit",
        ]
        for line in controls:
            draw_text(surface, line, self.fonts["small"], (x, y), PALETTE["text"])
            y += 24

        y += 18
        if level_state.completed:
            self._draw_status_badge(surface, pygame.Rect(x, y, 184, 42), "Level complete", PALETTE["success"])
        elif level_state.failed:
            self._draw_status_badge(surface, pygame.Rect(x, y, 228, 42), "Move limit exceeded", PALETTE["danger"])

    def _draw_status_badge(self, surface: pygame.Surface, rect: pygame.Rect, text: str, color: Tuple[int, int, int]) -> None:
        pygame.draw.rect(surface, lerp_color(color, PALETTE["panel"], 0.7), rect, border_radius=16)
        pygame.draw.rect(surface, color, rect, 2, border_radius=16)
        draw_text_centered(surface, text, self.fonts["small_bold"], rect, color)


# -----------------------------
# Scene System
# -----------------------------
class Scene:
    def handle_event(self, event: pygame.event.Event) -> None:
        raise NotImplementedError

    def update(self, dt: float) -> None:
        raise NotImplementedError

    def draw(self, surface: pygame.Surface) -> None:
        raise NotImplementedError


class GameplayScene(Scene):
    def __init__(self, game: "Game"):
        self.game = game
        self.levels = LevelFactory.build_levels()
        self.level_index = 0
        self.level_state = self._make_level_state(self.levels[self.level_index])
        self.player = Player(self.level_state.player_pos.copy())
        self.target = Target(self.level_state.level.target)
        self.hud = HUD(game.fonts)
        self.vector_buttons: List[VectorButton] = []
        self.background = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        draw_vertical_gradient(self.background, PALETTE["bg_top"], PALETTE["bg_bottom"])
        self._rebuild_buttons()

    def _make_level_state(self, level: LevelData) -> LevelState:
        return LevelState(level=level, player_pos=level.player_start.copy())

    def _load_level(self, index: int) -> None:
        self.level_index = index % len(self.levels)
        self.level_state = self._make_level_state(self.levels[self.level_index])
        self.player.sync(self.level_state)
        self.target = Target(self.level_state.level.target)
        self._rebuild_buttons()

    def _rebuild_buttons(self) -> None:
        self.vector_buttons.clear()
        cards_per_row = 4
        start_x = 454
        width = 220
        gap = 18
        start_y = SCREEN_HEIGHT - VECTOR_CARD_HEIGHT - 28
        for i, mv in enumerate(self.level_state.level.move_vectors):
            row = i // cards_per_row
            col = i % cards_per_row
            rect = pygame.Rect(start_x + col * (width + gap), start_y - row * (VECTOR_CARD_HEIGHT + 14), width, VECTOR_CARD_HEIGHT)
            self.vector_buttons.append(VectorButton(rect, mv, i))

    def _apply_vector_by_index(self, index: int) -> None:
        if 0 <= index < len(self.level_state.level.move_vectors):
            self.level_state.apply_move(self.level_state.level.move_vectors[index])
            self.player.sync(self.level_state)

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.game.running = False
            elif event.key == pygame.K_r:
                self.level_state.reset()
                self.player.sync(self.level_state)
            elif event.key == pygame.K_n:
                self._load_level(self.level_index + 1)
            elif pygame.K_1 <= event.key <= pygame.K_9:
                self._apply_vector_by_index(event.key - pygame.K_1)

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for button in self.vector_buttons:
                if button.is_clicked(event.pos):
                    self._apply_vector_by_index(button.index)
                    break

    def update(self, dt: float) -> None:
        mouse_pos = pygame.mouse.get_pos()
        for button in self.vector_buttons:
            button.update(mouse_pos)

    def draw(self, surface: pygame.Surface) -> None:
        surface.blit(self.background, (0, 0))
        self._draw_playfield_frame(surface)
        self._draw_grid(surface)
        self._draw_axes(surface)
        self._draw_spawn_marker(surface)
        self._draw_path(surface)
        self.target.draw(surface)
        self.player.draw(surface)
        self._draw_target_label(surface)
        self._draw_top_bar(surface)
        self.hud.draw(surface, self.level_state, self.level_index, len(self.levels))
        for button in self.vector_buttons:
            button.draw(surface, self.game.fonts)

    def _draw_playfield_frame(self, surface: pygame.Surface) -> None:
        rect = pygame.Rect(438, 24, SCREEN_WIDTH - 462, SCREEN_HEIGHT - 48)
        rounded_panel(surface, rect, (10, 15, 28), (42, 58, 96), radius=30)
        inner = rect.inflate(-18, -18)
        pygame.draw.rect(surface, (14, 20, 36), inner, border_radius=24)
        pygame.draw.rect(surface, (28, 38, 64), inner, 1, border_radius=24)

    def _draw_grid(self, surface: pygame.Surface) -> None:
        left = 456
        right = SCREEN_WIDTH - 42
        top = 42
        bottom = SCREEN_HEIGHT - 42
        for x in range(left, right, GRID_SPACING):
            index = (x - left) // GRID_SPACING
            color = PALETTE["grid_major"] if index % MAJOR_GRID_EVERY == 0 else PALETTE["grid_minor"]
            width = 2 if index % MAJOR_GRID_EVERY == 0 else 1
            pygame.draw.line(surface, color, (x, top), (x, bottom), width)
        for y in range(top, bottom, GRID_SPACING):
            index = (y - top) // GRID_SPACING
            color = PALETTE["grid_major"] if index % MAJOR_GRID_EVERY == 0 else PALETTE["grid_minor"]
            width = 2 if index % MAJOR_GRID_EVERY == 0 else 1
            pygame.draw.line(surface, color, (left, y), (right, y), width)

    def _draw_axes(self, surface: pygame.Surface) -> None:
        axis_color = PALETTE["axis"]
        pygame.draw.line(surface, axis_color, (456, WORLD_ORIGIN.y), (SCREEN_WIDTH - 42, WORLD_ORIGIN.y), 2)
        pygame.draw.line(surface, axis_color, (WORLD_ORIGIN.x, 42), (WORLD_ORIGIN.x, SCREEN_HEIGHT - 42), 2)
        draw_text(surface, "x", self.game.fonts["small_bold"], (SCREEN_WIDTH - 62, int(WORLD_ORIGIN.y + 10)), PALETTE["muted"])
        draw_text(surface, "y", self.game.fonts["small_bold"], (int(WORLD_ORIGIN.x + 10), 56), PALETTE["muted"])

    def _draw_spawn_marker(self, surface: pygame.Surface) -> None:
        start = world_to_screen(self.level_state.level.player_start)
        center = (int(start.x), int(start.y))
        pygame.draw.circle(surface, (255, 255, 255), center, 8, 1)
        draw_text(surface, "Origin", self.game.fonts["small"], (center[0] + 14, center[1] + 10), PALETTE["muted"])

    def _draw_path(self, surface: pygame.Surface) -> None:
        current = self.level_state.level.player_start.copy()
        for mv in self.level_state.move_history:
            next_pos = current + mv.value
            draw_arrow(
                surface,
                world_to_screen(current),
                world_to_screen(next_pos),
                mv.color,
                width=5,
                head_size=14,
                glow=True,
            )
            current = next_pos

        if self.level_state.level.show_resultant and self.level_state.move_history:
            draw_arrow(
                surface,
                world_to_screen(self.level_state.level.player_start),
                world_to_screen(self.level_state.level.player_start + self.level_state.resultant),
                PALETTE["accent"],
                width=3,
                head_size=14,
                glow=True,
            )

    def _draw_target_label(self, surface: pygame.Surface) -> None:
        pos = world_to_screen(self.target.position)
        pill = pygame.Rect(int(pos.x + 16), int(pos.y - 18), 166, 34)
        pygame.draw.rect(surface, (18, 24, 42), pill, border_radius=14)
        pygame.draw.rect(surface, PALETTE["target"], pill, 1, border_radius=14)
        draw_text(surface, f"Target ({int(self.target.position.x)}, {int(self.target.position.y)})", self.game.fonts["small"], (pill.x + 10, pill.y + 8), PALETTE["text"])

    def _draw_top_bar(self, surface: pygame.Surface) -> None:
        bar = pygame.Rect(458, 34, SCREEN_WIDTH - 500, 54)
        pygame.draw.rect(surface, (16, 22, 40), bar, border_radius=18)
        pygame.draw.rect(surface, (42, 58, 96), bar, 1, border_radius=18)
        draw_text(surface, "Modern linear algebra puzzle prototype", self.game.fonts["small"], (bar.x + 18, bar.y + 16), PALETTE["muted"])


# -----------------------------
# Core Game
# -----------------------------
class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption(TITLE)
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.running = True
        self.fonts = {
            "eyebrow": pygame.font.SysFont("segoeui", 16, bold=True),
            "title": pygame.font.SysFont("segoeui", 30, bold=True),
            "body": pygame.font.SysFont("segoeui", 23, bold=False),
            "small_bold": pygame.font.SysFont("segoeui", 18, bold=True),
            "small": pygame.font.SysFont("segoeui", 18),
        }
        self.scene: Scene = GameplayScene(self)

    def run(self) -> None:
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                else:
                    self.scene.handle_event(event)

            self.scene.update(dt)
            self.scene.draw(self.screen)
            pygame.display.flip()

        pygame.quit()


if __name__ == "__main__":
    Game().run()
