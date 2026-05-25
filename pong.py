"""
pong.py

Install:
    pip install stable-baselines3 gymnasium pygame numpy

Run:
    python pong.py
"""

import argparse
from collections import deque
import os
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")


# =========================================================
# Constants
# =========================================================

WIDTH = 1000
HEIGHT = 600
FPS = 60

TOP_PANEL_H = 155
BOTTOM_PANEL_H = 112
COURT_Y = TOP_PANEL_H

WINDOW_W = WIDTH
WINDOW_H = TOP_PANEL_H + HEIGHT + BOTTOM_PANEL_H

BG = (8, 10, 14)
COURT_BG = (4, 6, 10)
FG = (245, 247, 250)
SOFT = (168, 176, 190)

APPLE_GREEN = (52, 199, 89)
APPLE_RED = (255, 69, 58)
APPLE_BLUE = (10, 132, 255)
BALL_YELLOW = (255, 214, 10)

LEFT_PADDLE_COLOR = APPLE_RED
RIGHT_PADDLE_COLOR = APPLE_BLUE

BORDER = 6

BALL_RADIUS = 9
PADDLE_W = 12
PADDLE_H = 76
PADDLE_MARGIN = 36
PADDLE_SPEED = 6

BALL_SPEED_X = 8.2

LEFT_X = PADDLE_MARGIN
RIGHT_X = WIDTH - PADDLE_MARGIN - PADDLE_W

CENTER_Y = HEIGHT / 2

BLACK_HOLE_X = WIDTH / 2
BLACK_HOLE_Y = CENTER_Y
BLACK_HOLE_CORE_RADIUS = 190.0
BLACK_HOLE_FIELD_RADIUS = 650.0
BLACK_HOLE_BACKGROUND_STRENGTH = 0.010
BLACK_HOLE_STRENGTH = 0.52
BLACK_HOLE_MAX_ACCEL = 0.30

MIN_PADDLE_CENTER = BORDER + PADDLE_H / 2
MAX_PADDLE_CENTER = HEIGHT - BORDER - PADDLE_H / 2

STABLE_VY_LIMIT = 0.50
STABLE_Y_LIMIT = 18.0
STABLE_PADDLE_LIMIT = 30.0
STABLE_FRAMES_REQUIRED = 60

RELATIVE_STABLE_WINDOW = 90
RELATIVE_STABLE_MIN_FUTURE = 180

# PPO training settings
PPO_LEARNING_RATE = 3e-4

# Write the training budgets here when making learning-curve plots.
# You can use k/M notation: "250k,500k,1m".
DEFAULT_LEARNING_CURVE_STEPS = "250k,500k,1m"

BALL_HISTORY_LEN = 2  # past frames to include in observation


# =========================================================
# Difficulty cases
# =========================================================

@dataclass(frozen=True)
class Difficulty:
    name: str
    initial_vy_max: float
    max_deflect_vy: float
    ball_speed_x: float
    black_hole_strength_mult: float


DIFFICULTIES = {
    # Low: slow ball and weak black-hole pull
    "low": Difficulty(
        "low",
        initial_vy_max=1.2,
        max_deflect_vy=3.2,
        ball_speed_x=6.6,
        black_hole_strength_mult=0.35,
    ),

    # Medium: normal speed and medium black-hole pull
    "medium": Difficulty(
        "medium",
        initial_vy_max=2.8,
        max_deflect_vy=5.8,
        ball_speed_x=8.2,
        black_hole_strength_mult=0.85,
    ),

    # High: faster ball and stronger black-hole pull
    "high": Difficulty(
        "high",
        initial_vy_max=4.8,
        max_deflect_vy=8.5,
        ball_speed_x=9.8,
        black_hole_strength_mult=1.35,
    ),
}


# =========================================================
# Helper functions
# =========================================================

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def normalize_center_y(y: float) -> float:
    return (y - CENTER_Y) / (HEIGHT / 2)


def normalized_offset_y(ball_y: float) -> float:
    """
    +1 = ball is high.
     0 = ball is centered.
    -1 = ball is low.
    """
    top_y = BORDER + BALL_RADIUS
    bottom_y = HEIGHT - BORDER - BALL_RADIUS
    middle_y = (top_y + bottom_y) / 2
    half_span = (bottom_y - top_y) / 2
    return clamp((middle_y - ball_y) / half_span, -1.0, 1.0)


def apply_black_hole_curve(
    cx: float,
    cy: float,
    vx: float,
    vy: float,
    black_hole_x: float = BLACK_HOLE_X,
    black_hole_y: float = BLACK_HOLE_Y,
    strength_mult: float = 1.0,
) -> Tuple[float, float]:
    dx = black_hole_x - cx
    dy = black_hole_y - cy
    distance_sq = dx * dx + dy * dy

    if distance_sq <= 1e-6:
        return vx, vy

    distance = float(np.sqrt(distance_sq))

    field_proximity = 1.0 - clamp(distance / BLACK_HOLE_FIELD_RADIUS, 0.0, 1.0)
    core_proximity = 1.0 - clamp(distance / BLACK_HOLE_CORE_RADIUS, 0.0, 1.0)

    strength_mult = clamp(strength_mult, 0.20, 1.80)

    background_accel = (
        BLACK_HOLE_BACKGROUND_STRENGTH
        * strength_mult
        * (0.35 + 0.65 * field_proximity)
    )
    core_accel = BLACK_HOLE_STRENGTH * strength_mult * (core_proximity ** 1.7)

    max_accel = BLACK_HOLE_MAX_ACCEL * strength_mult
    accel = min(max_accel, background_accel + core_accel)

    old_speed = max(1e-6, float(np.sqrt(vx * vx + vy * vy)))

    vx += dx / distance * accel
    vy += dy / distance * accel

    new_speed = max(1e-6, float(np.sqrt(vx * vx + vy * vy)))

    vx *= old_speed / new_speed
    vy *= old_speed / new_speed

    return vx, vy


def circle_rect_collision(
    cx: float,
    cy: float,
    radius: float,
    rect: Tuple[float, float, float, float],
) -> bool:
    rx, ry, rw, rh = rect

    closest_x = clamp(cx, rx, rx + rw)
    closest_y = clamp(cy, ry, ry + rh)

    dx = cx - closest_x
    dy = cy - closest_y

    return dx * dx + dy * dy <= radius * radius


def model_path(name: str) -> str:
    if name.endswith(".zip"):
        return name
    if os.path.exists(name):
        return name
    if os.path.exists(name + ".zip"):
        return name + ".zip"
    return name


def slider_geometry() -> Tuple[int, int, int, int]:
    panel_x = 24
    panel_w = WIDTH - 48

    bar_x = panel_x + 34
    bar_w = panel_w - 68
    bar_h = 8

    panel_y = COURT_Y + HEIGHT
    panel_top = panel_y + 13
    bar_y = panel_top + 24

    return bar_x, bar_y, bar_w, bar_h


def relative_stabilization_index(history) -> Optional[int]:
    n = len(history)

    if n < RELATIVE_STABLE_WINDOW + RELATIVE_STABLE_MIN_FUTURE:
        return None

    offsets = np.array(
        [float(snap.get("offset_y", 0.0)) for snap in history],
        dtype=np.float32,
    )

    vys = np.array(
        [abs(float(snap.get("ball", (0, 0, 0, 0))[3])) for snap in history],
        dtype=np.float32,
    )

    first_phase = np.array(
        [bool(snap.get("first_phase", False)) for snap in history],
        dtype=bool,
    )

    controlled_indices = np.where(~first_phase)[0]

    if len(controlled_indices) == 0:
        return None

    controlled_start = int(controlled_indices[0])

    if n - controlled_start < RELATIVE_STABLE_WINDOW + RELATIVE_STABLE_MIN_FUTURE:
        return None

    offset_abs = np.abs(offsets)
    offset_change = np.abs(np.diff(offsets, prepend=offsets[0]))

    vy_scale = max(1.0, float(np.percentile(vys, 95)))
    vy_norm = np.clip(vys / vy_scale, 0.0, 1.0)

    per_frame_score = offset_abs + 0.45 * vy_norm + 2.0 * offset_change

    kernel = np.ones(RELATIVE_STABLE_WINDOW, dtype=np.float32) / RELATIVE_STABLE_WINDOW
    rolling_score = np.convolve(per_frame_score, kernel, mode="valid")

    start = min(controlled_start, len(rolling_score) - 1)
    usable_scores = rolling_score[start:]

    if len(usable_scores) < RELATIVE_STABLE_MIN_FUTURE:
        return None

    best_sustained_score = float(np.percentile(usable_scores, 10))

    if best_sustained_score > 0.12:
        return None

    threshold = max(best_sustained_score * 1.60, 0.055)
    last_candidate = len(rolling_score) - RELATIVE_STABLE_MIN_FUTURE

    for i in range(start, max(start, last_candidate)):
        remaining = rolling_score[i:]

        if len(remaining) < RELATIVE_STABLE_MIN_FUTURE:
            break

        median_remaining = float(np.median(remaining))
        percentile_75 = float(np.percentile(remaining, 75))

        if median_remaining <= threshold and percentile_75 <= threshold * 1.40:
            return int(i)

    best_index = int(np.argmin(usable_scores) + start)

    if float(rolling_score[best_index]) <= 0.08:
        return best_index

    return None


# =========================================================
# Game objects
# =========================================================

class Paddle:
    def __init__(self, x: float, center_y: float):
        self.x = float(x)
        self.y = float(center_y - PADDLE_H / 2)
        self.target_y = float(center_y)

    @property
    def center_y(self) -> float:
        return self.y + PADDLE_H / 2

    @property
    def rect_tuple(self) -> Tuple[float, float, float, float]:
        return self.x, self.y, PADDLE_W, PADDLE_H

    def update(self) -> None:
        dy = self.target_y - self.center_y

        if abs(dy) <= PADDLE_SPEED:
            self.y += dy
        else:
            self.y += PADDLE_SPEED if dy > 0 else -PADDLE_SPEED

        self.y = clamp(self.y, BORDER, HEIGHT - BORDER - PADDLE_H)


class Ball:
    def __init__(self):
        self.cx = WIDTH / 2
        self.cy = CENTER_Y
        self.vx = 0.0
        self.vy = 0.0

    def reset(self, rng: np.random.Generator, difficulty: Difficulty) -> None:
        self.cx = WIDTH / 2
        self.cy = float(rng.uniform(HEIGHT * 0.18, HEIGHT * 0.82))
        self.vx = abs(difficulty.ball_speed_x)

        vy = float(rng.uniform(-difficulty.initial_vy_max, difficulty.initial_vy_max))

        if abs(vy) < 0.30:
            vy = 0.30 if vy >= 0 else -0.30

        self.vy = vy

    def update(
        self,
        black_hole_x: float,
        black_hole_y: float,
        black_hole_strength_mult: float,
    ) -> None:
        self.vx, self.vy = apply_black_hole_curve(
            self.cx,
            self.cy,
            self.vx,
            self.vy,
            black_hole_x,
            black_hole_y,
            black_hole_strength_mult,
        )

        self.cx += self.vx
        self.cy += self.vy

        if self.cy - BALL_RADIUS <= BORDER:
            self.cy = BORDER + BALL_RADIUS
            self.vy = abs(self.vy)

        elif self.cy + BALL_RADIUS >= HEIGHT - BORDER:
            self.cy = HEIGHT - BORDER - BALL_RADIUS
            self.vy = -abs(self.vy)


# =========================================================
# Gymnasium environment
# =========================================================

class PongStabilizationEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": FPS}

    def __init__(
        self,
        case: str = "low",
        render_mode: Optional[str] = None,
        max_steps: int = 3000,
    ):
        super().__init__()

        if case not in DIFFICULTIES:
            raise ValueError(f"Unknown case '{case}'. Use low, medium, or high.")

        self.case = case
        self.difficulty = DIFFICULTIES[case]
        self.render_mode = render_mode
        self.max_steps = max_steps

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(13 + 4 * BALL_HISTORY_LEN,),
            dtype=np.float32,
        )
        self.ball_history = deque(maxlen=BALL_HISTORY_LEN)

        self.rng = np.random.default_rng()

        self.black_hole_x = BLACK_HOLE_X
        self.black_hole_y = BLACK_HOLE_Y
        self.black_hole_strength_mult = self.difficulty.black_hole_strength_mult

        self.left = Paddle(LEFT_X, CENTER_Y)
        self.right = Paddle(RIGHT_X, CENTER_Y)
        self.ball = Ball()

        self.first_phase = True
        self.agent_can_act = False
        self.steps = 0

        self.episode_reward = 0.0
        self.successful_hits = 0
        self.right_hit_abs_vy_values = []
        # This stores the actual error when the ball reaches the right side,
        # not a predicted/future target error.
        self.target_error_values = []
        self.target_decisions = 0

        self.left_movement = 0.0
        self.right_movement = 0.0

        self.stable_frames = 0
        self.stabilized_ever = False
        self.outcome = "none"

        self.pg = None
        self.screen = None
        self.clock = None
        self.font = None
        self.small_font = None

    # -----------------------------------------------------
    # Environment reset and step
    # -----------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Fixed black hole in the exact middle.
        # Only the strength changes between low / medium / high.
        self.black_hole_x = BLACK_HOLE_X
        self.black_hole_y = BLACK_HOLE_Y
        self.black_hole_strength_mult = self.difficulty.black_hole_strength_mult

        self.left = Paddle(LEFT_X, CENTER_Y)
        self.right = Paddle(RIGHT_X, CENTER_Y)

        self.ball = Ball()
        self.ball_history = deque(
            [np.zeros(4, dtype=np.float32) for _ in range(BALL_HISTORY_LEN)],
            maxlen=BALL_HISTORY_LEN,
        )
        self.ball.reset(self.rng, self.difficulty)

        self.first_phase = True
        self.agent_can_act = False
        self.steps = 0

        self.episode_reward = 0.0
        self.successful_hits = 0
        self.right_hit_abs_vy_values = []
        self.target_error_values = []
        self.target_decisions = 0

        self.left_movement = 0.0
        self.right_movement = 0.0

        self.stable_frames = 0
        self.stabilized_ever = False
        self.outcome = "none"

        return self._get_obs(), self._get_info()

    def step(self, action):
        self.steps += 1

        reward = 0.0
        terminated = False
        truncated = False
        self.outcome = "none"

        previous_left_y = self.left.center_y
        previous_right_y = self.right.center_y

        self._update_left_ai()

        if self.first_phase:
            self.right.target_y = clamp(
                self.ball.cy,
                MIN_PADDLE_CENTER,
                MAX_PADDLE_CENTER,
            )

        elif self.agent_can_act:
            # PPO must choose a fixed paddle target from the current observable
            # game state only. No future return-position prediction is computed
            # or rewarded here.
            chosen_target = self._action_to_target(action)

            self.right.target_y = chosen_target
            self.agent_can_act = False
            self.target_decisions += 1

        self.left.update()
        self.right.update()

        self.left_movement += abs(self.left.center_y - previous_left_y)
        self.right_movement += abs(self.right.center_y - previous_right_y)

        self.ball.update(
            self.black_hole_x,
            self.black_hole_y,
            self.black_hole_strength_mult,
        )
        self.ball_history.append(np.array([
            (self.ball.cx - WIDTH / 2) / (WIDTH / 2),
            normalize_center_y(self.ball.cy),
            self.ball.vx / max(1e-6, self.difficulty.ball_speed_x),
            self.ball.vy / max(1e-6, self.difficulty.max_deflect_vy),
        ], dtype=np.float32))

        left_hit = False
        right_hit = False
        controlled_right_hit = False
        right_hit_quality = 0.0

        if self.ball.vx < 0 and circle_rect_collision(
            self.ball.cx,
            self.ball.cy,
            BALL_RADIUS,
            self.left.rect_tuple,
        ):
            left_hit = True
            self.ball.cx = self.left.x + PADDLE_W + BALL_RADIUS + 0.1
            self._bounce_from_paddle(self.left, direction=+1)

        if self.ball.vx > 0 and circle_rect_collision(
            self.ball.cx,
            self.ball.cy,
            BALL_RADIUS,
            self.right.rect_tuple,
        ):
            right_hit = True

            actual_target_error = abs(self.ball.cy - self.right.center_y)
            if not self.first_phase:
                self.target_error_values.append(actual_target_error)

            impact_before_bounce = abs(
                (self.ball.cy - self.right.center_y) / (PADDLE_H / 2)
            )
            impact_before_bounce = clamp(impact_before_bounce, 0.0, 1.0)
            right_hit_quality = 1.0 - impact_before_bounce

            self.ball.cx = self.right.x - BALL_RADIUS - 0.1
            self._bounce_from_paddle(self.right, direction=-1)

            if self.first_phase:
                self.first_phase = False
                self.agent_can_act = True

            else:
                controlled_right_hit = True
                self.agent_can_act = True
                self.successful_hits += 1
                self.right_hit_abs_vy_values.append(abs(self.ball.vy))

        if not self.first_phase:
            reward += 0.001

        if controlled_right_hit:
            reward += 10.00
            reward += 3.00 * right_hit_quality

        if left_hit and not self.first_phase:
            reward += 1.00

        if right_hit and self.first_phase:
            reward += 0.10

        if self._is_stable_now() and not self.first_phase:
            self.stable_frames += 1

            if self.stable_frames >= STABLE_FRAMES_REQUIRED:
                self.stabilized_ever = True
        else:
            self.stable_frames = 0

        if self.ball.cx + BALL_RADIUS < 0:
            reward += 2.00
            terminated = True
            self.outcome = "score"

        elif self.ball.cx - BALL_RADIUS > WIDTH:
            miss_error = abs(self.ball.cy - self.right.center_y)
            if not self.first_phase:
                self.target_error_values.append(miss_error)
            miss_error_norm = miss_error / max(1e-6, PADDLE_H / 2 + BALL_RADIUS)

            reward -= 10.00
            reward -= 3.00 * min(miss_error_norm, 3.0)
            terminated = True
            self.outcome = "miss"

        if self.steps >= self.max_steps:
            reward += 4.00
            truncated = True
            self.outcome = "timeout"

        self.episode_reward += reward

        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    # -----------------------------------------------------
    # Game logic
    # -----------------------------------------------------

    def _update_left_ai(self) -> None:
        if self.ball.vx < 0:
            self.left.target_y = clamp(
                self.ball.cy,
                MIN_PADDLE_CENTER,
                MAX_PADDLE_CENTER,
            )
        else:
            self.left.target_y = CENTER_Y

    def _action_to_target(self, action) -> float:
        a = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        a = clamp(a, -1.0, 1.0)

        return MIN_PADDLE_CENTER + (a + 1.0) * 0.5 * (
            MAX_PADDLE_CENTER - MIN_PADDLE_CENTER
        )

    def _bounce_from_paddle(self, paddle: Paddle, direction: int) -> None:
        impact = (self.ball.cy - paddle.center_y) / (PADDLE_H / 2)
        impact = clamp(impact, -1.0, 1.0)

        if abs(impact) < 0.035:
            impact = 0.0

        self.ball.vx = direction * abs(self.difficulty.ball_speed_x)
        self.ball.vy = impact * self.difficulty.max_deflect_vy

    def _target_to_action_value(self, y: float) -> float:
        return clamp(
            ((y - MIN_PADDLE_CENTER) / (MAX_PADDLE_CENTER - MIN_PADDLE_CENTER)) * 2.0 - 1.0,
            -1.0,
            1.0,
        )

    def _stability_score(self) -> float:
        vy_part = 1.0 - clamp(
            abs(self.ball.vy) / self.difficulty.max_deflect_vy,
            0.0,
            1.0,
        )

        y_part = 1.0 - clamp(
            abs(self.ball.cy - CENTER_Y) / (HEIGHT / 2),
            0.0,
            1.0,
        )

        left_part = 1.0 - clamp(
            abs(self.left.center_y - CENTER_Y) / (HEIGHT / 2),
            0.0,
            1.0,
        )

        right_part = 1.0 - clamp(
            abs(self.right.center_y - CENTER_Y) / (HEIGHT / 2),
            0.0,
            1.0,
        )

        return float(
            0.40 * vy_part
            + 0.30 * y_part
            + 0.15 * left_part
            + 0.15 * right_part
        )

    def _is_stable_now(self) -> bool:
        return (
            abs(self.ball.vy) <= STABLE_VY_LIMIT
            and abs(self.ball.cy - CENTER_Y) <= STABLE_Y_LIMIT
            and abs(self.left.center_y - CENTER_Y) <= STABLE_PADDLE_LIMIT
            and abs(self.right.center_y - CENTER_Y) <= STABLE_PADDLE_LIMIT
        )

    # -----------------------------------------------------
    # Observations and info
    # -----------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        distance_to_right = (self.right.x - self.ball.cx) / WIDTH

        right_target_encoded = self._target_to_action_value(self.right.target_y)

        obs = np.array(
            [
                # Ball state
                (self.ball.cx - WIDTH / 2) / (WIDTH / 2),
                normalize_center_y(self.ball.cy),
                self.ball.vx / max(1e-6, self.difficulty.ball_speed_x),
                self.ball.vy / max(1e-6, self.difficulty.max_deflect_vy),

                # Paddle state
                self._target_to_action_value(self.left.center_y),
                self._target_to_action_value(self.right.center_y),
                right_target_encoded,
                distance_to_right,

                # Black-hole physics parameters for this episode
                (self.black_hole_x - WIDTH / 2) / (WIDTH / 2),
                normalize_center_y(self.black_hole_y),
                self.black_hole_strength_mult - 1.0,

                # Rule-state flags
                1.0 if self.first_phase else 0.0,
                1.0 if self.agent_can_act else 0.0,
            ],
            dtype=np.float32,
        )

        history_flat = np.concatenate(list(self.ball_history))
        return np.concatenate([obs, history_flat])

    def _get_info(self) -> Dict[str, float]:
        avg_abs_vy = (
            float(np.mean(self.right_hit_abs_vy_values))
            if self.right_hit_abs_vy_values
            else 0.0
        )

        avg_target_error = (
            float(np.mean(self.target_error_values))
            if self.target_error_values
            else 0.0
        )

        return {
            "successful_hits": self.successful_hits,
            "stabilized_ever": self.stabilized_ever,
            "stable_frames": self.stable_frames,
            "outcome": self.outcome,
            "steps_survived": self.steps,
            "target_decisions": self.target_decisions,
            "avg_target_error_pixels": avg_target_error,
            "avg_abs_vy_after_right_hits": avg_abs_vy,
            "left_movement_per_frame": self.left_movement / max(1, self.steps),
            "right_movement_per_frame": self.right_movement / max(1, self.steps),
            "case": self.case,
        }

    def get_snapshot(self) -> Dict[str, object]:
        offset_y = normalized_offset_y(self.ball.cy)

        stable_now = self._is_stable_now() and not self.first_phase
        stable_enough = self.stable_frames >= STABLE_FRAMES_REQUIRED and not self.first_phase

        return {
            "case": self.case,
            "ball": (self.ball.cx, self.ball.cy, self.ball.vx, self.ball.vy),
            "left": (self.left.x, self.left.y, self.left.target_y),
            "right": (self.right.x, self.right.y, self.right.target_y),
            "first_phase": self.first_phase,
            "stable_now": stable_now,
            "stable_enough": stable_enough,
            "offset_y": offset_y,
            "steps": self.steps,
            "outcome": self.outcome,
            "black_hole": (
                self.black_hole_x,
                self.black_hole_y,
                self.black_hole_strength_mult,
            ),
        }

    # =====================================================
    # Rendering helpers
    # =====================================================

    def _ensure_pygame(self):
        if self.pg is not None:
            return

        import pygame

        self.pg = pygame
        pygame.init()
        pygame.key.set_repeat(170, 35)

        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.pg.display.set_caption("PPO Pong Black-Hole Interception")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("segoeui", 24)
        self.small_font = pygame.font.SysFont("segoeui", 16)

    def _glass_rect(self, rect, color, radius=22, border=True):
        pg = self.pg
        surface = pg.Surface((rect.width, rect.height), pg.SRCALPHA)

        pg.draw.rect(
            surface,
            color,
            (0, 0, rect.width, rect.height),
            border_radius=radius,
        )

        if border:
            pg.draw.rect(
                surface,
                (255, 255, 255, 35),
                (0, 0, rect.width, rect.height),
                width=1,
                border_radius=radius,
            )

        self.screen.blit(surface, rect.topleft)

    def _pill(self, text, x, y, accent=None):
        pg = self.pg
        label = self.small_font.render(text, True, FG)

        pad_x = 14
        pad_y = 7

        w = label.get_width() + pad_x * 2
        h = label.get_height() + pad_y * 2

        rect = pg.Rect(x, y, w, h)
        self._glass_rect(rect, (28, 33, 43, 220), radius=18)

        if accent is not None:
            pg.draw.circle(self.screen, accent, (x + 14, y + h // 2), 4)
            self.screen.blit(label, (x + 25, y + pad_y - 1))
        else:
            self.screen.blit(label, (x + pad_x, y + pad_y - 1))

    def _control_button(self, text, x, y, w, h, accent=None):
        pg = self.pg
        rect = pg.Rect(x, y, w, h)

        self._glass_rect(rect, (28, 33, 43, 220), radius=16)

        if accent is not None:
            pg.draw.circle(self.screen, accent, (x + 17, y + h // 2), 4)
            label_x = x + 30
        else:
            label_x = x + 14

        label = self.small_font.render(text, True, FG)
        label_y = y + (h - label.get_height()) // 2 - 1
        self.screen.blit(label, (label_x, label_y))

    def _draw_paddle_aura(self, x, y, w, h, colour, radius=8):
        pg = self.pg
        screen = self.screen

        aura_w = w + 44
        aura_h = h + 44

        aura = pg.Surface((aura_w, aura_h), pg.SRCALPHA)

        pg.draw.rect(
            aura,
            (colour[0], colour[1], colour[2], 14),
            (0, 0, aura_w, aura_h),
            border_radius=radius + 22,
        )

        pg.draw.rect(
            aura,
            (colour[0], colour[1], colour[2], 30),
            (8, 8, aura_w - 16, aura_h - 16),
            border_radius=radius + 16,
        )

        pg.draw.rect(
            aura,
            (colour[0], colour[1], colour[2], 55),
            (15, 15, aura_w - 30, aura_h - 30),
            border_radius=radius + 10,
        )

        screen.blit(aura, (int(x) - 22, COURT_Y + int(y) - 22))

        pg.draw.rect(
            screen,
            colour,
            (int(x), COURT_Y + int(y), w, h),
            border_radius=radius,
        )

        highlight = pg.Surface((w, h), pg.SRCALPHA)

        pg.draw.rect(
            highlight,
            (255, 255, 255, 35),
            (2, 2, max(1, w // 2), h - 4),
            border_radius=radius,
        )

        screen.blit(highlight, (int(x), COURT_Y + int(y)))

    def _draw_black_hole(self, snapshot: Optional[Dict[str, object]] = None):
        pg = self.pg
        screen = self.screen

        if snapshot is not None and "black_hole" in snapshot:
            bh_x, bh_y, _ = snapshot["black_hole"]
        else:
            bh_x = self.black_hole_x
            bh_y = self.black_hole_y

        x = int(bh_x)
        y = int(COURT_Y + bh_y)

        for radius, alpha in [(520, 1), (390, 2), (250, 3), (120, 5), (72, 8), (48, 12), (32, 17)]:
            glow = pg.Surface((radius * 2, radius * 2), pg.SRCALPHA)

            pg.draw.circle(
                glow,
                (105, 80, 255, alpha),
                (radius, radius),
                radius,
            )

            screen.blit(glow, (x - radius, y - radius))

        ring = pg.Surface((72, 72), pg.SRCALPHA)

        pg.draw.circle(ring, (120, 90, 255, 42), (36, 36), 35, width=2)
        pg.draw.circle(ring, (255, 214, 10, 24), (36, 36), 29, width=2)
        pg.draw.circle(ring, (0, 0, 0, 170), (36, 36), 22)
        pg.draw.circle(ring, (255, 255, 255, 12), (36, 36), 22, width=1)

        screen.blit(ring, (x - 36, y - 36))

    def _draw_ball_afterglow(self, history, current_index):
        pg = self.pg

        if not history:
            return

        trail_len = 13
        start = max(0, current_index - trail_len)
        trail = history[start:current_index + 1]

        for i, snap in enumerate(trail):
            bx, by, _, _ = snap["ball"]

            t = i / max(1, len(trail) - 1)
            radius = int(BALL_RADIUS + 4 * t)
            alpha = int(7 + 32 * t)

            glow = pg.Surface((radius * 2 + 4, radius * 2 + 4), pg.SRCALPHA)

            pg.draw.circle(
                glow,
                (255, 214, 10, alpha),
                (radius + 2, radius + 2),
                radius,
            )

            self.screen.blit(
                glow,
                (int(bx) - radius - 2, COURT_Y + int(by) - radius - 2),
            )

    # =====================================================
    # Rendering
    # =====================================================

    def render(
        self,
        snapshot: Optional[Dict[str, object]] = None,
        replay: Optional[Dict[str, object]] = None,
        show_controls: bool = True,
    ):
        self._ensure_pygame()

        pg = self.pg
        screen = self.screen

        if snapshot is None:
            snapshot = self.get_snapshot()

        if replay is None:
            replay = {
                "index": 0,
                "length": 1,
                "stable_index": None,
                "history": [snapshot],
                "paused": False,
            }

        screen.fill(BG)

        pg.draw.rect(screen, BG, (0, 0, WIDTH, TOP_PANEL_H))

        court_rect = pg.Rect(22, COURT_Y + 8, WIDTH - 44, HEIGHT - 16)

        pg.draw.rect(screen, COURT_BG, court_rect, border_radius=22)
        pg.draw.rect(screen, FG, court_rect, width=2, border_radius=22)

        self._draw_black_hole(snapshot)

        bx, by, _, _ = snapshot["ball"]
        lx, ly, _ = snapshot["left"]
        rx, ry, _ = snapshot["right"]

        self._draw_paddle_aura(lx, ly, PADDLE_W, PADDLE_H, LEFT_PADDLE_COLOR)
        self._draw_paddle_aura(rx, ry, PADDLE_W, PADDLE_H, RIGHT_PADDLE_COLOR)

        history = replay.get("history", [])
        current_index = int(replay.get("index", len(history) - 1))
        self._draw_ball_afterglow(history, current_index)

        glow_radius = BALL_RADIUS * 2
        glow = pg.Surface((glow_radius * 2, glow_radius * 2), pg.SRCALPHA)

        pg.draw.circle(
            glow,
            (255, 214, 10, 48),
            (glow_radius, glow_radius),
            glow_radius,
        )

        pg.draw.circle(
            glow,
            (255, 214, 10, 85),
            (glow_radius, glow_radius),
            BALL_RADIUS + 3,
        )

        screen.blit(
            glow,
            (int(bx) - glow_radius, COURT_Y + int(by) - glow_radius),
        )

        pg.draw.circle(
            screen,
            BALL_YELLOW,
            (int(bx), COURT_Y + int(by)),
            BALL_RADIUS,
        )

        self._pill(
            f"Case: {str(snapshot['case']).title()}",
            24,
            24,
            accent=APPLE_GREEN,
        )

        self._draw_mini_graph(replay)
        self._draw_bottom_panel(replay, show_controls=show_controls)

        pg.display.flip()
        self.clock.tick(FPS)

    def _draw_mini_graph(self, replay: Dict[str, object]) -> None:
        pg = self.pg
        screen = self.screen

        history = replay.get("history", [])
        idx = int(replay.get("index", max(0, len(history) - 1)))

        graph_w = 390
        graph_h = 112
        graph_x = WIDTH - graph_w - 24
        graph_y = 21

        rect = pg.Rect(graph_x, graph_y, graph_w, graph_h)
        self._glass_rect(rect, (24, 28, 36, 235), radius=24)

        title = self.small_font.render("Y-axis offset", True, SOFT)
        screen.blit(title, (graph_x + 20, graph_y + 13))

        if not history:
            return

        window_size = 360
        start = max(0, idx - window_size)
        visible = history[start:idx + 1]

        plot_x = graph_x + 20
        plot_y = graph_y + 40
        plot_w = graph_w - 40
        plot_h = graph_h - 56

        mid_y = plot_y + plot_h / 2

        grid = pg.Surface((plot_w, plot_h), pg.SRCALPHA)

        for i in range(4):
            x = int(i * plot_w / 3)
            pg.draw.line(grid, (255, 255, 255, 6), (x, 0), (x, plot_h), 1)

        for i in range(3):
            y = int(i * plot_h / 2)
            pg.draw.line(grid, (255, 255, 255, 7), (0, y), (plot_w, y), 1)

        zero_y = int(plot_h / 2)
        pg.draw.line(grid, (255, 255, 255, 24), (0, zero_y), (plot_w, zero_y), 1)

        screen.blit(grid, (plot_x, plot_y))

        if len(visible) >= 2:
            points = []

            for i, snap in enumerate(visible):
                offset_y = float(snap.get("offset_y", 0.0))

                x = plot_x + int(i / max(1, len(visible) - 1) * plot_w)
                normalized = clamp(offset_y, -1.0, 1.0)

                y = mid_y - normalized * (plot_h / 2 - 5)
                points.append((x, int(y)))

            for i in range(1, len(points)):
                pg.draw.line(screen, BALL_YELLOW, points[i - 1], points[i], 3)

        latest_offset = float(visible[-1].get("offset_y", 0.0))

        value = self.font.render(f"{latest_offset:+.3f}", True, FG)
        screen.blit(
            value,
            (graph_x + graph_w - value.get_width() - 20, graph_y + 8),
        )

    def _draw_bottom_panel(self, replay: Dict[str, object], show_controls: bool = True) -> None:
        pg = self.pg
        screen = self.screen

        idx = int(replay.get("index", 0))
        length = int(replay.get("length", 1))
        stable_index = replay.get("stable_index", None)
        paused = bool(replay.get("paused", False))

        panel_y = COURT_Y + HEIGHT

        pg.draw.rect(screen, BG, (0, panel_y, WIDTH, BOTTOM_PANEL_H))

        panel = pg.Rect(24, panel_y + 13, WIDTH - 48, BOTTOM_PANEL_H - 24)
        self._glass_rect(panel, (24, 28, 36, 235), radius=28)

        bar_x, bar_y, bar_w, bar_h = slider_geometry()

        pg.draw.rect(
            screen,
            (61, 68, 82),
            (bar_x, bar_y, bar_w, bar_h),
            border_radius=4,
        )

        if stable_index is not None and length > 1:
            s = clamp(int(stable_index), 0, length - 1) / (length - 1)
            stable_x = int(bar_x + s * bar_w)

            pg.draw.line(
                screen,
                APPLE_GREEN,
                (stable_x, bar_y - 12),
                (stable_x, bar_y + 22),
                4,
            )

        t = 0.0 if length <= 1 else idx / (length - 1)
        knob_x = int(bar_x + t * bar_w)
        knob_y = bar_y + bar_h // 2

        pg.draw.circle(screen, (0, 0, 0), (knob_x, knob_y + 2), 12)
        pg.draw.circle(screen, FG, (knob_x, knob_y), 11)

        if show_controls:
            controls_y = panel.y + 54
            controls_x = panel.x + 34
            controls_w = panel.width - 68

            gap = 10
            count = 4
            button_w = int((controls_w - gap * (count - 1)) / count)
            button_h = 30

            pause_text = "Resume [Space]" if paused else "Pause [Space]"
            pause_accent = APPLE_RED if paused else APPLE_GREEN

            controls = [
                (pause_text, pause_accent),
                ("[<]", None),
                ("[>]", None),
                ("Restart [R]", None),
            ]

            for i, (label, accent) in enumerate(controls):
                x = controls_x + i * (button_w + gap)
                self._control_button(label, x, controls_y, button_w, button_h, accent=accent)

    def close(self):
        if self.pg is not None:
            self.pg.quit()
            self.pg = None



# =========================================================
# Decision-level training wrapper
# =========================================================

class PongDecisionTrainingEnv(gym.Env):
    """
    PPO learns badly if the environment advances one animation frame per step,
    because the action only matters at rare moments when agent_can_act is True.

    This wrapper turns the problem into the actual project decision problem:
    one PPO step = choose one fixed paddle target, then simulate the game until
    the next target decision, a miss, a score, or timeout.
    """

    metadata = {"render_modes": []}

    def __init__(self, case: str = "low", max_steps: int = 3000):
        super().__init__()
        self.env = PongStabilizationEnv(case=case, max_steps=max_steps)
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        self.case = case
        self.max_steps = max_steps
        self.noop_action = np.array([0.0], dtype=np.float32)

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)

        done = False
        guard = 0

        while not self.env.agent_can_act and not done and guard < self.max_steps:
            obs, reward, terminated, truncated, info = self.env.step(self.noop_action)
            done = terminated or truncated
            guard += 1

        if done:
            next_seed = None if seed is None else seed + 100000
            return self.reset(seed=next_seed, options=options)

        return obs, info

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        obs, reward, terminated, truncated, info = self.env.step(action)
        total_reward += reward

        done = terminated or truncated

        guard = 0
        while not done and not self.env.agent_can_act and guard < self.max_steps:
            obs, reward, terminated, truncated, info = self.env.step(self.noop_action)
            total_reward += reward
            done = terminated or truncated
            guard += 1

        return obs, float(total_reward), terminated, truncated, info

    def close(self):
        self.env.close()

# =========================================================
# Training, evaluation, and learning curves
# =========================================================

def require_sb3():
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.callbacks import CheckpointCallback
        return PPO, Monitor, CheckpointCallback

    except ImportError as exc:
        print("Missing dependency. Install with:")
        print("    pip install stable-baselines3 gymnasium pygame numpy")
        raise exc



def print_evaluation_results(row: Dict[str, object]) -> None:
    print("\nBlack-hole trajectory evaluation results")
    print("----------------------------------------")
    print(f"Agent: {row['agent']}")
    print(f"Model: {row['model']}")
    print(f"Case: {row['case']}")
    print(f"Episodes: {row['episodes']}")
    print(f"Seed: {row['seed']}")
    print(f"Average reward: {row['average_reward']:.3f}")
    print(f"Average controlled hits: {row['average_successful_hits']:.3f}")
    print(f"Hit rate: {row['hit_rate']:.3f}")
    print(f"Multi-hit rate, at least 3 controlled hits: {row['multi_hit_rate']:.3f}")
    print(f"Miss rate: {row['miss_rate']:.3f}")
    print(f"Score rate: {row['score_rate']:.3f}")
    print(f"Timeout rate: {row['timeout_rate']:.3f}")
    print(f"Average steps survived: {row['average_steps_survived']:.1f}")
    print(f"Average target decisions: {row['average_target_decisions']:.3f}")
    print(f"Average actual right-side error in pixels: {row['average_target_error_pixels']:.3f}")


def run_evaluation(args, agent_name: str, model=None) -> Dict[str, object]:
    env = PongStabilizationEnv(
        case=args.case,
        max_steps=args.max_steps,
    )

    if args.seed is not None:
        env.action_space.seed(args.seed)

    rewards = []
    hits = []
    hit_episodes = []
    multi_hit_episodes = []
    misses = []
    scores = []
    timeouts = []
    steps_survived = []
    target_decisions = []
    target_error_weighted_sum = 0.0
    target_error_count = 0

    for ep in range(args.episodes):
        episode_seed = None if args.seed is None else args.seed + ep

        obs, _ = env.reset(seed=episode_seed)

        if episode_seed is not None:
            env.action_space.seed(episode_seed)

        done = False
        total_reward = 0.0
        final_info = {}

        while not done:
            if agent_name == "random":
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            done = terminated or truncated
            final_info = info

        episode_hits = int(final_info.get("successful_hits", 0))
        episode_target_decisions = int(final_info.get("target_decisions", 0))
        episode_target_error = float(final_info.get("avg_target_error_pixels", 0.0))

        rewards.append(total_reward)
        hits.append(episode_hits)
        hit_episodes.append(1.0 if episode_hits >= 1 else 0.0)
        multi_hit_episodes.append(1.0 if episode_hits >= 3 else 0.0)
        misses.append(1.0 if final_info.get("outcome") == "miss" else 0.0)
        scores.append(1.0 if final_info.get("outcome") == "score" else 0.0)
        timeouts.append(1.0 if final_info.get("outcome") == "timeout" else 0.0)
        steps_survived.append(float(final_info.get("steps_survived", env.steps)))
        target_decisions.append(float(episode_target_decisions))

        target_error_weighted_sum += episode_target_error * episode_target_decisions
        target_error_count += episode_target_decisions

    env.close()

    average_target_error = (
        target_error_weighted_sum / target_error_count
        if target_error_count > 0
        else 0.0
    )

    return {
        "agent": agent_name,
        "case": args.case,
        "model": args.model if agent_name == "ppo" else "random",
        "episodes": args.episodes,
        "seed": args.seed,
        "average_reward": float(np.mean(rewards)),
        "average_successful_hits": float(np.mean(hits)),
        "hit_rate": float(np.mean(hit_episodes)),
        "multi_hit_rate": float(np.mean(multi_hit_episodes)),
        "miss_rate": float(np.mean(misses)),
        "score_rate": float(np.mean(scores)),
        "timeout_rate": float(np.mean(timeouts)),
        "average_steps_survived": float(np.mean(steps_survived)),
        "average_target_decisions": float(np.mean(target_decisions)),
        "average_target_error_pixels": float(average_target_error),
    }



def parse_step_value(value) -> int:
    """Converts 250k, 500k, 1m, or 1000000 into an integer."""
    text = str(value).strip().lower().replace("_", "").replace(" ", "")

    if text.endswith("k"):
        return int(float(text[:-1]) * 1_000)

    if text.endswith("m"):
        return int(float(text[:-1]) * 1_000_000)

    return int(float(text))


def parse_step_list(value) -> list:
    return [parse_step_value(part) for part in str(value).split(",") if part.strip()]


def format_step_count(value: int) -> str:
    value = int(value)

    if value % 1_000_000 == 0:
        return f"{value // 1_000_000}M"

    if value % 1_000 == 0:
        return f"{value // 1_000}k"

    return str(value)


def create_ppo_model(PPO, env, args):
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=PPO_LEARNING_RATE,
        n_steps=2048,
        batch_size=64,
        gamma=0.97,
        gae_lambda=0.95,
        ent_coef=0.01,
        clip_range=0.2,
        seed=args.seed,
    )



def plot_learning_curves(args, rows: list) -> None:
    if not rows:
        print("No learning-curve rows to plot.")
        return

    import matplotlib.pyplot as plt

    metric = args.curve_metric
    ylabel_map = {
        "average_reward": "Average reward",
        "average_successful_hits": "Average controlled hits",
        "hit_rate": "Hit rate",
        "multi_hit_rate": "Multi-hit rate",
        "average_target_error_pixels": "Average actual right-side error in pixels",
    }
    ylabel = ylabel_map.get(metric, metric.replace("_", " ").title())

    colors = [
        "#1f77b4",  # blue
        "#ff7f0e",  # orange
        "#2ca02c",  # green
        "#d62728",  # red
        "#9467bd",  # purple
        "#8c564b",  # brown
    ]

    fig, ax = plt.subplots(figsize=(9, 6), facecolor="#fff3cd")
    ax.set_facecolor("#303030")

    budgets = sorted({int(row["budget_steps"]) for row in rows})

    for i, budget in enumerate(budgets):
        curve = [row for row in rows if int(row["budget_steps"]) == budget]
        curve.sort(key=lambda row: int(row["timesteps"]))

        x = [int(row["timesteps"]) for row in curve]
        y = [float(row[metric]) for row in curve]

        ax.plot(
            x,
            y,
            linewidth=2.0,
            color=colors[i % len(colors)],
            label=f"{format_step_count(budget)} training",
        )

        ax.axvline(
            budget,
            color=colors[i % len(colors)],
            linestyle="--",
            linewidth=1.1,
            alpha=0.75,
        )

    ax.set_title(
        f"PPO Learning Curve - {args.case.title()} Case",
        fontsize=13,
        fontweight="bold",
        color="#000033",
    )
    ax.set_xlabel("Training timesteps", fontweight="bold", color="#000033")
    ax.set_ylabel(ylabel, fontweight="bold", color="#000033")

    ax.grid(True, color="#555555", alpha=0.45)
    ax.tick_params(axis="both", colors="#000033")

    for spine in ax.spines.values():
        spine.set_color("#000033")
        spine.set_linewidth(1.0)

    ax.legend(
        loc="upper right",
        facecolor="#303030",
        edgecolor="#303030",
        labelcolor="white",
        fontsize=9,
    )

    fig.tight_layout()
    fig.savefig(args.curve_plot, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"Saved learning-curve plot to: {args.curve_plot}")


def train_one_learning_curve(args, total_steps: int) -> list:
    PPO, Monitor, _ = require_sb3()

    if args.seed is not None:
        np.random.seed(args.seed)

    label = format_step_count(total_steps)

    env = Monitor(
        PongDecisionTrainingEnv(
            case=args.case,
            max_steps=args.max_steps,
        )
    )

    if args.seed is not None:
        env.reset(seed=args.seed)
        env.action_space.seed(args.seed)

    model = create_ppo_model(PPO, env, args)

    eval_every = parse_step_value(args.curve_eval_every)
    checkpoints = list(range(eval_every, total_steps + 1, eval_every))

    if not checkpoints or checkpoints[-1] != total_steps:
        checkpoints.append(total_steps)

    rows = []
    current_steps = 0

    print(f"\nTraining learning curve for {label} steps")
    print("----------------------------------------")

    for checkpoint in checkpoints:
        chunk = checkpoint - current_steps

        if chunk <= 0:
            continue

        model.learn(
            total_timesteps=chunk,
            reset_num_timesteps=(current_steps == 0),
        )
        current_steps = checkpoint

        eval_args = argparse.Namespace(
            case=args.case,
            max_steps=args.max_steps,
            episodes=args.curve_eval_episodes,
            seed=args.seed,
            model=args.model,
        )

        result = run_evaluation(eval_args, agent_name="ppo", model=model)

        row = {
            "case": args.case,
            "budget_steps": int(total_steps),
            "budget_label": label,
            "timesteps": int(current_steps),
            "seed": args.seed,
            "learning_rate": PPO_LEARNING_RATE,
            "eval_episodes": args.curve_eval_episodes,
            "average_reward": result["average_reward"],
            "average_successful_hits": result["average_successful_hits"],
            "hit_rate": result["hit_rate"],
            "multi_hit_rate": result["multi_hit_rate"],
            "miss_rate": result["miss_rate"],
            "score_rate": result["score_rate"],
            "timeout_rate": result["timeout_rate"],
            "average_steps_survived": result["average_steps_survived"],
            "average_target_decisions": result["average_target_decisions"],
            "average_target_error_pixels": result["average_target_error_pixels"],
        }
        rows.append(row)

        print(
            f"{label} | {format_step_count(current_steps):>5} | "
            f"reward={row['average_reward']:.3f} | "
            f"hits={row['average_successful_hits']:.3f} | "
            f"hit_rate={row['hit_rate']:.3f}"
        )

    env.close()

    return rows


def compare_learning_curves(args) -> None:
    all_rows = []

    for total_steps in parse_step_list(args.curve_steps):
        all_rows.extend(train_one_learning_curve(args, total_steps))

    plot_learning_curves(args, all_rows)


# =========================================================
# Training
# =========================================================

def train_ppo(args) -> None:
    """
    Trains PPO and saves periodic checkpoints into --checkpoint-dir.

    Checkpoints are named  <model>_<N>_steps.zip  and written every
    --checkpoint-freq steps.  The final model is also saved as <model>.zip.
    Use --plot-checkpoints afterward to build a learning-curve plot from
    those checkpoints without any additional training.
    """
    PPO, Monitor, CheckpointCallback = require_sb3()

    if args.seed is not None:
        np.random.seed(args.seed)

    env = Monitor(
        PongDecisionTrainingEnv(
            case=args.case,
            max_steps=args.max_steps,
        )
    )

    if args.seed is not None:
        env.reset(seed=args.seed)
        env.action_space.seed(args.seed)

    model = create_ppo_model(PPO, env, args)

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    checkpoint_cb = CheckpointCallback(
        save_freq=parse_step_value(args.checkpoint_freq),
        save_path=args.checkpoint_dir,
        name_prefix=os.path.basename(args.model),
        verbose=1,
    )

    model.learn(total_timesteps=args.steps, callback=checkpoint_cb)
    model.save(args.model)

    env.close()

    print(f"Saved final model as: {args.model}.zip")
    print(f"Checkpoints saved in: {args.checkpoint_dir}/")


# =========================================================
# Plot from saved checkpoints (no retraining)
# =========================================================

def plot_from_checkpoints(args) -> None:
    """
    Loads every checkpoint saved by a previous --train run, evaluates each one,
    and writes the learning-curve plot.  No training happens here.

    Checkpoint files are expected to match the pattern
        <checkpoint-dir>/<model-basename>_<N>_steps.zip
    which is exactly what SB3's CheckpointCallback produces.
    """
    import glob
    import re

    PPO, _, _ = require_sb3()

    prefix = os.path.basename(args.model)
    pattern = os.path.join(args.checkpoint_dir, f"{prefix}_*_steps.zip")
    files = sorted(glob.glob(pattern))

    if not files:
        print(
            f"No checkpoint files found matching: {pattern}\n"
            "Make sure you trained with --train first, using the same "
            "--model and --checkpoint-dir values."
        )
        return

    # Parse step counts from filenames and sort ascending.
    parsed = []
    for filepath in files:
        m = re.search(r"_(\d+)_steps\.zip$", filepath)
        if m:
            parsed.append((int(m.group(1)), filepath))

    parsed.sort()

    # The "training budget" for the plot label is the highest checkpoint.
    final_steps = parsed[-1][0]

    print(f"Found {len(parsed)} checkpoint(s) for model '{prefix}'")
    print(f"Evaluating each with {args.curve_eval_episodes} episodes...\n")

    rows = []

    for timesteps, filepath in parsed:
        env_for_model = PongStabilizationEnv(
            case=args.case,
            max_steps=args.max_steps,
        )
        model = PPO.load(filepath, env=env_for_model)

        eval_args = argparse.Namespace(
            case=args.case,
            max_steps=args.max_steps,
            episodes=args.curve_eval_episodes,
            seed=args.seed,
            model=filepath,
        )

        result = run_evaluation(eval_args, agent_name="ppo", model=model)
        env_for_model.close()

        row = {
            "case": args.case,
            "budget_steps": final_steps,
            "budget_label": format_step_count(final_steps),
            "timesteps": timesteps,
            "seed": args.seed,
            "learning_rate": PPO_LEARNING_RATE,
            "eval_episodes": args.curve_eval_episodes,
            "average_reward": result["average_reward"],
            "average_successful_hits": result["average_successful_hits"],
            "hit_rate": result["hit_rate"],
            "multi_hit_rate": result["multi_hit_rate"],
            "miss_rate": result["miss_rate"],
            "score_rate": result["score_rate"],
            "timeout_rate": result["timeout_rate"],
            "average_steps_survived": result["average_steps_survived"],
            "average_target_decisions": result["average_target_decisions"],
            "average_target_error_pixels": result["average_target_error_pixels"],
        }
        rows.append(row)

        print(
            f"{format_step_count(timesteps):>6} steps | "
            f"reward={row['average_reward']:.3f} | "
            f"hits={row['average_successful_hits']:.3f} | "
            f"hit_rate={row['hit_rate']:.3f}"
        )

    plot_learning_curves(args, rows)


def evaluate_ppo(args) -> None:
    PPO, _, _ = require_sb3()

    env_for_model = PongStabilizationEnv(
        case=args.case,
        max_steps=args.max_steps,
    )

    model = PPO.load(model_path(args.model), env=env_for_model)

    row = run_evaluation(args, agent_name="ppo", model=model)

    print_evaluation_results(row)

    env_for_model.close()


# =========================================================
# Visual replay
# =========================================================

def slider_index_from_mouse(mx: int, length: int) -> int:
    bar_x, _, bar_w, _ = slider_geometry()

    if length <= 1:
        return 0

    t = clamp((mx - bar_x) / bar_w, 0.0, 1.0)
    return int(round(t * (length - 1)))


def generate_full_replay(args, model, start_seed: Optional[int]) -> Tuple[list, Optional[int]]:
    env = PongStabilizationEnv(
        case=args.case,
        max_steps=args.max_steps,
    )

    history = []

    for ep in range(args.replay_episodes):
        episode_seed = None if start_seed is None else start_seed + ep

        obs, _ = env.reset(seed=episode_seed)
        history.append(env.get_snapshot())

        done = False

        while not done and len(history) < args.history:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            history.append(env.get_snapshot())
            done = terminated or truncated

        if len(history) >= args.history:
            break

    stable_index = relative_stabilization_index(history)

    env.close()

    return history, stable_index


def play_ppo(args) -> None:
    PPO, _, _ = require_sb3()
    render_env = PongStabilizationEnv(
        case=args.case,
        render_mode="human",
        max_steps=args.max_steps,
    )
    model = PPO.load(model_path(args.model), env=render_env)
    replay_seed = args.seed
    print("Precomputing visual replay...")
    history, stable_index = generate_full_replay(args, model, replay_seed)
    print(f"Replay ready. Frames: {len(history)}")
    render_env._ensure_pygame()
    pg = render_env.pg
    cursor = 0
    paused = False
    dragging_slider = False
    show_controls = True
    running = True

    while running:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False
            elif event.type == pg.KEYDOWN:
                if event.key == pg.K_ESCAPE:
                    running = False
                elif event.key == pg.K_SPACE:
                    paused = not paused
                elif event.key == pg.K_LEFT:
                    paused = True
                    cursor = max(0, cursor - 1)
                elif event.key == pg.K_RIGHT:
                    paused = True
                    cursor = min(len(history) - 1, cursor + 1)
                elif event.key == pg.K_HOME:
                    paused = True
                    cursor = 0
                elif event.key == pg.K_END:
                    paused = True
                    cursor = len(history) - 1
                elif event.key == pg.K_h:
                    show_controls = not show_controls
                elif event.key == pg.K_r:
                    if replay_seed is not None:
                        replay_seed += args.replay_episodes + 1
                    print("Precomputing new replay...")
                    history, stable_index = generate_full_replay(args, model, replay_seed)
                    print(f"Replay ready. Frames: {len(history)}")
                    pg.event.clear()
                    cursor = 0
                    paused = False
            elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if my >= COURT_Y + HEIGHT:
                    dragging_slider = True
                    paused = True
                    cursor = slider_index_from_mouse(mx, len(history))
            elif event.type == pg.MOUSEMOTION and dragging_slider:
                mx, _ = event.pos
                cursor = slider_index_from_mouse(mx, len(history))
            elif event.type == pg.MOUSEBUTTONUP and event.button == 1:
                dragging_slider = False

        if not paused:
            if cursor < len(history) - 1:
                cursor += 1
            else:
                paused = True

        snapshot = history[cursor]
        render_env.render(
            snapshot=snapshot,
            replay={
                "index": cursor,
                "length": len(history),
                "stable_index": stable_index,
                "history": history,
                "paused": paused,
            },
            show_controls=show_controls,
        )

    render_env.close()


# =========================================================
# Command line interface
# =========================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modified Pong PPO black-hole interception project without prediction shortcut"
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--train",
        action="store_true",
        help="train PPO (saves periodic checkpoints for later --plot-checkpoints)",
    )

    mode.add_argument(
        "--eval",
        dest="evaluate",
        action="store_true",
        help="evaluate PPO",
    )

    mode.add_argument(
        "--play",
        action="store_true",
        help="watch PPO replay in a Pygame window",
    )

    mode.add_argument(
        "--curves",
        action="store_true",
        help="train PPO from scratch and plot learning curves (slow)",
    )

    mode.add_argument(
        "--plot-checkpoints",
        action="store_true",
        help=(
            "evaluate checkpoints from a previous --train run and plot the "
            "learning curve without any retraining"
        ),
    )

    parser.add_argument(
        "--case",
        choices=["low", "medium", "high"],
        default="low",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="ppo_low",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=2000000,
    )

    # ------------------------------------------------------------------
    # Checkpoint options (used by --train and --plot-checkpoints)
    # ------------------------------------------------------------------

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="directory where training checkpoints are saved / read from",
    )

    parser.add_argument(
        "--checkpoint-freq",
        type=str,
        default="50k",
        help="how often to save a checkpoint during --train, e.g. 50k or 100k",
    )

    # ------------------------------------------------------------------
    # Learning-curve options (used by --curves and --plot-checkpoints)
    # ------------------------------------------------------------------

    parser.add_argument(
        "--curve-steps",
        type=str,
        default=DEFAULT_LEARNING_CURVE_STEPS,
        help="training budgets for --curves, for example: 250k,500k,1m",
    )

    parser.add_argument(
        "--curve-eval-every",
        type=str,
        default="50k",
        help="how often to evaluate while training the curve (--curves only)",
    )

    parser.add_argument(
        "--curve-eval-episodes",
        type=int,
        default=50,
        help="episodes used for each evaluation point",
    )

    parser.add_argument(
        "--curve-metric",
        choices=[
            "average_reward",
            "average_successful_hits",
            "hit_rate",
            "multi_hit_rate",
            "average_target_error_pixels",
        ],
        default="average_reward",
        help="metric to plot on the learning curve",
    )

    parser.add_argument(
        "--curve-plot",
        type=str,
        default="learning_curves.png",
        help="PNG file where the learning-curve plot is saved",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=3000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for reproducibility",
    )

    parser.add_argument(
        "--history",
        type=int,
        default=30000,
        help="maximum number of frames stored for the visual replay slider",
    )

    parser.add_argument(
        "--replay-episodes",
        type=int,
        default=5,
        help="number of full episodes precomputed before visual replay opens",
    )

    return parser


def print_usage_examples() -> None:
    print("Copy-paste commands in this order:")
    print()

    print("1) Low case  — train once, plot from saved checkpoints")
    print("  python pong.py --train --steps 1000000 --case low --model ppo_low --seed 42")
    print("  python pong.py --plot-checkpoints --case low --model ppo_low --seed 42")
    print("  python pong.py --eval --episodes 300 --case low --model ppo_low --seed 42")
    print("  python pong.py --play --case low --model ppo_low --seed 42")
    print()

    print("2) Medium case")
    print("  python pong.py --train --steps 1000000 --case medium --model ppo_medium --seed 42")
    print("  python pong.py --plot-checkpoints --case medium --model ppo_medium --seed 42")
    print("  python pong.py --eval --episodes 300 --case medium --model ppo_medium --seed 42")
    print("  python pong.py --play --case medium --model ppo_medium --seed 42")
    print()

    print("3) High case")
    print("  python pong.py --train --steps 1000000 --case high --model ppo_high --seed 42")
    print("  python pong.py --plot-checkpoints --case high --model ppo_high --seed 42")
    print("  python pong.py --eval --episodes 300 --case high --model ppo_high --seed 42")
    print("  python pong.py --play --case high --model ppo_high --seed 42")
    print()

    print("Custom checkpoint frequency and output file:")
    print("  python pong.py --train --steps 1000000 --case low --model ppo_low --checkpoint-freq 100k")
    print("  python pong.py --plot-checkpoints --case low --model ppo_low --curve-plot my_plot.png")
    print()

    print("Old slow --curves mode (trains from scratch multiple times) still works:")
    print("  python pong.py --curves --case low --model ppo_curve --curve-steps 250k,500k,1m")
    print()

    print("Learning-curve plot is saved as: learning_curves.png")


def launch_popup_menu(parser: argparse.ArgumentParser):
    """
    Opens a small Tkinter menu when the script is started without command-line
    arguments. This lets you choose Train / Eval / Plot / Play without typing
    commands in the terminal.
    """
    try:
        import tkinter as tk
        from tkinter import messagebox
        from tkinter import ttk

    except Exception as exc:
        print("Could not open popup menu.")
        print(f"Reason: {exc}")
        print()
        print_usage_examples()
        return None

    root = tk.Tk()
    root.title("PPO Pong Menu")
    root.resizable(False, False)

    selected = {"args": None}

    mode_var = tk.StringVar(value="train")
    case_var = tk.StringVar(value="low")

    model_var = tk.StringVar(value="ppo_low")
    steps_var = tk.StringVar(value="1000000")
    episodes_var = tk.StringVar(value="300")
    eval_checkpoint_steps_var = tk.StringVar(value="")
    seed_var = tk.StringVar(value="42")
    max_steps_var = tk.StringVar(value="3000")

    checkpoint_dir_var = tk.StringVar(value="checkpoints")
    checkpoint_freq_var = tk.StringVar(value="50k")

    curve_eval_episodes_var = tk.StringVar(value="50")
    curve_metric_var = tk.StringVar(value="average_successful_hits")
    curve_plot_var = tk.StringVar(value="learning_curve_low.png")

    history_var = tk.StringVar(value="30000")
    replay_episodes_var = tk.StringVar(value="5")

    def update_defaults_from_case(*_):
        case = case_var.get()
        model_var.set(f"ppo_{case}")
        curve_plot_var.set(f"learning_curve_{case}.png")

    def parse_optional_seed(value: str):
        text = value.strip().lower()

        if text in {"", "none", "random"}:
            return None

        return int(text)

    def make_args():
        args = parser.parse_args([])

        mode = mode_var.get()

        args.train = mode == "train"
        args.evaluate = mode == "eval"
        args.play = mode == "play"
        args.curves = False
        args.plot_checkpoints = mode == "plot"

        args.case = case_var.get()
        args.model = model_var.get().strip() or f"ppo_{args.case}"

        args.steps = parse_step_value(steps_var.get())
        args.episodes = int(episodes_var.get())
        args.seed = parse_optional_seed(seed_var.get())
        args.max_steps = int(max_steps_var.get())

        args.checkpoint_dir = checkpoint_dir_var.get().strip() or "checkpoints"
        args.checkpoint_freq = checkpoint_freq_var.get().strip() or "50k"

        args.curve_eval_episodes = int(curve_eval_episodes_var.get())
        args.curve_metric = curve_metric_var.get()
        args.curve_plot = curve_plot_var.get().strip() or f"learning_curve_{args.case}.png"

        args.history = int(history_var.get())
        args.replay_episodes = int(replay_episodes_var.get())

        if args.evaluate:
            raw = eval_checkpoint_steps_var.get().strip()
            if raw:
                step_num = parse_step_value(raw)
                checkpoint_dir = checkpoint_dir_var.get().strip() or "checkpoints"
                prefix = os.path.basename(args.model)
                args.model = os.path.join(
                    checkpoint_dir, f"{prefix}_{step_num}_steps"
                )

        return args

    def start_selected_mode():
        try:
            selected["args"] = make_args()
        except Exception as exc:
            messagebox.showerror("Invalid setting", f"Fix this value first:\n\n{exc}")
            return

        root.destroy()

    def cancel():
        selected["args"] = None
        root.destroy()

    def add_entry(parent, row, label, variable, width=18):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=1, sticky="ew", padx=(10, 0), pady=3)
        return entry

    def hide_frame(frame):
        frame.grid_remove()

    def show_frame(frame, row):
        frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 0))

    def update_help_text(*_):
        mode = mode_var.get()

        if mode == "train":
            help_text.set(
                "Train saves a final model and checkpoints. It does not make a learning-curve plot."
            )
        elif mode == "eval":
            help_text.set(
                "Eval tests the final saved model only. Use this for your final reported performance."
            )
        elif mode == "plot":
            help_text.set(
                "Plot loads saved checkpoints and creates the learning curve. The metric is fixed to average_successful_hits."
            )
        elif mode == "play":
            help_text.set("Play opens the visual replay window for the saved model.")

    def update_visible_sections(*_):
        mode = mode_var.get()

        for frame in (common_frame, train_frame, eval_frame, plot_frame, play_frame):
            hide_frame(frame)

        row = 0
        show_frame(common_frame, row)
        row += 1

        if mode == "train":
            show_frame(train_frame, row)
        elif mode == "eval":
            show_frame(eval_frame, row)
        elif mode == "plot":
            show_frame(plot_frame, row)
        elif mode == "play":
            show_frame(play_frame, row)

        update_help_text()

    root.protocol("WM_DELETE_WINDOW", cancel)

    outer = ttk.Frame(root, padding=16)
    outer.grid(row=0, column=0, sticky="nsew")

    title = ttk.Label(
        outer,
        text="PPO Pong Black-Hole Project",
        font=("Segoe UI", 14, "bold"),
    )
    title.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

    mode_box = ttk.LabelFrame(outer, text="Choose what to run", padding=10)
    mode_box.grid(row=1, column=0, sticky="nsew", padx=(0, 10))

    modes = [
        ("Train", "train"),
        ("Eval", "eval"),
        ("Plot", "plot"),
        ("Play visual", "play"),
    ]

    for i, (label, value) in enumerate(modes):
        ttk.Radiobutton(
            mode_box,
            text=label,
            variable=mode_var,
            value=value,
            command=update_visible_sections,
        ).grid(row=i, column=0, sticky="w", pady=2)

    case_box = ttk.LabelFrame(outer, text="Difficulty", padding=10)
    case_box.grid(row=1, column=1, sticky="nsew")

    for i, case in enumerate(["low", "medium", "high"]):
        ttk.Radiobutton(
            case_box,
            text=case.title(),
            variable=case_var,
            value=case,
            command=update_defaults_from_case,
        ).grid(row=i, column=0, sticky="w", pady=2)

    settings_container = ttk.Frame(outer)
    settings_container.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(12, 0))
    settings_container.columnconfigure(0, weight=1)

    common_frame = ttk.LabelFrame(settings_container, text="Common settings", padding=10)
    common_frame.columnconfigure(1, weight=1)
    add_entry(common_frame, 0, "Model name", model_var)
    add_entry(common_frame, 1, "Seed", seed_var)
    add_entry(common_frame, 2, "Max steps per episode", max_steps_var)

    train_frame = ttk.LabelFrame(settings_container, text="Train settings", padding=10)
    train_frame.columnconfigure(1, weight=1)
    add_entry(train_frame, 0, "Training steps", steps_var)
    add_entry(train_frame, 1, "Checkpoint folder", checkpoint_dir_var)
    add_entry(train_frame, 2, "Checkpoint frequency", checkpoint_freq_var)

    eval_frame = ttk.LabelFrame(settings_container, text="Eval settings", padding=10)
    eval_frame.columnconfigure(1, weight=1)
    add_entry(eval_frame, 0, "Eval episodes", episodes_var)
    add_entry(eval_frame, 1, "Checkpoint step (blank = final)", eval_checkpoint_steps_var)

    plot_frame = ttk.LabelFrame(settings_container, text="Plot settings", padding=10)
    plot_frame.columnconfigure(1, weight=1)
    add_entry(plot_frame, 0, "Plot file", curve_plot_var)
    add_entry(plot_frame, 1, "Curve eval episodes", curve_eval_episodes_var)
    add_entry(plot_frame, 2, "Checkpoint folder", checkpoint_dir_var)

    play_frame = ttk.LabelFrame(settings_container, text="Play settings", padding=10)
    play_frame.columnconfigure(1, weight=1)
    add_entry(play_frame, 0, "Replay frames", history_var)
    add_entry(play_frame, 1, "Replay episodes", replay_episodes_var)

    help_text = tk.StringVar()
    help_label = ttk.Label(
        outer,
        textvariable=help_text,
        wraplength=460,
        foreground="#555555",
    )
    help_label.grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))

    buttons = ttk.Frame(outer)
    buttons.grid(row=4, column=0, columnspan=2, sticky="e", pady=(14, 0))

    ttk.Button(buttons, text="Cancel", command=cancel).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(buttons, text="Start", command=start_selected_mode).grid(row=0, column=1)

    # Curve metric is fixed so the popup stays simple.
    curve_metric_var.set("average_successful_hits")

    update_visible_sections()
    root.mainloop()

    return selected["args"]


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not (args.train or args.evaluate or args.play or args.curves or args.plot_checkpoints):
        args = launch_popup_menu(parser)

        if args is None:
            return

    if args.train:
        train_ppo(args)

    elif args.evaluate:
        evaluate_ppo(args)

    elif args.play:
        play_ppo(args)

    elif args.curves:
        compare_learning_curves(args)

    elif args.plot_checkpoints:
        plot_from_checkpoints(args)


if __name__ == "__main__":
    main()
