# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
"""Single-robot 5x5 warehouse environment and shared grid geometry helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

GRID_ROWS = 5
GRID_COLS = 5
NUM_CELLS = GRID_ROWS * GRID_COLS
OBSTACLES: frozenset[tuple[int, int]] = frozenset({(0, 2), (1, 2), (3, 2), (4, 2)})
DEFAULT_START: tuple[int, int] = (2, 0)
DEFAULT_GOAL: tuple[int, int] = (2, 4)
MAX_STEPS = 40
GAMMA = 0.95

ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_WAIT = 4
NUM_ACTIONS = 5

ACTION_NAMES: tuple[str, ...] = ("up", "down", "left", "right", "wait")
ACTION_DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))


def is_valid_cell(pos: tuple[int, int]) -> bool:
    """Return True if pos lies inside the 5x5 grid and is not an obstacle."""
    r, c = pos
    return 0 <= r < GRID_ROWS and 0 <= c < GRID_COLS and pos not in OBSTACLES


def validate_free_cell(pos: tuple[int, int]) -> tuple[int, int]:
    """Validate that pos is an in-bounds, obstacle-free cell."""
    r, c = int(pos[0]), int(pos[1])
    cell = (r, c)
    if not is_valid_cell(cell):
        raise ValueError(f"Position {cell} is out of bounds or an obstacle.")
    return cell


def pos_to_index(pos: tuple[int, int]) -> int:
    """Map grid coordinate (r, c) to flat table index 5*r + c."""
    r, c = validate_free_cell(pos)
    return GRID_COLS * r + c


def index_to_pos(index: int) -> tuple[int, int]:
    """Map flat table index in [0, 24] back to (r, c)."""
    if not 0 <= index < NUM_CELLS:
        raise ValueError(f"State index {index} out of range [0, {NUM_CELLS - 1}].")
    return divmod(int(index), GRID_COLS)


def pos_to_one_hot(pos: tuple[int, int]) -> np.ndarray:
    """Encode a grid coordinate (r, c) as a length-25 float32 one-hot vector."""
    vec = np.zeros(NUM_CELLS, dtype=np.float32)
    vec[pos_to_index(pos)] = 1.0
    return vec


def propose_single_move(pos: tuple[int, int], action: int) -> tuple[tuple[int, int], bool]:
    """Compute next position and invalid-move flag for one robot action.

    Waiting is valid and leaves the robot in place. Attempting to move into a
    grid boundary or obstacle leaves the robot at its current cell and flags
    an invalid move.
    """
    if not 0 <= action < NUM_ACTIONS:
        raise ValueError(f"Invalid action {action}; expected integer in 0..{NUM_ACTIONS - 1}.")
    if action == ACTION_WAIT:
        return pos, False
    dr, dc = ACTION_DELTAS[action]
    candidate = (pos[0] + dr, pos[1] + dc)
    if is_valid_cell(candidate):
        return candidate, False
    return pos, True


class SingleRobotWarehouseEnv:
    """Deterministic single-robot 5x5 two-room warehouse MDP environment."""

    state_dim: int = NUM_CELLS
    action_dim: int = NUM_ACTIONS

    def __init__(
        self,
        start: tuple[int, int] = DEFAULT_START,
        goal: tuple[int, int] = DEFAULT_GOAL,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.start = validate_free_cell(start)
        self.goal = validate_free_cell(goal)
        if max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        self.max_steps = int(max_steps)
        self.pos: tuple[int, int] = self.start
        self.steps: int = 0

    def reset(self, start: tuple[int, int] | None = None) -> tuple[int, int]:
        """Reset episode state to start (or custom free cell) and zero step counter."""
        self.pos = validate_free_cell(start) if start is not None else self.start
        self.steps = 0
        return self.pos

    def set_position(self, pos: tuple[int, int], steps: int = 0) -> tuple[int, int]:
        """Explicit test-mode helper to place the robot at a valid cell without training."""
        if steps < 0:
            raise ValueError("steps must be non-negative.")
        self.pos = validate_free_cell(pos)
        self.steps = int(steps)
        return self.pos

    def encode_state(self, pos: tuple[int, int] | None = None) -> np.ndarray:
        """Encode current or specified position as a 25-dim float32 one-hot vector."""
        target = self.pos if pos is None else pos
        return pos_to_one_hot(target)

    def step(self, action: int) -> tuple[tuple[int, int], float, bool, bool, dict[str, Any]]:
        """Execute one action and return (next_state, reward, terminated, truncated, info).

        Does not auto-reset so callers observe the exact next_state prior to reset.
        """
        old_pos = self.pos
        next_pos, invalid_move = propose_single_move(old_pos, action)
        self.pos = next_pos
        self.steps += 1

        goal_reached = next_pos == self.goal
        if goal_reached:
            reward = 10.0
        elif invalid_move:
            reward = -1.0
        else:
            reward = -0.1

        terminated = goal_reached
        truncated = (not terminated) and (self.steps >= self.max_steps)
        info: dict[str, Any] = {
            "old_pos": old_pos,
            "action": int(action),
            "action_name": ACTION_NAMES[int(action)],
            "invalid_move": invalid_move,
            "goal_reached": goal_reached,
            "steps": self.steps,
        }
        return next_pos, float(reward), terminated, truncated, info


def inspect_single_step(
    pos: tuple[int, int],
    action: int,
    goal: tuple[int, int] = DEFAULT_GOAL,
    steps: int = 0,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Run a single non-training inspection transition from a manually set position."""
    env = SingleRobotWarehouseEnv(start=pos, goal=goal, max_steps=max_steps)
    env.set_position(pos, steps=steps)
    next_pos, reward, terminated, truncated, info = env.step(action)
    return {
        "start_pos": list(pos),
        "action": int(action),
        "action_name": ACTION_NAMES[int(action)],
        "next_pos": list(next_pos),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "invalid_move": bool(info["invalid_move"]),
        "steps": int(info["steps"]),
    }


def rollout_single_robot_policy(
    action_fn: Callable[[tuple[int, int]], int],
    start: tuple[int, int] = DEFAULT_START,
    goal: tuple[int, int] = DEFAULT_GOAL,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Roll out a deterministic single-robot policy without learning updates."""
    env = SingleRobotWarehouseEnv(start=start, goal=goal, max_steps=max_steps)
    state = env.reset()
    trajectory: list[list[int]] = [list(state)]
    actions: list[int] = []
    action_names: list[str] = []
    ep_return = 0.0
    invalid_moves = 0
    goal_reached = False
    timeout = False

    while True:
        action = int(action_fn(state))
        next_state, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        action_names.append(ACTION_NAMES[action])
        trajectory.append(list(next_state))
        ep_return += reward
        if info["invalid_move"]:
            invalid_moves += 1
        state = next_state
        if terminated or truncated:
            goal_reached = bool(terminated)
            timeout = bool(truncated)
            break

    return {
        "start": list(start),
        "goal": list(goal),
        "trajectory": trajectory,
        "actions": actions,
        "action_names": action_names,
        "length": len(actions),
        "goal_reached": goal_reached,
        "timeout": timeout,
        "invalid_moves": int(invalid_moves),
        "return": float(ep_return),
    }
