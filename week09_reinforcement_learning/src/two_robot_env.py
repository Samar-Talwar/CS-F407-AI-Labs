# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
"""Two-robot simultaneous-movement warehouse environment with collision handling."""

from __future__ import annotations

from typing import Any

import numpy as np

from week09_reinforcement_learning.src.env import (
    ACTION_NAMES,
    MAX_STEPS,
    NUM_ACTIONS,
    NUM_CELLS,
    pos_to_one_hot,
    propose_single_move,
    validate_free_cell,
)

DEFAULT_START_A: tuple[int, int] = (2, 0)
DEFAULT_GOAL_A: tuple[int, int] = (2, 4)
DEFAULT_START_B: tuple[int, int] = (2, 4)
DEFAULT_GOAL_B: tuple[int, int] = (2, 0)


def encode_joint_action(action_a: int, action_b: int) -> int:
    """Encode individual actions (aA, aB) in 0..4 into joint action j = 5*aA + aB."""
    if not (0 <= action_a < NUM_ACTIONS and 0 <= action_b < NUM_ACTIONS):
        raise ValueError(f"Actions ({action_a}, {action_b}) must be in 0..{NUM_ACTIONS - 1}.")
    return NUM_ACTIONS * int(action_a) + int(action_b)


def decode_joint_action(joint_action: int) -> tuple[int, int]:
    """Decode joint action j in 0..24 into (aA, aB) via divmod(j, 5)."""
    total_joint = NUM_ACTIONS * NUM_ACTIONS
    if not 0 <= joint_action < total_joint:
        raise ValueError(f"Joint action {joint_action} must be in 0..{total_joint - 1}.")
    return divmod(int(joint_action), NUM_ACTIONS)


def encode_joint_state(pos_a: tuple[int, int], pos_b: tuple[int, int]) -> np.ndarray:
    """Concatenate two 25-dim one-hot position vectors into a 50-dim float32 vector."""
    return np.concatenate([pos_to_one_hot(pos_a), pos_to_one_hot(pos_b)])


class TwoRobotWarehouseEnv:
    """Deterministic simultaneous-move two-robot warehouse environment."""

    state_dim: int = 2 * NUM_CELLS
    action_dim: int = NUM_ACTIONS * NUM_ACTIONS

    def __init__(
        self,
        start_a: tuple[int, int] = DEFAULT_START_A,
        goal_a: tuple[int, int] = DEFAULT_GOAL_A,
        start_b: tuple[int, int] = DEFAULT_START_B,
        goal_b: tuple[int, int] = DEFAULT_GOAL_B,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.start_a = validate_free_cell(start_a)
        self.goal_a = validate_free_cell(goal_a)
        self.start_b = validate_free_cell(start_b)
        self.goal_b = validate_free_cell(goal_b)
        if max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        self.max_steps = int(max_steps)
        self.pos_a: tuple[int, int] = self.start_a
        self.pos_b: tuple[int, int] = self.start_b
        self.steps: int = 0

    def reset(
        self,
        start: tuple[tuple[int, int], tuple[int, int]] | None = None,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Reset both robots to default or supplied starting cells."""
        if start is None:
            self.pos_a, self.pos_b = self.start_a, self.start_b
        else:
            pos_a, pos_b = validate_free_cell(start[0]), validate_free_cell(start[1])
            if pos_a == pos_b:
                raise ValueError("Robots cannot start in the same cell.")
            self.pos_a, self.pos_b = pos_a, pos_b
        self.steps = 0
        return (self.pos_a, self.pos_b)

    def set_positions(
        self,
        pos_a: tuple[int, int],
        pos_b: tuple[int, int],
        steps: int = 0,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Explicit test-mode helper to place both robots at valid free cells."""
        if steps < 0:
            raise ValueError("steps must be non-negative.")
        cell_a = validate_free_cell(pos_a)
        cell_b = validate_free_cell(pos_b)
        if cell_a == cell_b:
            raise ValueError("Robots cannot be initialized in the same cell.")
        self.pos_a = cell_a
        self.pos_b = cell_b
        self.steps = int(steps)
        return (self.pos_a, self.pos_b)

    def encode_state(
        self,
        state: tuple[tuple[int, int], tuple[int, int]] | None = None,
    ) -> np.ndarray:
        """Encode joint state (pos_a, pos_b) as a length-50 float32 vector."""
        if state is None:
            return encode_joint_state(self.pos_a, self.pos_b)
        return encode_joint_state(state[0], state[1])

    def _detect_collision(
        self,
        old_a: tuple[int, int],
        old_b: tuple[int, int],
        prop_a: tuple[int, int],
        prop_b: tuple[int, int],
    ) -> tuple[bool, bool]:
        """Return (same_cell_collision, swap_collision) from old and proposed cells."""
        same_cell = prop_a == prop_b
        swap = (prop_a == old_b) and (prop_b == old_a)
        return same_cell, swap

    def step(
        self,
        joint_action: int,
    ) -> tuple[tuple[tuple[int, int], tuple[int, int]], float, bool, bool, dict[str, Any]]:
        """Execute simultaneous actions and return step transition tuple.

        Rules:
        - Proposed moves are computed from the same old state.
        - A robot already at its goal stays regardless of its requested action.
        - Invalid obstacle/boundary moves for non-goal robots become stays and increment b.
        - Same-cell or swap collisions retain old positions, reward -10, and terminate.
        - Otherwise r = -0.1 - b + 5*k + 5*I, terminating when both robots are at goal.
        """
        action_a, action_b = decode_joint_action(joint_action)
        old_a, old_b = self.pos_a, self.pos_b
        a_was_at_goal = old_a == self.goal_a
        b_was_at_goal = old_b == self.goal_b

        if a_was_at_goal:
            prop_a, invalid_a = old_a, False
        else:
            prop_a, invalid_a = propose_single_move(old_a, action_a)

        if b_was_at_goal:
            prop_b, invalid_b = old_b, False
        else:
            prop_b, invalid_b = propose_single_move(old_b, action_b)

        same_cell_collision, swap_collision = self._detect_collision(old_a, old_b, prop_a, prop_b)
        collision = same_cell_collision or swap_collision

        self.steps += 1
        invalid_moves = int(invalid_a) + int(invalid_b)

        if collision:
            self.pos_a, self.pos_b = old_a, old_b
            reward = -10.0
            terminated = True
            truncated = False
            both_at_goal = False
            newly_arrived = 0
        else:
            self.pos_a, self.pos_b = prop_a, prop_b
            newly_a = (not a_was_at_goal) and (prop_a == self.goal_a)
            newly_b = (not b_was_at_goal) and (prop_b == self.goal_b)
            newly_arrived = int(newly_a) + int(newly_b)
            both_at_goal = (prop_a == self.goal_a) and (prop_b == self.goal_b)
            reward = (
                -0.1
                - float(invalid_moves)
                + 5.0 * float(newly_arrived)
                + 5.0 * float(int(both_at_goal))
            )
            terminated = both_at_goal
            truncated = (not terminated) and (self.steps >= self.max_steps)

        info: dict[str, Any] = {
            "old_a": old_a,
            "old_b": old_b,
            "prop_a": prop_a,
            "prop_b": prop_b,
            "action_a": action_a,
            "action_b": action_b,
            "action_a_name": ACTION_NAMES[action_a],
            "action_b_name": ACTION_NAMES[action_b],
            "collision": collision,
            "same_cell_collision": same_cell_collision,
            "swap_collision": swap_collision,
            "goal_reached": both_at_goal,
            "newly_arrived": newly_arrived,
            "invalid_moves": invalid_moves,
            "invalid_a": invalid_a,
            "invalid_b": invalid_b,
            "steps": self.steps,
        }
        return (self.pos_a, self.pos_b), float(reward), terminated, truncated, info


def inspect_two_robot_step(
    pos_a: tuple[int, int],
    pos_b: tuple[int, int],
    action_a: int,
    action_b: int,
) -> dict[str, Any]:
    """Run one non-training inspection step for two robots from explicit positions."""
    env = TwoRobotWarehouseEnv()
    env.set_positions(pos_a, pos_b)
    joint_action = encode_joint_action(action_a, action_b)
    next_state, reward, terminated, truncated, info = env.step(joint_action)
    return {
        "old_a": list(pos_a),
        "old_b": list(pos_b),
        "action_a": ACTION_NAMES[action_a],
        "action_b": ACTION_NAMES[action_b],
        "next_a": list(next_state[0]),
        "next_b": list(next_state[1]),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "collision": bool(info["collision"]),
        "same_cell_collision": bool(info["same_cell_collision"]),
        "swap_collision": bool(info["swap_collision"]),
        "invalid_moves": int(info["invalid_moves"]),
        "newly_arrived": int(info["newly_arrived"]),
        "goal_reached": bool(info["goal_reached"]),
    }
