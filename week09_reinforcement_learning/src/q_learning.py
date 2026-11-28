# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
"""Tabular Q-learning agent, evaluation, and random baseline for the warehouse MDP."""

from __future__ import annotations

from typing import Any

import numpy as np

from week09_reinforcement_learning.src.env import (
    DEFAULT_GOAL,
    DEFAULT_START,
    GAMMA,
    MAX_STEPS,
    NUM_ACTIONS,
    NUM_CELLS,
    SingleRobotWarehouseEnv,
    pos_to_index,
    rollout_single_robot_policy,
)


def create_q_table(num_states: int = NUM_CELLS, num_actions: int = NUM_ACTIONS) -> np.ndarray:
    """Create a zero-initialized Q-table of shape (25, 5)."""
    return np.zeros((num_states, num_actions), dtype=np.float64)


def linear_epsilon(
    step_idx: int,
    decay_steps: int,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
) -> float:
    """Linearly interpolate epsilon from eps_start to eps_end over decay_steps."""
    if decay_steps <= 0:
        return float(eps_end)
    fraction = min(1.0, max(0.0, float(step_idx) / float(decay_steps)))
    return float(eps_start + fraction * (eps_end - eps_start))


def select_epsilon_greedy_action(
    q_values: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
    random_tie_break: bool = True,
) -> int:
    """Select an action using epsilon-greedy exploration.

    During training, ties among maximal Q-values are broken uniformly at random.
    During greedy evaluation (random_tie_break=False), ties are broken deterministically
    by choosing the lowest action index.
    """
    if epsilon > 0.0 and float(rng.random()) < epsilon:
        return int(rng.integers(0, len(q_values)))
    max_val = np.max(q_values)
    best_actions = np.flatnonzero(q_values == max_val)
    if random_tie_break and len(best_actions) > 1:
        return int(rng.choice(best_actions))
    return int(best_actions[0])


def compute_td_target(
    reward: float,
    next_q_values: np.ndarray,
    terminated: bool,
    gamma: float = GAMMA,
    truncated: bool = False,
) -> float:
    """Compute the one-step Q-learning TD target.

    Only true task termination (terminated=True) suppresses the bootstrap term
    gamma * max_a' Q(s', a'). Truncation stops the rollout without suppressing bootstrap.
    """
    _ = truncated
    if terminated:
        return float(reward)
    return float(reward + gamma * float(np.max(next_q_values)))


def q_learning_update(
    q_table: np.ndarray,
    state_idx: int,
    action: int,
    reward: float,
    next_state_idx: int,
    terminated: bool,
    alpha: float = 0.2,
    gamma: float = GAMMA,
    truncated: bool = False,
) -> tuple[float, float]:
    """Perform one tabular Q-learning update in-place and return (td_target, new_q)."""
    target = compute_td_target(
        reward=reward,
        next_q_values=q_table[next_state_idx],
        terminated=terminated,
        gamma=gamma,
        truncated=truncated,
    )
    old_q = float(q_table[state_idx, action])
    new_q = old_q + alpha * (target - old_q)
    q_table[state_idx, action] = new_q
    return float(target), float(new_q)


def moving_average(values: list[float] | list[int], window: int = 50) -> list[float]:
    """Compute trailing moving average with window size capped at prefix length."""
    if window <= 0:
        raise ValueError("window must be positive.")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return []
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    result: list[float] = []
    for idx in range(len(arr)):
        start_idx = max(0, idx - window + 1)
        count = idx - start_idx + 1
        result.append(float((cumsum[idx + 1] - cumsum[start_idx]) / count))
    return result


def train_q_learning(
    num_episodes: int = 1500,
    alpha: float = 0.2,
    gamma: float = GAMMA,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_episodes: int = 1200,
    seed: int = 7,
    max_steps: int = MAX_STEPS,
    start: tuple[int, int] = DEFAULT_START,
    goal: tuple[int, int] = DEFAULT_GOAL,
    moving_avg_window: int = 50,
) -> dict[str, Any]:
    """Train a tabular Q-learning agent on the single-robot warehouse environment."""
    rng = np.random.default_rng(seed)
    env = SingleRobotWarehouseEnv(start=start, goal=goal, max_steps=max_steps)
    q_table = create_q_table()
    episodes: list[dict[str, Any]] = []

    for episode_idx in range(num_episodes):
        epsilon = linear_epsilon(
            step_idx=episode_idx,
            decay_steps=eps_decay_episodes,
            eps_start=eps_start,
            eps_end=eps_end,
        )
        state = env.reset()
        ep_return = 0.0
        invalid_moves = 0
        steps = 0
        goal_reached = False
        timeout = False

        while True:
            state_idx = pos_to_index(state)
            action = select_epsilon_greedy_action(
                q_values=q_table[state_idx],
                epsilon=epsilon,
                rng=rng,
                random_tie_break=True,
            )
            next_state, reward, terminated, truncated, info = env.step(action)
            next_state_idx = pos_to_index(next_state)

            # Update using next_state taken before reset; bootstrap on truncation only.
            q_learning_update(
                q_table=q_table,
                state_idx=state_idx,
                action=action,
                reward=reward,
                next_state_idx=next_state_idx,
                terminated=terminated,
                alpha=alpha,
                gamma=gamma,
                truncated=truncated,
            )

            ep_return += reward
            steps += 1
            if info["invalid_move"]:
                invalid_moves += 1

            state = next_state
            if terminated or truncated:
                goal_reached = bool(terminated)
                timeout = bool(truncated)
                break

        episodes.append(
            {
                "episode": episode_idx,
                "return": float(ep_return),
                "goal_reached": goal_reached,
                "timeout": timeout,
                "epsilon": float(epsilon),
                "invalid_moves": int(invalid_moves),
                "steps": int(steps),
            }
        )

    returns = [ep["return"] for ep in episodes]
    successes = [1.0 if ep["goal_reached"] else 0.0 for ep in episodes]

    return {
        "config": {
            "num_episodes": num_episodes,
            "alpha": alpha,
            "gamma": gamma,
            "eps_start": eps_start,
            "eps_end": eps_end,
            "eps_decay_episodes": eps_decay_episodes,
            "seed": seed,
            "max_steps": max_steps,
            "start": list(start),
            "goal": list(goal),
            "moving_avg_window": moving_avg_window,
        },
        "episodes": episodes,
        "moving_avg_window": moving_avg_window,
        "moving_avg_return": moving_average(returns, window=moving_avg_window),
        "moving_avg_success": moving_average(successes, window=moving_avg_window),
        "total_goal_reached": int(sum(1 for ep in episodes if ep["goal_reached"])),
        "total_timeouts": int(sum(1 for ep in episodes if ep["timeout"])),
        "total_invalid_moves": int(sum(ep["invalid_moves"] for ep in episodes)),
        "q_table": q_table,
    }


def evaluate_greedy_q_policy(
    q_table: np.ndarray,
    start: tuple[int, int] = DEFAULT_START,
    goal: tuple[int, int] = DEFAULT_GOAL,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Evaluate a learned Q-table greedily with no exploration, no updates, and fixed ties."""
    rng = np.random.default_rng(0)

    def _select(state: tuple[int, int]) -> int:
        return select_epsilon_greedy_action(
            q_values=q_table[pos_to_index(state)],
            epsilon=0.0,
            rng=rng,
            random_tie_break=False,
        )

    return rollout_single_robot_policy(_select, start=start, goal=goal, max_steps=max_steps)


def run_random_policy_baseline(
    num_episodes: int = 100,
    seed: int = 7,
    start: tuple[int, int] = DEFAULT_START,
    goal: tuple[int, int] = DEFAULT_GOAL,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Run a uniformly random action baseline on the single-robot warehouse."""
    rng = np.random.default_rng(seed)
    env = SingleRobotWarehouseEnv(start=start, goal=goal, max_steps=max_steps)
    episodes: list[dict[str, Any]] = []
    successful_steps: list[int] = []

    for episode_idx in range(num_episodes):
        env.reset()
        ep_return = 0.0
        invalid_moves = 0
        steps = 0
        goal_reached = False
        timeout = False

        while True:
            action = int(rng.integers(0, NUM_ACTIONS))
            _, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            steps += 1
            if info["invalid_move"]:
                invalid_moves += 1
            if terminated or truncated:
                goal_reached = bool(terminated)
                timeout = bool(truncated)
                break

        if goal_reached:
            successful_steps.append(steps)

        episodes.append(
            {
                "episode": episode_idx,
                "return": float(ep_return),
                "goal_reached": goal_reached,
                "timeout": timeout,
                "invalid_moves": int(invalid_moves),
                "steps": int(steps),
            }
        )

    goal_count = len(successful_steps)
    timeout_count = sum(1 for ep in episodes if ep["timeout"])
    total_invalid = sum(ep["invalid_moves"] for ep in episodes)
    mean_steps = (
        float(np.mean(successful_steps)) if successful_steps else None
    )

    return {
        "seed": seed,
        "num_episodes": num_episodes,
        "start": list(start),
        "goal": list(goal),
        "max_steps": max_steps,
        "goal_reached_count": int(goal_count),
        "success_fraction": float(goal_count / num_episodes),
        "timeout_count": int(timeout_count),
        "timeout_fraction": float(timeout_count / num_episodes),
        "mean_steps_successful": mean_steps,
        "total_invalid_moves": int(total_invalid),
        "mean_invalid_moves": float(total_invalid / num_episodes),
        "mean_return": float(np.mean([ep["return"] for ep in episodes])),
        "episodes": episodes,
    }
