# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
"""PyTorch Deep Q-Network (DQN) implementation for single-robot and two-robot control."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from week09_reinforcement_learning.src.env import (
    ACTION_NAMES,
    GAMMA,
    rollout_single_robot_policy,
)
from week09_reinforcement_learning.src.q_learning import linear_epsilon, moving_average
from week09_reinforcement_learning.src.two_robot_env import decode_joint_action


class QNetwork(nn.Module):
    """Feed-forward MLP estimating action Q-values: state_dim -> 64 -> 64 -> action_dim."""

    def __init__(self, state_dim: int = 25, action_dim: int = 5, hidden_dim: int = 64) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Return linear Q-value estimates for every action (no softmax)."""
        return self.net(states)


class ReplayBuffer:
    """Fixed-capacity FIFO circular replay buffer storing transitions as NumPy arrays."""

    def __init__(self, capacity: int = 20_000, state_dim: int = 25, seed: int = 7) -> None:
        if capacity <= 0:
            raise ValueError("ReplayBuffer capacity must be positive.")
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.bool_)
        self._ptr = 0
        self._size = 0
        self._py_rng = random.Random(seed)

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        """Store one transition (s, a, r, s', terminated) overwriting oldest when full."""
        idx = self._ptr
        self.states[idx] = state
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx] = next_state
        self.terminated[idx] = bool(terminated)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a uniform random minibatch without replacement as CPU tensors."""
        if batch_size <= 0 or batch_size > self._size:
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from buffer of size {self._size}."
            )
        indices = np.asarray(self._py_rng.sample(range(self._size), batch_size), dtype=np.int64)
        return (
            torch.from_numpy(self.states[indices].copy()),
            torch.from_numpy(self.actions[indices].copy()),
            torch.from_numpy(self.rewards[indices].copy()),
            torch.from_numpy(self.next_states[indices].copy()),
            torch.from_numpy(self.terminated[indices].copy()),
        )


def compute_dqn_loss(
    online_net: nn.Module,
    target_net: nn.Module,
    states: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float = GAMMA,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute MSE TD loss using gather on recorded actions and detached target values.

    Only true termination (terminated=True) sets (1 - d_i) = 0; truncated transitions
    keep d_i = 0 so they bootstrap with target_net(next_states).max(dim=1).values.
    """
    q_all = online_net(states)
    q_selected = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_max = target_net(next_states).max(dim=1).values
        not_done = 1.0 - terminated.to(dtype=torch.float32)
        targets = rewards + gamma * not_done * next_q_max

    loss = F.mse_loss(q_selected, targets)
    return loss, q_selected, targets


def select_dqn_action(
    online_net: nn.Module,
    state_vec: np.ndarray,
    action_dim: int,
    epsilon: float,
    rng: np.random.Generator,
    random_tie_break: bool = True,
) -> int:
    """Choose an action epsilon-greedily from Q-values predicted by online_net."""
    if epsilon > 0.0 and float(rng.random()) < epsilon:
        return int(rng.integers(0, action_dim))
    with torch.no_grad():
        state_tensor = torch.from_numpy(state_vec).unsqueeze(0)
        q_values = online_net(state_tensor).squeeze(0).cpu().numpy()
    max_val = np.max(q_values)
    best_actions = np.flatnonzero(q_values == max_val)
    if random_tie_break and len(best_actions) > 1:
        return int(rng.choice(best_actions))
    return int(best_actions[0])


def sync_target_network(online_net: nn.Module, target_net: nn.Module) -> None:
    """Copy parameters from online_net into target_net."""
    target_net.load_state_dict(online_net.state_dict())


def train_dqn(
    env: Any,
    total_steps: int = 12_000,
    seed: int = 7,
    lr: float = 0.001,
    gamma: float = GAMMA,
    buffer_capacity: int = 20_000,
    batch_size: int = 64,
    warmup_steps: int = 500,
    train_freq: int = 4,
    target_sync_freq: int = 250,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_fraction: float = 0.8,
    moving_avg_window: int = 50,
) -> dict[str, Any]:
    """Train a DQN agent on either SingleRobotWarehouseEnv or TwoRobotWarehouseEnv."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    online_net = QNetwork(state_dim=env.state_dim, action_dim=env.action_dim)
    target_net = QNetwork(state_dim=env.state_dim, action_dim=env.action_dim)
    sync_target_network(online_net, target_net)
    optimizer = torch.optim.Adam(online_net.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(
        capacity=buffer_capacity,
        state_dim=env.state_dim,
        seed=seed,
    )

    online_net.train()
    decay_steps = int(round(eps_decay_fraction * total_steps))
    env.reset()
    state_vec = env.encode_state()

    episodes: list[dict[str, Any]] = []
    loss_history: list[float] = []
    target_sync_updates: list[int] = []
    optimizer_updates = 0

    ep_return = 0.0
    ep_steps = 0
    ep_invalid = 0

    for env_step in range(1, total_steps + 1):
        epsilon = linear_epsilon(
            step_idx=env_step - 1,
            decay_steps=decay_steps,
            eps_start=eps_start,
            eps_end=eps_end,
        )
        action = select_dqn_action(
            online_net=online_net,
            state_vec=state_vec,
            action_dim=env.action_dim,
            epsilon=epsilon,
            rng=rng,
            random_tie_break=True,
        )
        next_state, reward, terminated, truncated, info = env.step(action)
        next_state_vec = env.encode_state(next_state)

        # Store transition using next_state taken before any reset.
        replay_buffer.push(
            state=state_vec,
            action=action,
            reward=reward,
            next_state=next_state_vec,
            terminated=terminated,
        )

        ep_return += reward
        ep_steps += 1
        if "invalid_moves" in info:
            ep_invalid += int(info["invalid_moves"])
        elif info.get("invalid_move", False):
            ep_invalid += 1

        if terminated or truncated:
            episodes.append(
                {
                    "episode": len(episodes),
                    "end_env_step": env_step,
                    "return": float(ep_return),
                    "goal_reached": bool(info.get("goal_reached", terminated)),
                    "collision": bool(info.get("collision", False)),
                    "timeout": bool(truncated),
                    "epsilon": float(epsilon),
                    "invalid_moves": int(ep_invalid),
                    "steps": int(ep_steps),
                }
            )
            env.reset()
            state_vec = env.encode_state()
            ep_return = 0.0
            ep_steps = 0
            ep_invalid = 0
        else:
            state_vec = next_state_vec

        if (
            env_step >= warmup_steps
            and env_step % train_freq == 0
            and len(replay_buffer) >= batch_size
        ):
            b_s, b_a, b_r, b_ns, b_term = replay_buffer.sample(batch_size)
            optimizer.zero_grad()
            loss, _, _ = compute_dqn_loss(
                online_net=online_net,
                target_net=target_net,
                states=b_s,
                actions=b_a,
                rewards=b_r,
                next_states=b_ns,
                terminated=b_term,
                gamma=gamma,
            )
            loss.backward()
            optimizer.step()
            optimizer_updates += 1
            loss_history.append(float(loss.item()))

            if optimizer_updates % target_sync_freq == 0:
                sync_target_network(online_net, target_net)
                target_sync_updates.append(optimizer_updates)

    returns = [ep["return"] for ep in episodes]
    successes = [1.0 if ep["goal_reached"] else 0.0 for ep in episodes]
    collisions = [1.0 if ep["collision"] else 0.0 for ep in episodes]

    return {
        "config": {
            "total_steps": total_steps,
            "seed": seed,
            "lr": lr,
            "gamma": gamma,
            "buffer_capacity": buffer_capacity,
            "batch_size": batch_size,
            "warmup_steps": warmup_steps,
            "train_freq": train_freq,
            "target_sync_freq": target_sync_freq,
            "eps_start": eps_start,
            "eps_end": eps_end,
            "eps_decay_fraction": eps_decay_fraction,
            "eps_decay_steps": decay_steps,
            "moving_avg_window": moving_avg_window,
            "state_dim": env.state_dim,
            "action_dim": env.action_dim,
        },
        "episodes": episodes,
        "completed_episodes": len(episodes),
        "optimizer_updates": optimizer_updates,
        "target_sync_updates": target_sync_updates,
        "loss_history": loss_history,
        "moving_avg_window": moving_avg_window,
        "moving_avg_return": moving_average(returns, window=moving_avg_window),
        "moving_avg_success": moving_average(successes, window=moving_avg_window),
        "moving_avg_collision": moving_average(collisions, window=moving_avg_window),
        "total_goal_reached": int(sum(1 for ep in episodes if ep["goal_reached"])),
        "total_collisions": int(sum(1 for ep in episodes if ep["collision"])),
        "total_timeouts": int(sum(1 for ep in episodes if ep["timeout"])),
        "total_invalid_moves": int(sum(ep["invalid_moves"] for ep in episodes)),
        "online_net": online_net,
        "target_net": target_net,
    }


def evaluate_greedy_dqn(
    online_net: QNetwork,
    env: Any,
    start: Any = None,
) -> dict[str, Any]:
    """Evaluate a trained DQN greedily (epsilon=0, no updates, deterministic ties)."""
    online_net.eval()
    rng = np.random.default_rng(0)
    is_two_robot = env.action_dim == 25

    if not is_two_robot:
        start_cell = env.start if start is None else start

        def _select_single(state_cell: tuple[int, int]) -> int:
            return select_dqn_action(
                online_net=online_net,
                state_vec=env.encode_state(state_cell),
                action_dim=env.action_dim,
                epsilon=0.0,
                rng=rng,
                random_tie_break=False,
            )

        return rollout_single_robot_policy(
            _select_single,
            start=start_cell,
            goal=env.goal,
            max_steps=env.max_steps,
        )

    state = env.reset(start=start) if start is not None else env.reset()

    # Two-robot evaluation
    pos_a, pos_b = state
    trajectory_a: list[list[int]] = [list(pos_a)]
    trajectory_b: list[list[int]] = [list(pos_b)]
    position_table: list[dict[str, Any]] = [
        {
            "step": 0,
            "pos_a": list(pos_a),
            "pos_b": list(pos_b),
            "action_a": None,
            "action_b": None,
            "joint_action": None,
            "reward": None,
            "collision": False,
            "invalid_moves": 0,
        }
    ]
    ep_return = 0.0
    invalid_moves = 0
    goal_reached = False
    collision = False
    timeout = False
    step_count = 0

    while True:
        state_vec = env.encode_state((pos_a, pos_b))
        joint_action = select_dqn_action(
            online_net=online_net,
            state_vec=state_vec,
            action_dim=env.action_dim,
            epsilon=0.0,
            rng=rng,
            random_tie_break=False,
        )
        act_a, act_b = decode_joint_action(joint_action)
        next_state, reward, terminated, truncated, info = env.step(joint_action)
        next_a, next_b = next_state
        step_count += 1
        ep_return += reward
        step_invalid = int(info["invalid_moves"])
        invalid_moves += step_invalid

        trajectory_a.append(list(next_a))
        trajectory_b.append(list(next_b))
        position_table.append(
            {
                "step": step_count,
                "pos_a": list(next_a),
                "pos_b": list(next_b),
                "action_a": ACTION_NAMES[act_a],
                "action_b": ACTION_NAMES[act_b],
                "joint_action": int(joint_action),
                "reward": float(reward),
                "collision": bool(info["collision"]),
                "invalid_moves": step_invalid,
            }
        )

        pos_a, pos_b = next_a, next_b
        if terminated or truncated:
            goal_reached = bool(info["goal_reached"])
            collision = bool(info["collision"])
            timeout = bool(truncated)
            break

    start_pair = (env.start_a, env.start_b) if start is None else start
    return {
        "start_a": list(start_pair[0]),
        "start_b": list(start_pair[1]),
        "goal_a": list(env.goal_a),
        "goal_b": list(env.goal_b),
        "trajectory_a": trajectory_a,
        "trajectory_b": trajectory_b,
        "position_table": position_table,
        "steps": step_count,
        "goal_reached": goal_reached,
        "collision": collision,
        "timeout": timeout,
        "invalid_moves": int(invalid_moves),
        "return": float(ep_return),
    }
