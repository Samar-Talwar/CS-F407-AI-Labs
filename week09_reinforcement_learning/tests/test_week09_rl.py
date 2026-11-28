# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
"""Comprehensive tests, independent oracles, and mutation tests for Week 9 RL."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest
import torch

import week09_reinforcement_learning.src.dqn as dqn_module
import week09_reinforcement_learning.src.q_learning as q_learning_module
from week09_reinforcement_learning.src.dqn import (
    QNetwork,
    ReplayBuffer,
    compute_dqn_loss,
    evaluate_greedy_dqn,
    train_dqn,
)
from week09_reinforcement_learning.src.env import (
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_UP,
    ACTION_WAIT,
    DEFAULT_GOAL,
    GAMMA,
    GRID_COLS,
    GRID_ROWS,
    OBSTACLES,
    SingleRobotWarehouseEnv,
    inspect_single_step,
    pos_to_index,
)
from week09_reinforcement_learning.src.q_learning import (
    evaluate_greedy_q_policy,
    q_learning_update,
    run_random_policy_baseline,
    train_q_learning,
)
from week09_reinforcement_learning.src.two_robot_env import (
    TwoRobotWarehouseEnv,
    decode_joint_action,
    encode_joint_action,
    inspect_two_robot_step,
)


def _independent_bfs_shortest_path_length(
    start: tuple[int, int],
    goal: tuple[int, int],
) -> int:
    """Independent BFS oracle in the test file (never imported by src/)."""
    obstacles = {(0, 2), (1, 2), (3, 2), (4, 2)}
    queue: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
    visited = {start}
    deltas = ((-1, 0), (1, 0), (0, -1), (0, 1))

    while queue:
        (r, c), dist = queue.popleft()
        if (r, c) == goal:
            return dist
        for dr, dc in deltas:
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if 0 <= nr < 5 and 0 <= nc < 5 and nxt not in obstacles and nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, dist + 1))
    raise AssertionError(f"No path from {start} to {goal}")


def _independent_value_iteration_oracle(
    goal: tuple[int, int] = (2, 4),
    gamma: float = 0.95,
    tol: float = 1e-10,
) -> tuple[np.ndarray, dict[tuple[int, int], int]]:
    """Independent Value Iteration oracle on the single-robot warehouse MDP."""
    obstacles = {(0, 2), (1, 2), (3, 2), (4, 2)}
    deltas = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))
    free_cells = [
        (r, c)
        for r in range(5)
        for c in range(5)
        if (r, c) not in obstacles
    ]
    values = np.zeros((5, 5), dtype=np.float64)

    while True:
        delta = 0.0
        next_values = values.copy()
        for r, c in free_cells:
            if (r, c) == goal:
                continue
            q_list: list[float] = []
            for a_idx, (dr, dc) in enumerate(deltas):
                if a_idx == 4:
                    nr, nc, invalid = r, c, False
                else:
                    cand = (r + dr, c + dc)
                    if 0 <= cand[0] < 5 and 0 <= cand[1] < 5 and cand not in obstacles:
                        nr, nc, invalid = cand[0], cand[1], False
                    else:
                        nr, nc, invalid = r, c, True
                if (nr, nc) == goal:
                    q_val = 10.0
                elif invalid:
                    q_val = -1.0 + gamma * values[nr, nc]
                else:
                    q_val = -0.1 + gamma * values[nr, nc]
                q_list.append(q_val)
            best_v = max(q_list)
            delta = max(delta, abs(best_v - values[r, c]))
            next_values[r, c] = best_v
        values = next_values
        if delta < tol:
            break

    optimal_steps: dict[tuple[int, int], int] = {}
    for start in free_cells:
        cur = start
        steps = 0
        while cur != goal and steps <= 40:
            r, c = cur
            best_a = 0
            best_q = -1e18
            for a_idx, (dr, dc) in enumerate(deltas):
                if a_idx == 4:
                    nr, nc, invalid = r, c, False
                else:
                    cand = (r + dr, c + dc)
                    if 0 <= cand[0] < 5 and 0 <= cand[1] < 5 and cand not in obstacles:
                        nr, nc, invalid = cand[0], cand[1], False
                    else:
                        nr, nc, invalid = r, c, True
                if (nr, nc) == goal:
                    q_val = 10.0
                elif invalid:
                    q_val = -1.0 + gamma * values[nr, nc]
                else:
                    q_val = -0.1 + gamma * values[nr, nc]
                if q_val > best_q + 1e-12:
                    best_q = q_val
                    best_a = a_idx
            dr, dc = deltas[best_a]
            cand = (r + dr, c + dc)
            if 0 <= cand[0] < 5 and 0 <= cand[1] < 5 and cand not in obstacles:
                cur = cand
            steps += 1
        optimal_steps[start] = steps
    return values, optimal_steps


def test_single_robot_five_sheet_cases() -> None:
    """Task 4: Verify all five explicit transition cases from the lab sheet."""
    c1 = inspect_single_step((0, 0), ACTION_UP)
    assert c1["next_pos"] == [0, 0]
    assert c1["reward"] == pytest.approx(-1.0)
    assert c1["terminated"] is False

    c2 = inspect_single_step((1, 1), ACTION_RIGHT)
    assert c2["next_pos"] == [1, 1]
    assert c2["reward"] == pytest.approx(-1.0)
    assert c2["terminated"] is False

    c3 = inspect_single_step((2, 1), ACTION_RIGHT)
    assert c3["next_pos"] == [2, 2]
    assert c3["reward"] == pytest.approx(-0.1)
    assert c3["terminated"] is False

    c4 = inspect_single_step((2, 1), ACTION_WAIT)
    assert c4["next_pos"] == [2, 1]
    assert c4["reward"] == pytest.approx(-0.1)
    assert c4["terminated"] is False

    c5 = inspect_single_step((2, 3), ACTION_RIGHT)
    assert c5["next_pos"] == [2, 4]
    assert c5["reward"] == pytest.approx(10.0)
    assert c5["terminated"] is True


def test_single_robot_truncation_at_40_steps_and_no_auto_reset() -> None:
    """Verify 40-step cutoff triggers truncation only and step returns next_state before reset."""
    env = SingleRobotWarehouseEnv()
    env.reset()
    env.set_position((2, 1))
    for step_num in range(1, 40):
        next_pos, reward, terminated, truncated, info = env.step(ACTION_WAIT)
        assert next_pos == (2, 1)
        assert reward == pytest.approx(-0.1)
        assert terminated is False
        assert truncated is False
        assert info["steps"] == step_num

    next_pos, reward, terminated, truncated, info = env.step(ACTION_WAIT)
    assert next_pos == (2, 1)
    assert env.pos == (2, 1)  # No internal auto-reset inside step()
    assert reward == pytest.approx(-0.1)
    assert terminated is False
    assert truncated is True
    assert info["steps"] == 40


def test_single_robot_all_boundaries_and_obstacles() -> None:
    """Verify every grid boundary and every obstacle cell rejects invalid moves."""
    env = SingleRobotWarehouseEnv()
    # Boundaries
    boundary_cases = [
        ((0, c), ACTION_UP) for c in range(GRID_COLS) if (0, c) not in OBSTACLES
    ] + [
        ((GRID_ROWS - 1, c), ACTION_DOWN)
        for c in range(GRID_COLS)
        if (GRID_ROWS - 1, c) not in OBSTACLES
    ] + [
        ((r, 0), ACTION_LEFT) for r in range(GRID_ROWS) if (r, 0) not in OBSTACLES
    ] + [
        ((r, GRID_COLS - 1), ACTION_RIGHT)
        for r in range(GRID_ROWS)
        if (r, GRID_COLS - 1) not in OBSTACLES and (r, GRID_COLS - 1) != DEFAULT_GOAL
    ]
    for pos, act in boundary_cases:
        env.set_position(pos)
        nxt, reward, term, trunc, info = env.step(act)
        assert nxt == pos
        assert reward == pytest.approx(-1.0)
        assert term is False
        assert trunc is False
        assert info["invalid_move"] is True

    # Every obstacle in {(0,2),(1,2),(3,2),(4,2)}
    for obs in OBSTACLES:
        with pytest.raises(ValueError):
            env.set_position(obs)
        left_cell = (obs[0], obs[1] - 1)
        right_cell = (obs[0], obs[1] + 1)
        for adj, act in ((left_cell, ACTION_RIGHT), (right_cell, ACTION_LEFT)):
            env.set_position(adj)
            nxt, reward, term, _, info = env.step(act)
            assert nxt == adj
            assert reward == pytest.approx(-1.0)
            assert term is False
            assert info["invalid_move"] is True


def test_bfs_shortest_path_oracle() -> None:
    """Verify independent BFS oracle shortest routes from (2,0) and (0,0)."""
    assert _independent_bfs_shortest_path_length((2, 0), (2, 4)) == 4
    assert _independent_bfs_shortest_path_length((0, 0), (2, 4)) == 6


def test_td_update_synthetic_cases() -> None:
    """Task 4: Verify hand-computed TD targets and updated Q values."""
    # Case 1: non-terminal (Q=0.4, r=1, max_next=2 -> target=2.9, new_Q=0.9)
    q1 = np.zeros((25, 5), dtype=np.float64)
    q1[0, 0] = 0.4
    q1[1, 2] = 2.0
    target1, new_q1 = q_learning_update(
        q_table=q1,
        state_idx=0,
        action=0,
        reward=1.0,
        next_state_idx=1,
        terminated=False,
        alpha=0.2,
        gamma=GAMMA,
        truncated=False,
    )
    assert target1 == pytest.approx(2.9)
    assert new_q1 == pytest.approx(0.9)

    # Case 2: terminal (r=5 -> target=5.0, new_Q=1.32)
    q2 = np.zeros((25, 5), dtype=np.float64)
    q2[0, 0] = 0.4
    q2[1, 2] = 2.0
    target2, new_q2 = q_learning_update(
        q_table=q2,
        state_idx=0,
        action=0,
        reward=5.0,
        next_state_idx=1,
        terminated=True,
        alpha=0.2,
        gamma=GAMMA,
        truncated=False,
    )
    assert target2 == pytest.approx(5.0)
    assert new_q2 == pytest.approx(1.32)

    # Case 3: truncated (r=1, max_next=2 -> bootstraps! target=2.9, new_Q=0.9)
    q3 = np.zeros((25, 5), dtype=np.float64)
    q3[0, 0] = 0.4
    q3[1, 2] = 2.0
    target3, new_q3 = q_learning_update(
        q_table=q3,
        state_idx=0,
        action=0,
        reward=1.0,
        next_state_idx=1,
        terminated=False,
        alpha=0.2,
        gamma=GAMMA,
        truncated=True,
    )
    assert target3 == pytest.approx(2.9)
    assert new_q3 == pytest.approx(0.9)


def test_qlearning_matches_value_iteration_oracle() -> None:
    """Verify Q-learning greedy policy matches independent Value Iteration & BFS optimal steps."""
    values, vi_steps = _independent_value_iteration_oracle()
    bfs_len = _independent_bfs_shortest_path_length((2, 0), (2, 4))
    assert vi_steps[(2, 0)] == bfs_len == 4

    res = train_q_learning(seed=7)
    q_table = res["q_table"]
    assert np.all(np.isfinite(q_table))
    eval_res = evaluate_greedy_q_policy(q_table)
    assert eval_res["goal_reached"] is True
    assert eval_res["timeout"] is False
    assert eval_res["invalid_moves"] == 0
    assert eval_res["length"] == vi_steps[(2, 0)]
    assert eval_res["trajectory"] == [[2, 0], [2, 1], [2, 2], [2, 3], [2, 4]]
    assert q_table[pos_to_index((2, 0)), ACTION_RIGHT] == pytest.approx(values[2, 0], abs=1e-2)


def test_random_policy_baseline_and_no_exploration_study() -> None:
    """Verify 100-episode random baseline accounting and zero-epsilon Q-learning runs."""
    rand_res = run_random_policy_baseline(num_episodes=100, seed=7)
    assert rand_res["num_episodes"] == 100
    assert rand_res["goal_reached_count"] + rand_res["timeout_count"] == 100
    assert 0.0 <= rand_res["success_fraction"] <= 1.0
    assert 0.0 <= rand_res["timeout_fraction"] <= 1.0
    assert rand_res["success_fraction"] + rand_res["timeout_fraction"] == pytest.approx(1.0)

    for seed in (7, 8):
        ne_res = train_q_learning(
            eps_start=0.0,
            eps_end=0.0,
            eps_decay_episodes=0,
            seed=seed,
        )
        assert np.all(np.isfinite(ne_res["q_table"]))
        assert len(ne_res["episodes"]) == 1500


def test_dqn_loss_targets_and_gather() -> None:
    """Task 6: Verify non-terminal/terminal/truncated DQN targets and recorded-action gather."""
    online_net = QNetwork(state_dim=25, action_dim=5)
    target_net = QNetwork(state_dim=25, action_dim=5)

    with torch.no_grad():
        for net in (online_net, target_net):
            for param in net.parameters():
                param.zero_()
        online_net.net[-1].bias.copy_(torch.tensor([99.0, 0.4, -50.0, 12.0, -3.0]))
        target_net.net[-1].bias.copy_(torch.tensor([0.5, -1.0, 1.5, 2.0, 0.0]))

    states = torch.eye(25, dtype=torch.float32)[:3]
    next_states = torch.eye(25, dtype=torch.float32)[3:6]
    actions = torch.tensor([1, 1, 1], dtype=torch.long)
    rewards = torch.tensor([1.0, 5.0, 1.0], dtype=torch.float32)
    terminated = torch.tensor([False, True, False], dtype=torch.bool)

    loss, q_selected, targets = compute_dqn_loss(
        online_net=online_net,
        target_net=target_net,
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        terminated=terminated,
        gamma=0.95,
    )
    assert torch.allclose(q_selected, torch.tensor([0.4, 0.4, 0.4]))
    assert torch.allclose(targets, torch.tensor([2.9, 5.0, 2.9]))
    expected_mse = ((0.4 - 2.9) ** 2 + (0.4 - 5.0) ** 2 + (0.4 - 2.9) ** 2) / 3.0
    assert loss.item() == pytest.approx(expected_mse, rel=1e-5)

    # Perturbing an unrecorded action bias must NOT alter the loss!
    with torch.no_grad():
        online_net.net[-1].bias[0] = -999.0
    loss_unchanged, _, _ = compute_dqn_loss(
        online_net=online_net,
        target_net=target_net,
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        terminated=terminated,
        gamma=0.95,
    )
    assert loss_unchanged.item() == pytest.approx(expected_mse, rel=1e-5)


def test_dqn_no_gradients_to_target() -> None:
    """Verify backward pass produces gradients only in online_net and none in target_net."""
    online_net = QNetwork(state_dim=25, action_dim=5)
    target_net = QNetwork(state_dim=25, action_dim=5)
    states = torch.eye(25, dtype=torch.float32)[:4]
    next_states = torch.eye(25, dtype=torch.float32)[4:8]
    actions = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    rewards = torch.tensor([-0.1, 10.0, -1.0, -0.1], dtype=torch.float32)
    terminated = torch.tensor([False, True, False, False], dtype=torch.bool)

    loss, _, _ = compute_dqn_loss(
        online_net, target_net, states, actions, rewards, next_states, terminated, gamma=0.95
    )
    loss.backward()

    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in online_net.parameters()
    )
    assert all(p.grad is None for p in target_net.parameters())


def test_dqn_target_sync_every_250_updates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify target network is initialized from online and synced every 250 optimizer updates."""
    sync_at_updates: list[int] = []
    real_sync = dqn_module.sync_target_network

    def _spy_sync(online_net: torch.nn.Module, target_net: torch.nn.Module) -> None:
        real_sync(online_net, target_net)
        sync_at_updates.append(len(sync_at_updates))

    monkeypatch.setattr(dqn_module, "sync_target_network", _spy_sync)

    env = SingleRobotWarehouseEnv()
    # 2,500 steps: warmup 500 -> first update at step 500, total = (2500 - 500)//4 + 1 = 501 updates
    res = train_dqn(env, total_steps=2_500, seed=7)
    assert res["optimizer_updates"] == 501
    assert res["target_sync_updates"] == [250, 500]
    # Initial sync + 2 periodic syncs = 3 calls
    assert len(sync_at_updates) == 3

    # Verify target_net equals online_net right after update 500 if no update occurred after,
    # or closely diverges by at most 1 Adam step (update 501)
    online_params = list(res["online_net"].parameters())
    target_params = list(res["target_net"].parameters())
    diffs = [
        float((o - t).abs().max().item())
        for o, t in zip(online_params, target_params, strict=True)
    ]
    assert max(diffs) > 0.0  # Update 501 moved online_net slightly past the sync at update 500


def test_replay_buffer_capacity_and_sampling() -> None:
    """Verify ReplayBuffer capacity eviction and batch sampling shapes/dtypes."""
    buf = ReplayBuffer(capacity=4, state_dim=25, seed=7)
    for idx in range(6):
        vec = np.zeros(25, dtype=np.float32)
        vec[idx] = 1.0
        buf.push(vec, idx % 5, float(idx), vec, idx == 5)
    assert len(buf) == 4
    # Oldest indices 0 and 1 were overwritten by 4 and 5
    stored_rewards = set(buf.rewards.tolist())
    assert stored_rewards == {2.0, 3.0, 4.0, 5.0}

    b_s, b_a, b_r, b_ns, b_term = buf.sample(3)
    assert b_s.shape == (3, 25)
    assert b_a.shape == (3,)
    assert b_r.shape == (3,)
    assert b_ns.shape == (3, 25)
    assert b_term.shape == (3,)
    assert b_s.dtype == torch.float32
    assert b_a.dtype == torch.int64
    assert b_term.dtype == torch.bool


def test_dqn_finite_and_learning_improves() -> None:
    """Verify single-robot DQN learns finite Q-values and improves return over training."""
    res = train_dqn(SingleRobotWarehouseEnv(), total_steps=12_000, seed=7)
    assert all(np.isfinite(loss_v) for loss_v in res["loss_history"])
    assert res["moving_avg_return"][-1] > res["moving_avg_return"][0]
    eval_res = evaluate_greedy_dqn(res["online_net"], SingleRobotWarehouseEnv())
    assert eval_res["goal_reached"] is True
    assert eval_res["length"] == 4


def test_two_robot_four_sheet_predictions() -> None:
    """Task 7: Verify all four predicted two-robot transitions from the lab sheet."""
    # 1. (2,1), (2,3), right / left -> same-cell collision at (2,2), old positions kept, -10, term
    p1 = inspect_two_robot_step((2, 1), (2, 3), ACTION_RIGHT, ACTION_LEFT)
    assert p1["collision"] is True
    assert p1["same_cell_collision"] is True
    assert p1["swap_collision"] is False
    assert p1["next_a"] == [2, 1]
    assert p1["next_b"] == [2, 3]
    assert p1["reward"] == pytest.approx(-10.0)
    assert p1["terminated"] is True

    # 2. (2,1), (2,2), right / left -> swap collision, old positions kept, -10, term
    p2 = inspect_two_robot_step((2, 1), (2, 2), ACTION_RIGHT, ACTION_LEFT)
    assert p2["collision"] is True
    assert p2["swap_collision"] is True
    assert p2["next_a"] == [2, 1]
    assert p2["next_b"] == [2, 2]
    assert p2["reward"] == pytest.approx(-10.0)
    assert p2["terminated"] is True

    # 3. (2,1), (2,2), right / right -> allowed following into vacated cell! (2,2), (2,3)
    p3 = inspect_two_robot_step((2, 1), (2, 2), ACTION_RIGHT, ACTION_RIGHT)
    assert p3["collision"] is False
    assert p3["next_a"] == [2, 2]
    assert p3["next_b"] == [2, 3]
    assert p3["reward"] == pytest.approx(-0.1)
    assert p3["terminated"] is False

    # 4. (2,1), (2,2), up / wait -> allowed! A to (1,1), B stays at (2,2)
    p4 = inspect_two_robot_step((2, 1), (2, 2), ACTION_UP, ACTION_WAIT)
    assert p4["collision"] is False
    assert p4["next_a"] == [1, 1]
    assert p4["next_b"] == [2, 2]
    assert p4["reward"] == pytest.approx(-0.1)
    assert p4["terminated"] is False


def test_two_robot_goal_stay_and_no_repeat_reward() -> None:
    """Verify robot already at its goal stays regardless of action and gets no repeated reward."""
    res = inspect_two_robot_step((2, 4), (2, 1), ACTION_RIGHT, ACTION_WAIT)
    assert res["next_a"] == [2, 4]
    assert res["next_b"] == [2, 1]
    assert res["invalid_moves"] == 0
    assert res["newly_arrived"] == 0
    assert res["reward"] == pytest.approx(-0.1)
    assert res["terminated"] is False


def test_two_robot_collision_overrides_reward() -> None:
    """Verify collision overrides arrival/step/invalid-move rewards with -10."""
    # A at (2,3) moves right toward its goal (2,4) while B is currently at (2,4) waiting.
    res = inspect_two_robot_step((2, 3), (2, 4), ACTION_RIGHT, ACTION_WAIT)
    assert res["collision"] is True
    assert res["same_cell_collision"] is True
    assert res["reward"] == pytest.approx(-10.0)
    assert res["terminated"] is True
    assert res["next_a"] == [2, 3]
    assert res["next_b"] == [2, 4]


def test_two_robot_obstacle_stay_causes_collision() -> None:
    """Verify an invalid move into an obstacle becomes a stay and can cause same-cell collision."""
    # A at (0,1) moves right into obstacle (0,2) -> stays at (0,1); B at (0,0) moves right -> (0,1)
    res = inspect_two_robot_step((0, 1), (0, 0), ACTION_RIGHT, ACTION_RIGHT)
    assert res["collision"] is True
    assert res["same_cell_collision"] is True
    assert res["reward"] == pytest.approx(-10.0)
    assert res["terminated"] is True
    assert res["next_a"] == [0, 1]
    assert res["next_b"] == [0, 0]


def test_two_robot_joint_action_roundtrip_and_dimensions() -> None:
    """Verify all 25 joint actions encode/decode bijectively and two-robot net is 50 -> 25."""
    seen: set[int] = set()
    for a_a in range(5):
        for a_b in range(5):
            j = encode_joint_action(a_a, a_b)
            assert 0 <= j < 25
            seen.add(j)
            dec_a, dec_b = decode_joint_action(j)
            assert (dec_a, dec_b) == (a_a, a_b)
    assert len(seen) == 25

    env = TwoRobotWarehouseEnv()
    vec = env.encode_state()
    assert vec.shape == (50,)
    assert float(vec.sum()) == pytest.approx(2.0)

    net = QNetwork(state_dim=env.state_dim, action_dim=env.action_dim)
    out = net(torch.from_numpy(vec).unsqueeze(0))
    assert out.shape == (1, 25)


def test_seeded_reproducibility_qlearning_and_dqn() -> None:
    """Verify identical seeds reproduce identical weights and different seeds differ."""
    q_a1 = train_q_learning(num_episodes=100, seed=7)
    q_a2 = train_q_learning(num_episodes=100, seed=7)
    q_b = train_q_learning(num_episodes=100, seed=99)
    assert np.array_equal(q_a1["q_table"], q_a2["q_table"])
    assert not np.array_equal(q_a1["q_table"], q_b["q_table"])

    d_a1 = train_dqn(SingleRobotWarehouseEnv(), total_steps=800, seed=7)
    d_a2 = train_dqn(SingleRobotWarehouseEnv(), total_steps=800, seed=7)
    d_b = train_dqn(SingleRobotWarehouseEnv(), total_steps=800, seed=99)
    for p1, p2 in zip(
        d_a1["online_net"].parameters(),
        d_a2["online_net"].parameters(),
        strict=True,
    ):
        assert torch.equal(p1, p2)
    assert any(
        not torch.equal(p1, pb)
        for p1, pb in zip(
            d_a1["online_net"].parameters(),
            d_b["online_net"].parameters(),
            strict=True,
        )
    )


def test_additional_starts_evaluated() -> None:
    """Verify additional-start evaluations run cleanly without modifying policy."""
    q_res = train_q_learning(seed=7)
    eval_00 = evaluate_greedy_q_policy(q_res["q_table"], start=(0, 0))
    assert eval_00["start"] == [0, 0]
    assert len(eval_00["trajectory"]) >= 2

    two_env = TwoRobotWarehouseEnv(start_a=(0, 0), start_b=(4, 4))
    assert two_env.reset() == ((0, 0), (4, 4))


def test_mutation_1_bootstrap_at_termination(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation 1: Bootstrapping on terminal transitions must fail the synthetic TD test."""

    def _broken_td_target(
        reward: float,
        next_q_values: np.ndarray,
        terminated: bool,
        gamma: float = GAMMA,
        truncated: bool = False,
    ) -> float:
        _ = (terminated, truncated)
        return float(reward + gamma * float(np.max(next_q_values)))

    monkeypatch.setattr(q_learning_module, "compute_td_target", _broken_td_target)
    with pytest.raises(AssertionError):
        test_td_update_synthetic_cases()


def test_mutation_2_skip_swap_collision_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation 2: Skipping swap-collision detection must fail the two-robot prediction tests."""

    def _broken_detect_collision(
        self: TwoRobotWarehouseEnv,
        old_a: tuple[int, int],
        old_b: tuple[int, int],
        prop_a: tuple[int, int],
        prop_b: tuple[int, int],
    ) -> tuple[bool, bool]:
        _ = (self, old_a, old_b)
        return prop_a == prop_b, False

    monkeypatch.setattr(TwoRobotWarehouseEnv, "_detect_collision", _broken_detect_collision)
    with pytest.raises(AssertionError):
        test_two_robot_four_sheet_predictions()


def test_mutation_3_skip_target_network_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation 3: Disabling periodic target sync leaves target weights stuck at init."""

    def _noop_sync(online_net: torch.nn.Module, target_net: torch.nn.Module) -> None:
        _ = (online_net, target_net)

    monkeypatch.setattr(dqn_module, "sync_target_network", _noop_sync)
    res = train_dqn(SingleRobotWarehouseEnv(), total_steps=2_000, seed=7)
    # Initial target_net had NOT been synced from online_net because _noop_sync did nothing,
    # so after 250 updates target_net != synced weights. Even more directly: check that
    # target_net parameters differ completely from online_net initialized with same seed or
    # fail when expecting target_net to track online_net after sync.
    torch.manual_seed(7)
    init_online = QNetwork(state_dim=25, action_dim=5)
    init_target = QNetwork(state_dim=25, action_dim=5)
    # Under normal sync, update 250 moves target_net away from init_target.
    # Under broken no-op sync, target_net stays frozen at init_target!
    with pytest.raises(AssertionError):
        assert any(
            not torch.equal(p_t, p_init)
            for p_t, p_init in zip(
                res["target_net"].parameters(), init_target.parameters(), strict=True
            )
        )
    _ = init_online
