# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
"""Command-line entry point reproducing every Week 9 experiment, JSON result, and plot."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

from week09_reinforcement_learning.src.dqn import (
    QNetwork,
    ReplayBuffer,
    compute_dqn_loss,
    evaluate_greedy_dqn,
    train_dqn,
)
from week09_reinforcement_learning.src.env import (
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_UP,
    ACTION_WAIT,
    GAMMA,
    OBSTACLES,
    SingleRobotWarehouseEnv,
    inspect_single_step,
)
from week09_reinforcement_learning.src.plotting import (
    plot_single_robot_trajectory,
    plot_training_curves,
    plot_two_robot_trajectories,
)
from week09_reinforcement_learning.src.q_learning import (
    evaluate_greedy_q_policy,
    q_learning_update,
    run_random_policy_baseline,
    train_q_learning,
)
from week09_reinforcement_learning.src.two_robot_env import (
    TwoRobotWarehouseEnv,
    inspect_two_robot_step,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _write_json(path: Path, payload: Any) -> None:
    """Write full-precision JSON with UTF-8 encoding and LF newlines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def run_env_tests() -> dict[str, Any]:
    """Run Task 4 single-robot environment verification cases."""
    sheet_cases = [
        inspect_single_step((0, 0), ACTION_UP),
        inspect_single_step((1, 1), ACTION_RIGHT),
        inspect_single_step((2, 1), ACTION_RIGHT),
        inspect_single_step((2, 1), ACTION_WAIT),
        inspect_single_step((2, 3), ACTION_RIGHT),
    ]

    # 40-step truncation rollout (repeatedly waiting at start)
    env = SingleRobotWarehouseEnv()
    env.reset()
    last_step: dict[str, Any] = {}
    for _ in range(40):
        next_pos, reward, terminated, truncated, info = env.step(ACTION_WAIT)
        last_step = {
            "next_pos": list(next_pos),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "steps": int(info["steps"]),
        }

    # Check all boundaries and obstacles
    boundary_checks = [
        inspect_single_step((0, 0), ACTION_UP),
        inspect_single_step((4, 4), 1),  # Down at bottom
        inspect_single_step((2, 0), ACTION_LEFT),
        inspect_single_step((0, 4), ACTION_RIGHT),
    ]
    obstacle_checks = [
        inspect_single_step((0, 1), ACTION_RIGHT),  # -> (0, 2)
        inspect_single_step((1, 1), ACTION_RIGHT),  # -> (1, 2)
        inspect_single_step((3, 1), ACTION_RIGHT),  # -> (3, 2)
        inspect_single_step((4, 1), ACTION_RIGHT),  # -> (4, 2)
    ]

    return {
        "sheet_cases": sheet_cases,
        "truncation_40_step_case": last_step,
        "boundary_checks": boundary_checks,
        "obstacle_checks": obstacle_checks,
        "obstacles": [list(cell) for cell in sorted(OBSTACLES)],
    }


def run_td_update_tests() -> dict[str, Any]:
    """Run Task 4 three synthetic tabular TD-update checks."""
    results: dict[str, Any] = {}
    specs = [
        ("non_terminal", 1.0, False, False),
        ("terminal", 5.0, True, False),
        ("truncated", 1.0, False, True),
    ]
    for label, reward, terminated, truncated in specs:
        q_table = np.zeros((25, 5), dtype=np.float64)
        q_table[0, 0] = 0.4
        q_table[1, :] = np.array([2.0, 0.5, -1.0, 1.0, 0.0], dtype=np.float64)
        target, new_q = q_learning_update(
            q_table=q_table,
            state_idx=0,
            action=0,
            reward=reward,
            next_state_idx=1,
            terminated=terminated,
            alpha=0.2,
            gamma=GAMMA,
            truncated=truncated,
        )
        results[label] = {
            "initial_q": 0.4,
            "reward": reward,
            "max_next_q": 2.0,
            "alpha": 0.2,
            "gamma": GAMMA,
            "terminated": terminated,
            "truncated": truncated,
            "td_target": float(target),
            "updated_q": float(new_q),
        }
    results["ignores_next_state_case"] = "terminal"
    return results


def run_dqn_loss_tests() -> dict[str, Any]:
    """Run Task 6 DQN loss, gather, target-isolation, and sync verification."""
    torch.manual_seed(7)
    online_net = QNetwork(state_dim=25, action_dim=5)
    target_net = QNetwork(state_dim=25, action_dim=5)
    target_net.load_state_dict(online_net.state_dict())

    with torch.no_grad():
        for net in (online_net, target_net):
            for param in net.parameters():
                param.zero_()
        # Set constant output biases for deterministic hand-checkable Q-values
        # online: action 1 -> 0.4, others -> 1.2 (proves gather picks action 1)
        online_net.net[-1].bias.copy_(torch.tensor([1.2, 0.4, -0.5, 0.0, 0.3]))
        # target: max next Q = 2.0 at action 3
        target_net.net[-1].bias.copy_(torch.tensor([0.5, -1.0, 1.5, 2.0, 0.0]))

    states = torch.eye(25, dtype=torch.float32)[:3]
    next_states = torch.eye(25, dtype=torch.float32)[3:6]
    actions = torch.tensor([1, 1, 1], dtype=torch.long)
    rewards = torch.tensor([1.0, 5.0, 1.0], dtype=torch.float32)
    terminated = torch.tensor([False, True, False], dtype=torch.bool)

    online_net.zero_grad()
    target_net.zero_grad()
    loss, q_selected, targets = compute_dqn_loss(
        online_net=online_net,
        target_net=target_net,
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        terminated=terminated,
        gamma=GAMMA,
    )
    loss.backward()

    target_grad_norm = float(
        sum(
            p.grad.abs().sum().item()
            for p in target_net.parameters()
            if p.grad is not None
        )
    )
    online_grad_norm = float(
        sum(
            p.grad.abs().sum().item()
            for p in online_net.parameters()
            if p.grad is not None
        )
    )

    # Also test replay buffer capacity & sampling
    buf = ReplayBuffer(capacity=5, state_dim=25, seed=7)
    for i in range(8):
        s_vec = np.zeros(25, dtype=np.float32)
        s_vec[i % 25] = 1.0
        buf.push(s_vec, i % 5, float(i), s_vec, i == 7)
    b_s, _, _, _, _ = buf.sample(3)

    return {
        "cases": [
            {
                "label": "non_terminal",
                "reward": 1.0,
                "max_next_q": 2.0,
                "terminated": False,
                "truncated": False,
                "q_selected": float(q_selected[0].item()),
                "target": float(targets[0].item()),
            },
            {
                "label": "terminal",
                "reward": 5.0,
                "max_next_q": 2.0,
                "terminated": True,
                "truncated": False,
                "q_selected": float(q_selected[1].item()),
                "target": float(targets[1].item()),
            },
            {
                "label": "truncated",
                "reward": 1.0,
                "max_next_q": 2.0,
                "terminated": False,
                "truncated": True,
                "q_selected": float(q_selected[2].item()),
                "target": float(targets[2].item()),
            },
        ],
        "batch_mse_loss": float(loss.item()),
        "online_grad_abs_sum": online_grad_norm,
        "target_grad_abs_sum": target_grad_norm,
        "replay_buffer_overflow_len": len(buf),
        "replay_sample_shape": list(b_s.shape),
    }


def run_two_robot_env_tests() -> dict[str, Any]:
    """Run Task 7 four sheet predictions and goal/collision edge cases."""
    predictions = [
        inspect_two_robot_step((2, 1), (2, 3), ACTION_RIGHT, ACTION_LEFT),
        inspect_two_robot_step((2, 1), (2, 2), ACTION_RIGHT, ACTION_LEFT),
        inspect_two_robot_step((2, 1), (2, 2), ACTION_RIGHT, ACTION_RIGHT),
        inspect_two_robot_step((2, 1), (2, 2), ACTION_UP, ACTION_WAIT),
    ]
    goal_robot_stay = inspect_two_robot_step((2, 4), (2, 1), ACTION_RIGHT, ACTION_WAIT)
    both_arrive_collision_override = inspect_two_robot_step(
        (2, 3), (2, 1), ACTION_RIGHT, ACTION_RIGHT
    )
    # Specifically force a collision right next to goal vs obstacle-stay collision
    obstacle_stay_collision = inspect_two_robot_step((0, 1), (0, 0), ACTION_RIGHT, ACTION_RIGHT)
    return {
        "four_sheet_predictions": predictions,
        "goal_robot_stay_no_repeat_reward": goal_robot_stay,
        "non_colliding_progress": both_arrive_collision_override,
        "obstacle_stay_same_cell_collision": obstacle_stay_collision,
    }


def _summarize_eval_for_table(
    controller_name: str,
    budget: str,
    seed: int,
    eval_res: dict[str, Any],
    is_two_robot: bool = False,
) -> dict[str, Any]:
    if eval_res["goal_reached"]:
        outcome = "success"
    elif is_two_robot and eval_res.get("collision", False):
        outcome = "collision"
    else:
        outcome = "timeout"
    steps_key = "steps" if is_two_robot else "length"
    return {
        "controller": controller_name,
        "budget": budget,
        "seed": seed,
        "outcome": outcome,
        "goal_reached": bool(eval_res["goal_reached"]),
        "collision": bool(eval_res.get("collision", False)),
        "timeout": bool(eval_res["timeout"]),
        "steps_if_successful": int(eval_res[steps_key]) if eval_res["goal_reached"] else None,
        "steps_taken": int(eval_res[steps_key]),
        "invalid_moves": int(eval_res["invalid_moves"]),
    }


def main(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Run the full Week 9 suite and write all JSON results and PNG plots."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Environment & TD-update unit experiment logs
    env_tests = run_env_tests()
    _write_json(results_dir / "env_tests.json", env_tests)

    td_tests = run_td_update_tests()
    _write_json(results_dir / "td_update_tests.json", td_tests)

    # 2. Tabular Q-learning (seed 7, 1500 episodes)
    q_train = train_q_learning(seed=7)
    q_table = q_train.pop("q_table")
    q_train_serializable = {**q_train, "q_table": q_table.tolist()}
    _write_json(results_dir / "qlearning_training.json", q_train_serializable)

    q_eval = evaluate_greedy_q_policy(q_table)
    _write_json(results_dir / "qlearning_eval.json", q_eval)

    plot_training_curves(
        episodes=q_train["episodes"],
        moving_avg_return=q_train["moving_avg_return"],
        moving_avg_success=q_train["moving_avg_success"],
        window=q_train["moving_avg_window"],
        title_prefix="Tabular Q-Learning (Seed 7)",
        out_path=results_dir / "qlearning_training_curves.png",
    )
    plot_single_robot_trajectory(
        trajectory=q_eval["trajectory"],
        title=f"Q-Learning Greedy Route (Length={q_eval['length']})",
        out_path=results_dir / "qlearning_greedy_trajectory.png",
    )

    # 3. Random-policy baseline (100 episodes, seed 7)
    random_baseline = run_random_policy_baseline(num_episodes=100, seed=7)
    _write_json(results_dir / "random_policy.json", random_baseline)

    # 4. Optional no-exploration study (fresh Q-table, epsilon=0, two seeds)
    no_exp_runs: list[dict[str, Any]] = []
    for no_exp_seed in (7, 8):
        res_ne = train_q_learning(
            eps_start=0.0,
            eps_end=0.0,
            eps_decay_episodes=0,
            seed=no_exp_seed,
        )
        q_ne = res_ne.pop("q_table")
        eval_ne = evaluate_greedy_q_policy(q_ne)
        no_exp_runs.append(
            {
                "seed": no_exp_seed,
                "total_goal_reached": res_ne["total_goal_reached"],
                "total_timeouts": res_ne["total_timeouts"],
                "total_invalid_moves": res_ne["total_invalid_moves"],
                "final_50_avg_return": res_ne["moving_avg_return"][-1],
                "final_50_avg_success": res_ne["moving_avg_success"][-1],
                "greedy_eval": eval_ne,
            }
        )
    _write_json(results_dir / "no_exploration_study.json", {"runs": no_exp_runs})

    # 5. Single-robot DQN loss tests + training (12,000 steps, seed 7)
    dqn_loss_tests = run_dqn_loss_tests()
    _write_json(results_dir / "dqn_loss_tests.json", dqn_loss_tests)

    single_env = SingleRobotWarehouseEnv()
    dqn_train = train_dqn(single_env, total_steps=12_000, seed=7)
    dqn_online_net = dqn_train.pop("online_net")
    dqn_train.pop("target_net")
    _write_json(results_dir / "dqn_training.json", dqn_train)

    dqn_eval = evaluate_greedy_dqn(dqn_online_net, SingleRobotWarehouseEnv())
    _write_json(results_dir / "dqn_eval.json", dqn_eval)

    plot_training_curves(
        episodes=dqn_train["episodes"],
        moving_avg_return=dqn_train["moving_avg_return"],
        moving_avg_success=dqn_train["moving_avg_success"],
        window=dqn_train["moving_avg_window"],
        title_prefix="Single-Robot DQN (Seed 7, 12k steps)",
        out_path=results_dir / "dqn_training_curves.png",
    )
    plot_single_robot_trajectory(
        trajectory=dqn_eval["trajectory"],
        title=f"Single-Robot DQN Greedy Route (Length={dqn_eval['length']})",
        out_path=results_dir / "dqn_greedy_trajectory.png",
    )

    # 6. Two-robot environment tests + DQN training (60,000 steps, seed 7)
    two_env_tests = run_two_robot_env_tests()
    _write_json(results_dir / "two_robot_env_tests.json", two_env_tests)

    two_env = TwoRobotWarehouseEnv()
    two_train = train_dqn(two_env, total_steps=60_000, seed=7)
    two_online_net = two_train.pop("online_net")
    two_train.pop("target_net")
    _write_json(results_dir / "two_robot_training.json", two_train)

    two_eval = evaluate_greedy_dqn(two_online_net, TwoRobotWarehouseEnv())
    _write_json(results_dir / "two_robot_eval.json", two_eval)

    plot_training_curves(
        episodes=two_train["episodes"],
        moving_avg_return=two_train["moving_avg_return"],
        moving_avg_success=two_train["moving_avg_success"],
        window=two_train["moving_avg_window"],
        title_prefix="Two-Robot DQN (Seed 7, 60k steps)",
        out_path=results_dir / "two_robot_training_curves.png",
        moving_avg_collision=two_train["moving_avg_collision"],
    )
    plot_two_robot_trajectories(
        trajectory_a=two_eval["trajectory_a"],
        trajectory_b=two_eval["trajectory_b"],
        title=f"Two-Robot DQN Greedy Trajectories (Seed 7, Steps={two_eval['steps']})",
        out_path=results_dir / "two_robot_greedy_trajectories.png",
    )

    # 7. Additional start states without retraining
    additional_starts = {
        "single_robot_qlearning": evaluate_greedy_q_policy(q_table, start=(0, 0)),
        "single_robot_dqn": evaluate_greedy_dqn(
            dqn_online_net,
            SingleRobotWarehouseEnv(start=(0, 0)),
            start=(0, 0),
        ),
        "two_robot_dqn": evaluate_greedy_dqn(
            two_online_net,
            TwoRobotWarehouseEnv(start_a=(0, 0), start_b=(4, 4)),
            start=((0, 0), (4, 4)),
        ),
    }
    _write_json(results_dir / "additional_starts.json", additional_starts)

    # 8. Comparison table (Task 5 & Task 8)
    comparison_table = {
        "task5_random_vs_greedy_q": {
            "random_policy": {
                "episodes": random_baseline["num_episodes"],
                "goal_reached_count": random_baseline["goal_reached_count"],
                "success_fraction": random_baseline["success_fraction"],
                "mean_steps_if_successful": random_baseline["mean_steps_successful"],
                "timeout_count": random_baseline["timeout_count"],
                "timeout_fraction": random_baseline["timeout_fraction"],
                "total_invalid_moves": random_baseline["total_invalid_moves"],
                "mean_invalid_moves": random_baseline["mean_invalid_moves"],
            },
            "greedy_q_policy": {
                "goal_reached": q_eval["goal_reached"],
                "steps_to_goal": q_eval["length"] if q_eval["goal_reached"] else None,
                "timeout": q_eval["timeout"],
                "invalid_moves": q_eval["invalid_moves"],
            },
        },
        "task8_three_controllers": [
            _summarize_eval_for_table("Q-table, one robot", "1,500 episodes", 7, q_eval, False),
            _summarize_eval_for_table("DQN, one robot", "12,000 steps", 7, dqn_eval, False),
            _summarize_eval_for_table("DQN, two robots", "60,000 steps", 7, two_eval, True),
        ],
    }
    _write_json(results_dir / "comparison_table.json", comparison_table)

    # 9. Multi-seed experiments
    q_seeds = [7, 8, 9, 10, 11]
    q_multi: list[dict[str, Any]] = []
    for s in q_seeds:
        if s == 7:
            res_q = q_train
            eval_q = q_eval
        else:
            res_q = train_q_learning(seed=s)
            qt = res_q.pop("q_table")
            eval_q = evaluate_greedy_q_policy(qt)
        q_multi.append(
            {
                "seed": s,
                "goal_reached": eval_q["goal_reached"],
                "length": eval_q["length"],
                "invalid_moves": eval_q["invalid_moves"],
                "timeout": eval_q["timeout"],
                "train_goal_reached_count": res_q["total_goal_reached"],
                "train_final_50_success": res_q["moving_avg_success"][-1],
            }
        )

    dqn_seeds = [7, 8, 9, 10, 11]
    dqn_multi: list[dict[str, Any]] = []
    for s in dqn_seeds:
        if s == 7:
            res_d = dqn_train
            eval_d = dqn_eval
        else:
            res_d = train_dqn(SingleRobotWarehouseEnv(), total_steps=12_000, seed=s)
            net_d = res_d.pop("online_net")
            res_d.pop("target_net")
            eval_d = evaluate_greedy_dqn(net_d, SingleRobotWarehouseEnv())
        dqn_multi.append(
            {
                "seed": s,
                "goal_reached": eval_d["goal_reached"],
                "length": eval_d["length"],
                "invalid_moves": eval_d["invalid_moves"],
                "timeout": eval_d["timeout"],
                "completed_episodes": res_d["completed_episodes"],
                "train_goal_reached_count": res_d["total_goal_reached"],
            }
        )

    two_seeds = [7, 8, 9]
    two_multi: list[dict[str, Any]] = []
    for s in two_seeds:
        if s == 7:
            res_t = two_train
            eval_t = two_eval
        else:
            res_t = train_dqn(TwoRobotWarehouseEnv(), total_steps=60_000, seed=s)
            net_t = res_t.pop("online_net")
            res_t.pop("target_net")
            eval_t = evaluate_greedy_dqn(net_t, TwoRobotWarehouseEnv())
        two_multi.append(
            {
                "seed": s,
                "budget_steps": 60_000,
                "goal_reached": eval_t["goal_reached"],
                "collision": eval_t["collision"],
                "timeout": eval_t["timeout"],
                "steps": eval_t["steps"],
                "invalid_moves": eval_t["invalid_moves"],
                "completed_episodes": res_t["completed_episodes"],
                "train_goal_reached_count": res_t["total_goal_reached"],
                "train_collision_count": res_t["total_collisions"],
            }
        )

    two_larger_budget: dict[str, Any] | None = None
    if not two_eval["goal_reached"]:
        res_big = train_dqn(TwoRobotWarehouseEnv(), total_steps=120_000, seed=7)
        net_big = res_big.pop("online_net")
        res_big.pop("target_net")
        eval_big = evaluate_greedy_dqn(net_big, TwoRobotWarehouseEnv())
        two_larger_budget = {
            "seed": 7,
            "budget_steps": 120_000,
            "goal_reached": eval_big["goal_reached"],
            "collision": eval_big["collision"],
            "timeout": eval_big["timeout"],
            "steps": eval_big["steps"],
            "invalid_moves": eval_big["invalid_moves"],
            "completed_episodes": res_big["completed_episodes"],
            "train_goal_reached_count": res_big["total_goal_reached"],
            "train_collision_count": res_big["total_collisions"],
            "eval": eval_big,
        }

    multi_seed_payload = {
        "qlearning_single_robot": {
            "seeds": q_seeds,
            "success_count": int(sum(1 for r in q_multi if r["goal_reached"])),
            "total_runs": len(q_multi),
            "runs": q_multi,
        },
        "dqn_single_robot": {
            "seeds": dqn_seeds,
            "success_count": int(sum(1 for r in dqn_multi if r["goal_reached"])),
            "total_runs": len(dqn_multi),
            "runs": dqn_multi,
        },
        "dqn_two_robot": {
            "seeds": two_seeds,
            "success_count": int(sum(1 for r in two_multi if r["goal_reached"])),
            "total_runs": len(two_multi),
            "runs": two_multi,
            "larger_budget_fallback": two_larger_budget,
        },
    }
    _write_json(results_dir / "multi_seed.json", multi_seed_payload)

    # 10. Package versions, seeds, budgets
    versions_payload = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "device": "cpu",
        "packages": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "seeds": {
            "qlearning_primary": 7,
            "qlearning_multi_seed": q_seeds,
            "random_policy": 7,
            "no_exploration_study": [7, 8],
            "dqn_single_primary": 7,
            "dqn_single_multi_seed": dqn_seeds,
            "dqn_two_robot_primary": 7,
            "dqn_two_robot_multi_seed": two_seeds,
        },
        "budgets": {
            "max_steps_per_episode": 40,
            "qlearning_episodes": 1500,
            "qlearning_eps_decay_episodes": 1200,
            "random_policy_episodes": 100,
            "dqn_single_env_steps": 12000,
            "dqn_single_eps_decay_steps": 9600,
            "dqn_two_robot_env_steps": 60000,
            "dqn_two_robot_eps_decay_steps": 48000,
            "dqn_two_robot_larger_budget_steps": 120000 if two_larger_budget else None,
        },
    }
    _write_json(results_dir / "versions.json", versions_payload)

    return {
        "q_eval": q_eval,
        "random_baseline": random_baseline,
        "dqn_eval": dqn_eval,
        "two_eval": two_eval,
        "multi_seed": multi_seed_payload,
    }


if __name__ == "__main__":
    summary = main()
    print(
        f"Q-learning greedy: goal={summary['q_eval']['goal_reached']} "
        f"len={summary['q_eval']['length']}"
    )
    print(
        f"Random baseline: success={summary['random_baseline']['success_fraction']:.4f} "
        f"timeout={summary['random_baseline']['timeout_fraction']:.4f}"
    )
    print(
        f"DQN 1-robot greedy: goal={summary['dqn_eval']['goal_reached']} "
        f"len={summary['dqn_eval']['length']}"
    )
    print(
        f"DQN 2-robot greedy: goal={summary['two_eval']['goal_reached']} "
        f"collision={summary['two_eval']['collision']} "
        f"timeout={summary['two_eval']['timeout']} "
        f"steps={summary['two_eval']['steps']}"
    )
