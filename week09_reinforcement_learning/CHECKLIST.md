# Week 9 Reinforcement Learning & Deep RL: Checklist

This checklist maps every task, question, design requirement, test, result file/key, plot, and submission item in `docs/lab_sheets/RL_lab_2026.pdf` and `docs/PROJECT_RULES.md` to the exact file, results key, or pytest test that satisfies it.

---

## Global Constraints & Infrastructure

- [x] Author header `# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.` on every `.py` file in `src/` and `tests/`.
  - *Satisfied by:* `week09_reinforcement_learning/src/*.py`, `week09_reinforcement_learning/tests/*.py`
- [x] Pure NumPy (Q-table), CPU PyTorch with explicit seeds (DQN), Matplotlib (plots); no ready-made RL library, no path search/planner/action filter in learner or eval code (BFS/VI allowed only as independent test oracles).
  - *Satisfied by:* `week09_reinforcement_learning/src/*.py`, `week09_reinforcement_learning/tests/test_week09_rl.py`
- [x] `week09_reinforcement_learning` added to `pyproject.toml` `testpaths`; Week 9 mapped in `docs/PROJECT_RULES.md`, prompt logged in `docs/prompts/week09_prompt.md` and `docs/prompt_log.md`, and Week 9 row added to root `README.md`.
  - *Satisfied by:* `pyproject.toml`, `docs/PROJECT_RULES.md`, `docs/prompts/week09_prompt.md`, `docs/prompt_log.md`, `README.md`
- [x] Package versions, seeds, and budgets recorded at full precision in `results/versions.json`.
  - *Satisfied by:* `week09_reinforcement_learning/src/cli.py`, `results/versions.json` (`python_version`, `packages`, `seeds`, `budgets`)
- [x] Single CLI reproducing every result file and plot.
  - *Satisfied by:* `python -m week09_reinforcement_learning.src.cli` (`week09_reinforcement_learning/src/cli.py`)

---

## Part I: Tabular Q-Learning (`env.py`, `q_learning.py`)

### Task 1: Understand the MDP
- [x] Single-robot MDP table (State, Actions, Transition rule, Reward, Initial state, Terminal outcome) written before coding.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 1.1: Task 1 MDP Table)
- [x] Question (a): Information necessary to specify the state.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 1.1, Task 1(a))
- [x] Question (b): Why current position is sufficient when map and goal are fixed.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 1.1, Task 1(b))
- [x] Question (c): Is the transition rule deterministic?
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 1.1, Task 1(c))
- [x] Question (d): Shortest valid route from S to G.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 1.1, Task 1(d)), verified by BFS oracle in `tests/test_week09_rl.py:test_bfs_shortest_path_oracle`
- [x] Question (e): Whether search vs learning action values from experience is the same process.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 1.1, Task 1(e))

### Task 2: Plan the Learning Agent
- [x] Design items 1–7 (1: grid/position representation; 2: reset/step; 3: Q-table 25x5 indexing `5r+c`; 4: epsilon-greedy & tie-breaking; 5: terminal flag vs truncation in TD target; 6: stopping rules; 7: training vs evaluation differences) written before coding.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 1.2: Task 2 Design Items 1–7)
- [x] Recorded quantities specified and logged (training episode return, goal reached, epsilon, invalid moves, timeouts, final greedy trajectory & length).
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 1.2), `results/qlearning_training.json` (`episodes[*]`), `results/qlearning_eval.json` (`trajectory`, `length`, `goal_reached`, `timeout`, `invalid_moves`, `return`)

### Task 3: Prompt Requirements
- [x] Exact specification prompt logged (5x5 grid, obstacles `{(0,2),(1,2),(3,2),(4,2)}`, start `(2,0)`, goal `(2,4)`, actions `0..4`, mutually exclusive rewards `+10 / -1 / -0.1`, separate functions, `alpha=0.2`, `gamma=0.95`, zero Q-table init, seed 7, 1,500 episodes, linear epsilon `1 -> 0.05` over first 1,200 episodes, 40-step truncation, separate termination/truncation flags, bootstrap at truncation only, next state before reset, no search/RL lib, `set_position` test mode).
  - *Satisfied by:* `docs/prompts/week09_prompt.md`, `week09_reinforcement_learning/REPORT.md` (Section 3), `src/env.py`, `src/q_learning.py`

### Task 4: Test the Environment and Q-Learning Update
- [x] Five sheet test cases (`(0,0)` up, `(1,1)` right, `(2,1)` right, `(2,1)` wait, `(2,3)` right), plus 40-step truncation, boundaries, all obstacles, `set_position` mode, and independent BFS shortest-path oracle.
  - *Satisfied by:* `results/env_tests.json` (`sheet_cases`, `truncation_40_step_case`, `boundary_checks`, `obstacle_checks`), `tests/test_week09_rl.py:test_single_robot_five_sheet_cases`, `test_single_robot_truncation_at_40_steps_and_no_auto_reset`, `test_single_robot_all_boundaries_and_obstacles`, `test_bfs_shortest_path_oracle`
- [x] Three synthetic TD-update tests with hand-computed expectations (`Q=0.4, r=1, max_next=2 -> target=2.9, new_q=0.9`; terminal `r=5 -> target=5.0, new_q=1.32`; truncated `r=1, max_next=2 -> target=2.9, new_q=0.9`; answer which ignores next-state value).
  - *Satisfied by:* `results/td_update_tests.json` (`non_terminal`, `terminal`, `truncated`, `ignores_next_state_case`), `tests/test_week09_rl.py:test_td_update_synthetic_cases`, `week09_reinforcement_learning/REPORT.md` (Section 4.2)
- [x] Concept-to-code mapping table (state/action representation, reward/termination, epsilon-greedy choice, TD target & Q-table update, training & greedy evaluation).
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 4.2)
- [x] Value iteration independent oracle check: greedy Q-policy reaches goal in optimal number of steps.
  - *Satisfied by:* `tests/test_week09_rl.py:test_qlearning_matches_value_iteration_oracle`

### Task 5: Train, Evaluate, and Investigate Exploration
- [x] Training curves (return and success rate) plotted with 50-episode moving average (`window=50` stated).
  - *Satisfied by:* `results/qlearning_training.json` (`moving_avg_window`, `moving_avg_return`, `moving_avg_success`), `results/qlearning_training_curves.png`
- [x] Greedy evaluation from default start (`epsilon=0`, no updates, fixed lowest-index tie-breaking), printed position sequence, grid plot, path length comparison vs Task 1 / BFS.
  - *Satisfied by:* `results/qlearning_eval.json` (`trajectory`, `length`, `goal_reached`, `timeout`, `invalid_moves`), `results/qlearning_greedy_trajectory.png`, `week09_reinforcement_learning/REPORT.md` (Section 5.1)
- [x] Random-policy baseline (100 seeded episodes, same map/start/rewards/40-step cutoff) & comparison table (`Goal reached`, `Steps to goal`, `Timeouts`, `Invalid moves`, success/timeout fractions, mean steps if successful).
  - *Satisfied by:* `results/random_policy.json` (`num_episodes`, `seed`, `goal_reached_count`, `success_fraction`, `timeout_count`, `timeout_fraction`, `mean_steps_successful`, `total_invalid_moves`, `mean_invalid_moves`), `results/comparison_table.json` (`task5_random_vs_greedy_q`), `tests/test_week09_rl.py:test_random_policy_baseline_and_no_exploration_study`
- [x] Questions (a)–(c): (a) why training curve remains noisy; (b) high training return vs good greedy policy; (c) difference between $\alpha$ and $\varepsilon$.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 5.2, Task 5(a)–(c))
- [x] Optional no-exploration study (fresh Q-table, `epsilon=0`, random tie-breaking, two seeds, other settings fixed).
  - *Satisfied by:* `results/no_exploration_study.json` (`runs`), `week09_reinforcement_learning/REPORT.md` (Section 5.2), `tests/test_week09_rl.py:test_random_policy_baseline_and_no_exploration_study`

---

## Part II: Deep Q-Network (`dqn.py`)

### Task 6: Implement and Validate DQN
- [x] Design comparison: what changes vs remains the same from tabular Q-learning.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 2.2)
- [x] Network architecture `25 -> 64 ReLU -> 64 ReLU -> 5 linear`, replay capacity `20,000`, batch `64`, `500` warm-up steps, update every `4` env steps, target sync every `250` optimizer updates (initialized from online), Adam `lr=0.001`, MSE TD loss, `torch.no_grad()` targets, `gather` on recorded action, `12,000` env steps, seed `7`, linear epsilon `1 -> 0.05` over first `80%` (`9,600` steps).
  - *Satisfied by:* `week09_reinforcement_learning/src/dqn.py` (`QNetwork`, `ReplayBuffer`, `compute_dqn_loss`, `train_dqn`), `results/dqn_training.json`, `results/dqn_eval.json`
- [x] Three loss tests (non-terminal `r=1, max_next=2 -> 2.9`; terminal `r=5 -> 5.0`; truncated `r=1, max_next=2 -> 2.9`), plus `gather` recorded-action check, no target gradient flow check, exact 250-update target sync check, and replay buffer capacity/sampling checks.
  - *Satisfied by:* `results/dqn_loss_tests.json` (`cases`, `online_grad_abs_sum`, `target_grad_abs_sum`, `replay_buffer_overflow_len`, `replay_sample_shape`), `tests/test_week09_rl.py:test_dqn_loss_targets_and_gather`, `test_dqn_no_gradients_to_target`, `test_dqn_target_sync_every_250_updates`, `test_replay_buffer_capacity_and_sampling`
- [x] DQN concept-to-code mapping table (replay buffer, batch sampling, TD target, optimizer step, target-network synchronization) and explanation of where recorded action is gathered.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 4.3)
- [x] DQN training plots, greedy trajectory plot, route comparison vs Q-table, and Think About It note.
  - *Satisfied by:* `results/dqn_training_curves.png`, `results/dqn_greedy_trajectory.png`, `results/comparison_table.json`, `week09_reinforcement_learning/REPORT.md` (Section 5.3)

---

## Part III: Two Robots and Collision Avoidance (`two_robot_env.py`, `dqn.py`)

### Task 7: Design and Test a Two-Robot Controller
- [x] Design questions (a)–(e): (a) why A's position alone is insufficient; (b) joint state representation (50-dim concatenated one-hot); (c) number of joint actions (`5^2 = 25`, `j = 5*aA + aB`, `divmod(j, 5)`); (d) collision-free route sketch; (e) where a robot waits/yields.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 6.1)
- [x] Simultaneous movement and collision rules: proposed moves from same old state; obstacle/boundary becomes stay; robot at goal stays regardless of action; same-cell and swap collision retain old positions and terminate; entering waiting robot's cell is collision; following vacated cell is allowed.
  - *Satisfied by:* `week09_reinforcement_learning/src/two_robot_env.py:TwoRobotWarehouseEnv.step`
- [x] Team reward rule (`-10` on attempted collision overriding everything else; else `-0.1 - b + 5k + 5I` with no repeated arrival reward) and stopping rules (terminate on collision or both arrived; truncate at 40 joint steps).
  - *Satisfied by:* `week09_reinforcement_learning/src/two_robot_env.py`, `week09_reinforcement_learning/REPORT.md` (Section 6.2)
- [x] Four sheet predictions (`(2,1),(2,3) right/left`; `(2,1),(2,2) right/left`; `(2,1),(2,2) right/right`; `(2,1),(2,2) up/wait`) plus goal-robot stay/no-repeated-reward test, collision override test, joint encode/decode round-trip (all 25), 50-dim/25-out check, and obstacle-stay collision test.
  - *Satisfied by:* `results/two_robot_env_tests.json`, `tests/test_week09_rl.py:test_two_robot_four_sheet_predictions`, `test_two_robot_goal_stay_and_no_repeat_reward`, `test_two_robot_collision_overrides_reward`, `test_two_robot_joint_action_roundtrip_and_dimensions`, `test_two_robot_obstacle_stay_causes_collision`
- [x] Two-robot DQN run: 60,000 env steps, seed 7, Task 6 hyperparameters (with explicit epsilon-schedule assumption in REPORT.md), no planner/action filter; plus extra seeds (7, 8, 9).
  - *Satisfied by:* `results/two_robot_training.json`, `results/two_robot_eval.json`, `results/multi_seed.json`, `week09_reinforcement_learning/REPORT.md` (Section 6.3, Section 7.2)
- [x] Greedy joint position table (`step`, `pos_a`, `pos_b`, `action_a`, `action_b`, `reward`, `invalid_moves`), trajectory plot with time labels, and recorded outcome (`success`, `collision`, `timeout`, `invalid_moves`, `steps`).
  - *Satisfied by:* `results/two_robot_eval.json` (`position_table`, `goal_reached`, `collision`, `timeout`, `invalid_moves`, `steps`), `results/two_robot_training_curves.png`, `results/two_robot_greedy_trajectories.png`
- [x] Questions (a)–(d): (a) which robot entered passage first; (b) where other robot yielded; (c) whether collision avoidance suffices for success; (d) joint-action output size for 3 robots (`5^3 = 125`).
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 6.4)

---

## Part IV: Evaluation, Reflection, Oracles, Mutations & Submission

### Task 8: Evaluate Agents and Reflect
- [x] Three-controller summary table (Q-table 1-robot, DQN 1-robot, DQN 2-robot: budget & seed, outcome, steps if successful, invalid moves); explicit warning not to compare raw returns between 1-robot and 2-robot tasks and that repeated deterministic rollouts are not independent trials.
  - *Satisfied by:* `results/comparison_table.json`, `results/multi_seed.json`, `week09_reinforcement_learning/REPORT.md` (Section 7.1, 7.2)
- [x] Additional starts without retraining: 1-robot from `(0, 0)` (Q-table & DQN); 2-robot from `A=(0, 0), B=(4, 4)`.
  - *Satisfied by:* `results/additional_starts.json` (`single_robot_qlearning`, `single_robot_dqn`, `two_robot_dqn`), `week09_reinforcement_learning/REPORT.md` (Section 7.3), `tests/test_week09_rl.py:test_additional_starts_evaluated`
- [x] Six Task 8 reflection questions left as `TODO(student)` with one factual line about what the AI assistant produced (no invented student experience).
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 8.2)
- [x] Optional Section 8.1 RLHF questions (1–3 + hand-written penalty vs learned reward model) answered conceptually.
  - *Satisfied by:* `week09_reinforcement_learning/REPORT.md` (Section 8.3)

### Independent Oracles, Reproducibility & Mutation Tests (`tests/test_week09_rl.py`)
- [x] Independent BFS & Value Iteration oracles in `tests/` (never in `src/`).
  - *Satisfied by:* `test_bfs_shortest_path_oracle`, `test_qlearning_matches_value_iteration_oracle`
- [x] Seeded reproducibility (same seed identical, different seed differs), finite values, and learning improvement assertions.
  - *Satisfied by:* `test_seeded_reproducibility_qlearning_and_dqn`, `test_dqn_finite_and_learning_improves`
- [x] Three real mutation tests monkeypatching actual `src/` functions:
  1. Bootstrap on true termination in `q_learning.py` -> synthetic TD test fails.
  2. Skip swap check in `two_robot_env.py` -> swap prediction test fails.
  3. Skip target-network sync in `dqn.py` -> target weights remain at initialization.
  - *Satisfied by:* `test_mutation_1_bootstrap_at_termination`, `test_mutation_2_skip_swap_collision_check`, `test_mutation_3_skip_target_network_sync`

### Submission Items 1–8 (`REPORT.md` ordered sections + `README.md`)
- [x] Submission 1: Single-robot MDP and agent design (`REPORT.md` Section 1)
- [x] Submission 2: Final Python programs for Q-learning and DQN (`REPORT.md` Section 2 & `src/`)
- [x] Submission 3: Important prompts and corrections (`REPORT.md` Section 3 & `docs/prompts/week09_prompt.md`)
- [x] Submission 4: Environment and TD-update test results (`REPORT.md` Section 4 & `results/env_tests.json`, `td_update_tests.json`, `dqn_loss_tests.json`, `two_robot_env_tests.json`)
- [x] Submission 5: Training plots and greedy trajectories (`REPORT.md` Section 5 & `results/*.png`)
- [x] Submission 6: Two-robot state, action, reward, and collision specification + results (`REPORT.md` Section 6)
- [x] Submission 7: Comparison table, multi-seed outcomes, and additional-start results (`REPORT.md` Section 7)
- [x] Submission 8: Short answers to reflection questions (`REPORT.md` Section 8) + versions/seeds/budgets (`README.md`, `results/versions.json`)
