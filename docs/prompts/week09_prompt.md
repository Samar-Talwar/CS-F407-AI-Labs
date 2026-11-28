# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
# Week 9 Prompt Log (Exact User & Task Specifications)

## Session Prompt (2026-11-28)

Exact instruction provided to the AI assistant:

> Always run Python tools through the venv explicitly: C:\Users\Samar\Documents\CS-F407-AI-Labs\.venv\Scripts\python.exe -m pytest, -m ruff, and -m week09_reinforcement_learning.sr
> WEEK: 9 (folder week09_reinforcement_learning, sheet docs/lab_sheets/RL_lab_2026.pdf)
>
> Work autonomously; no questions unless truly ambiguous. Follow docs/PROJECT_RULES.md, especially the Quality gates section. Weeks are self-contained. Refer to the AI tool only as "the AI assistant" in committed files. Build ONLY from the lab sheet: do not fetch or read any other student's repository, notebook or solution. Keep context small: read the sheet page by page. Add one line to docs/PROJECT_RULES.md mapping Week 9 to RL_lab_2026.pdf.
>
> PHASE 1: PLAN
> Write week09_reinforcement_learning/CHECKLIST.md mapping EVERY item to the file, results key or test that satisfies it: Task 1 table and questions (a)-(e); Task 2 design items 1-7 and the recorded quantities; Task 3 prompt requirements; Task 4 environment tests, the three synthetic TD-update tests, the concept-to-code table; Task 5 plots, evaluation, random-policy table, questions (a)-(c), optional no-exploration study; Task 6 DQN and the three loss tests; Task 7 design questions (a)-(e), simultaneous movement rules, reward, the four predictions, goal-robot test, the greedy table, plots, record, questions (a)-(d); Task 8 summary table, additional starts, six reflection questions; optional RLHF questions; Submission items 1-8. Write the single-robot MDP table and the Task 2 design in REPORT.md FIRST, from the sheet's rules, before any code.
>
> PHASE 2: IMPLEMENT (src/ with __init__.py; every file starts with: # CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.)
> - numpy for the Q-table, PyTorch (CPU, fixed seeds) for DQN, matplotlib for plots. No RL library. NO path search, planner or action filter inside the learner or evaluation code; BFS / value iteration are allowed only inside test files as independent oracles.
> - Single-robot env: 5x5, obstacles {(0,2),(1,2),(3,2),(4,2)}, start (2,0), goal (2,4), actions 0..4 = Up, Down, Left, Right, Wait, invalid move or boundary leaves the robot in place, rewards +10 goal / -1 invalid / -0.1 otherwise (mutually exclusive), gamma 0.95, goal = true termination, 40-step cutoff = truncation. step() returns next_state taken BEFORE reset, reward, terminated, truncated, info; a set-position test mode. Q-table 25x5, index 5r+c.
> - Q-learning: alpha 0.2, zero init, seed 7, 1500 episodes, epsilon linear 1 -> 0.05 over the first 1200 episodes, random tie-breaking in training, FIXED tie-breaking (lowest action index) in greedy evaluation, no exploration or updates in evaluation, bootstrap on truncation, no bootstrap on termination.
> - Record per episode: return, goal reached, epsilon, invalid moves, timeouts; final greedy trajectory and length. Moving average window 50.
> - Random-policy baseline: 100 seeded episodes, same map and cutoff. Optional no-exploration study: fresh Q-table, epsilon 0, random tie-breaking, two seeds, other settings fixed.
> - DQN: one-hot 25 -> 64 ReLU -> 64 ReLU -> 5 linear; replay capacity 20000, batch 64, 500 warm-up steps, one optimizer update every 4 env steps, target sync every 250 optimizer updates (target initialised from online), Adam lr 0.001, MSE TD loss, targets under torch.no_grad(), reward-only target on termination and bootstrap on truncation, 12000 env steps, seed 7, epsilon linear 1 -> 0.05 over the first 80% of training; the loss uses gather on the recorded action.
> - Two-robot DQN: A (2,0)->(2,4), B (2,4)->(2,0); input = concatenated two 25-dim one-hots (50), 25 outputs, joint action j = 5*aA + aB, decode with divmod(j,5); both moves computed from the same old state; a robot at its goal stays regardless of action; collision = same final cell or swap (entering a waiting robot's cell is a collision; following into a cell just vacated is allowed); on collision keep old positions and terminate; reward -10 on attempted collision else -0.1 - b + 5k + 5I (b = invalid moves by robots not at goal, k = newly arrived, I = both arrived), collision overrides; terminate on collision or both arrived; truncate at 40 joint steps. 60000 env steps, seed 7, DQN settings from Task 6 (state the epsilon schedule assumption in the report). Record success, collision, timeout, invalid moves and steps; print the table of both positions after each greedy joint step; plot both trajectories with time labels.
> - One CLI (python -m week09_reinforcement_learning.src.cli) regenerating every result. Run extra seeds (Q-learning 5 seeds; DQN single robot 5 seeds; two-robot DQN seeds 7, 8, 9, and one larger-budget run if seed 7 fails) and report exact counts. Keep failed runs and report them honestly; never substitute a planned path.
> - Record package versions, seeds and budgets in results/versions.json.
>
> PHASE 3: TESTS (real, non-trivial)
> - Environment: the five sheet cases ((0,0) up -> stay, -1; (1,1) right -> stay, -1; (2,1) right -> (2,2), -0.1; (2,1) wait -> stay, -0.1; (2,3) right -> (2,4), +10, terminated), the 40-step truncation, boundaries and every obstacle, and an independent BFS oracle in the test file giving the shortest route length.
> - TD update, expected values computed by hand: Q=0.4, r=1, max next Q=2, alpha 0.2, gamma 0.95 -> target 2.9, new Q 0.9; terminal reward 5 -> target 5, new Q 1.32; truncated r=1 -> target 2.9, new Q 0.9 (only termination ignores the next-state value).
> - Q-learning vs oracle: value iteration on the MDP in the test file; the learned greedy policy reaches the goal in the optimal number of steps.
> - DQN loss tests: non-terminal r=1 max target value 2 -> target 2.9; terminal r=5 -> 5; truncated r=1 max 2 -> 2.9; the loss uses Q(s, recorded action); gradients do not reach the target network; target network sync happens exactly every 250 updates; replay buffer capacity and sampling.
> - Two-robot predictions: (2,1),(2,3) right/left -> same-cell collision; (2,1),(2,2) right/left -> swap collision; (2,1),(2,2) right/right -> allowed, final cells (2,2),(2,3); (2,1),(2,2) up/wait -> allowed, A to (1,1), B stays. Plus: a robot at its goal stays and gets no repeated arrival reward; collision overrides rewards; joint action encode/decode round trip for all 25 actions; one-hot dimensions 50 and 25 outputs; blocked move into an obstacle becomes a stay and can create a same-cell collision.
> - Seeded reproducibility (same seed gives identical results, different seed differs); finite outputs; learning curve improves.
> - Three real mutation tests monkeypatching the ACTUAL src functions (for example bootstrap at termination, ignore the swap check, skip the target-network update) each asserting a test fails. No self-comparison.
>
> PHASE 4: RESULTS (full precision in results/)
> env_tests.json, td_update_tests.json, qlearning_training.json, qlearning_eval.json, random_policy.json, no_exploration_study.json, dqn_loss_tests.json, dqn_training.json, dqn_eval.json, two_robot_env_tests.json, two_robot_training.json, two_robot_eval.json (position table and outcomes), additional_starts.json (single robot from (0,0); two robots A (0,0), B (4,4), no retraining), comparison_table.json, multi_seed.json, versions.json, plus PNG plots (training curves, greedy trajectory on the grid, two-robot trajectories). Do not compare raw returns of the one-robot and two-robot tasks; state that a repeated deterministic greedy rollout is not an independent trial.
>
> PHASE 5: DOCS
> README.md (how to run, versions) and REPORT.md following the Submission list 1-8 in order, answering every lettered question and Think About It from real results. The six Task 8 reflection questions are my experience: leave each as a TODO(student) with one factual line about what the AI assistant produced, never invented experience. The optional RLHF questions: answer conceptually. Log the exact prompt in docs/prompts/week09_prompt.md, tick or add Week 9 in the root README.md table.
>
> PHASE 6: GATES (real output only)
> 1. ruff check . and pytest -q -rs on the whole repo.
> 2. Fresh-clone gate: commit locally, git clone . $env:TEMP\fresh_w9, then ruff, pytest and the Week 9 CLI with C:\Users\Samar\documents\CS-F407-AI-Labs\.venv\Scripts\python.exe, no pip install -e.
> 3. One audit pass against the sheet; fix every gap in one pass.
> 4. Conventional Commits, git push, git status clean and HEAD equals origin/main.

---

## Structured Specification Prompts Used with the AI Assistant

### Prompt A — Task 3 (Single-Robot Environment & Tabular Q-Learning)
Implement tabular Q-learning in Python using NumPy for the 5x5 warehouse environment specified in `RL_lab_2026.pdf`: obstacle set `{(0,2), (1,2), (3,2), (4,2)}`, start `(2,0)`, goal `(2,4)`, action codes `0..4` (`up, down, left, right, wait`), stay-in-place on boundary/obstacle moves, mutually exclusive rewards (`+10` goal, `-1` invalid, `-0.1` otherwise), `gamma=0.95`, `alpha=0.2`, zero-initialized `(25, 5)` Q-table indexed by `5*r + c`, seed `7`, `1,500` episodes, linear epsilon decay `1.0 -> 0.05` over the first `1,200` episodes, random tie-breaking during training, deterministic lowest-index tie-breaking during greedy evaluation (no exploration or updates), 40-step truncation cutoff, separate `terminated`/`truncated` flags, bootstrap at truncation only, and `next_state` taken prior to reset, plus an explicit `set_position` inspection mode and no path search or RL library.

### Prompt B — Task 6 (Single-Robot PyTorch DQN)
Extend the validated single-robot program to CPU PyTorch DQN (`25 -> 64 ReLU -> 64 ReLU -> 5 linear`) keeping environment, rewards, start, goal, and `gamma=0.95` unchanged. Use a 20,000-transition replay buffer, batch size 64, 500 warm-up steps, one Adam (`lr=0.001`) update every 4 environment steps, MSE TD loss gathering `Q(s, a)` on the recorded action, detached targets under `torch.no_grad()`, target network initialized from online weights and synchronized every 250 optimizer updates, `12,000` environment steps with seed `7`, linear epsilon decay `1.0 -> 0.05` over the first 80% of steps (`9,600`), and separate loss/gradient/sync tests.

### Prompt C — Task 7 (Two-Robot Joint DQN & Collision Avoidance)
Extend the environment and DQN controller to two robots (`A: (2,0)->(2,4)`, `B: (2,4)->(2,0)`) using concatenated 50-dim one-hot state inputs and 25 joint actions (`j = 5*aA + aB`, `divmod(j, 5)`), computing simultaneous moves from the same old state, keeping goal-reached robots stationary regardless of requested action, terminating with `-10` (retaining old positions) on same-cell or swap collisions, allowing following into vacated cells, using team reward `-0.1 - b + 5*k + 5*I` otherwise, truncating at 40 joint steps, running 60,000 steps with seed 7 and Task 6 DQN settings (no planner or action filter), logging the joint greedy position table, plotting trajectories with time labels, and testing all predictions.
