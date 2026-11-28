# CS F407: Artificial Intelligence Lab - Week 9 Report
## Reinforcement Learning and Deep RL (Warehouse Navigation)

**Author:** Samar Talwar  
**Course:** CS F407 (Artificial Intelligence), BITS Pilani Goa Campus  
**Source Sheet:** [RL_lab_2026.pdf](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/docs/lab_sheets/RL_lab_2026.pdf)  
**Results Source:** All reported numbers are drawn directly from unrounded machine outputs in `week09_reinforcement_learning/results/`.

---

## 1. Single-Robot MDP and Agent Design (Submission Item 1)

### 1.1 Task 1: MDP Formulation Table

| Component | Specification |
|---|---|
| **State ($S$)** | Robot grid coordinate $(r, c)$ with $r, c \in \{0, 1, 2, 3, 4\}$ (rows increase downwards, columns rightwards), excluding obstacle cells $\{(0, 2), (1, 2), (3, 2), (4, 2)\}$ (21 free cells; mapped to flattened index $5r + c \in \{0, \dots, 24\}$). |
| **Actions ($A$)** | Five discrete actions encoded as integers `0..4`: `0 = Up` $(-1, 0)$, `1 = Down` $(+1, 0)$, `2 = Left` $(0, -1)$, `3 = Right` $(0, +1)$, `4 = Wait` $(0, 0)$. |
| **Transition rule ($p$)** | Deterministic transition $s' = T(s, a)$. Proposed cell $(r + \Delta r, c + \Delta c)$ is accepted if in bounds ($0 \le r', c' \le 4$) and not an obstacle; otherwise the move fails and the robot remains at $(r, c)$. `Wait` leaves the robot at $(r, c)$. |
| **Reward ($R$)** | Mutually exclusive immediate reward with discount $\gamma = 0.95$: $+10$ upon reaching $G = (2, 4)$; $-1$ upon attempting an obstacle or boundary move (invalid move); $-0.1$ for any other valid action, including `Wait`. |
| **Initial state ($s_0$)** | Default start cell $S = (2, 0)$. |
| **Terminal outcome** | Reaching $G = (2, 4)$ is true task termination (`terminated = True`, zero continuation value). An external 40-step cutoff stops unfinished rollouts as truncation (`truncated = True`), not task termination. |

#### Task 1 Conceptual Questions (a)–(e)

- **(a) What information is necessary to specify the state?**  
  Only the robot's current coordinate $(r, c)$ (or index $5r + c$) is necessary. Because transitions and rewards depend solely on the current cell and chosen action, trajectory history and step count are not part of the underlying MDP state.
- **(b) Why is the current position sufficient when the map and goal are fixed?**  
  With static walls, fixed obstacles $\{(0, 2), (1, 2), (3, 2), (4, 2)\}$, and a fixed goal $(2, 4)$, the transition probabilities and expected rewards satisfy the Markov property given $(r, c)$ alone: future states and rewards are conditionally independent of past positions given the current cell.
- **(c) Is the transition rule deterministic?**  
  Yes. Every state–action pair $(s, a)$ produces a single unique next state $s'$ with probability $1$.
- **(d) What is the shortest valid route from $S$ to $G$?**  
  Passing through the doorway at $(2, 2)$, the shortest route has length **4 steps** (`Right, Right, Right, Right` = action sequence `[3, 3, 3, 3]`):
  $$(2, 0) \to (2, 1) \to (2, 2) \to (2, 3) \to (2, 4)$$
  Its total undiscounted return is $3 \times (-0.1) + 10 = 9.7$.
- **(e) Is finding that route by search the same process as learning action values from experience?**  
  No. Graph search (e.g., BFS or A\*) requires an explicit transition model and goal test upfront and computes a path directly without estimating action values over unvisited or suboptimal choices. Tabular Q-learning starts without knowledge of the map or goal location and estimates $Q(s, a)$ iteratively from observed transitions $(s, a, r, s', \text{terminated})$ via temporal-difference updates.

---

### 1.2 Task 2: Learning Agent Design (Items 1–7)

1. **Grid and robot position representation:**  
   Represent the warehouse as a $5 \times 5$ grid (`rows 0..4`, `cols 0..4`) with obstacle set `frozenset({(0, 2), (1, 2), (3, 2), (4, 2)})`. Represent the robot position as a `(r, c)` tuple mapped bijectively to `state_idx = 5 * r + c`.
2. **How `reset` and `step` work:**  
   - `reset(start=None)` initializes the robot at `(2, 0)` (or an explicit valid cell), sets `steps = 0`, and returns the starting `(r, c)` position. A separate `set_position(pos, steps=0)` test mode allows deterministic inspection of single transitions without training.
   - `step(action)` computes the candidate position from `(r, c)` and `action`, retains `(r, c)` on boundary/obstacle collisions, increments `steps`, assigns mutually exclusive reward (`+10`, `-1`, or `-0.1`), sets `terminated = (next_pos == goal)` and `truncated = (not terminated) and (steps >= 40)`, and returns `(next_pos, reward, terminated, truncated, info)` **before** any external reset is invoked.
3. **Q-table indexing:**  
   Use a NumPy array of shape `(25, 5)` initialized to zeros (`dtype=np.float64`), where row `5 * r + c` corresponds to cell `(r, c)` and columns `0..4` correspond to `Up, Down, Left, Right, Wait`. Obstacle rows remain unused (`0.0`).
4. **Epsilon-greedy action selection:**  
   Draw $u \sim \text{Uniform}(0, 1)$. If $u < \varepsilon$, sample action uniformly from `{0, 1, 2, 3, 4}`. Otherwise pick an action maximizing $Q[s, \cdot]$, breaking ties **randomly** during training (`rng.choice` over maximizing indices) and **deterministically by lowest action index** during greedy evaluation. During training, decay $\varepsilon$ linearly from `1.0` to `0.05` over the first `1,200` episodes, then hold at `0.05` for episodes `1,200..1,499`.
5. **How the terminal flag enters the Q-learning target:**  
   $$y = \begin{cases} r, & \text{if } \text{terminated is True}, \\ r + \gamma \max_{a'} Q(s', a'), & \text{otherwise (including truncation)}, \end{cases}$$
   with $\gamma = 0.95$ and $Q(s, a) \leftarrow Q(s, a) + \alpha (y - Q(s, a))$ using $\alpha = 0.2$. Truncation stops the rollout at 40 steps without zeroing out the future value estimate $Q(s', a')$.
6. **When an episode stops:**  
   An episode terminates immediately upon `terminated` (reaching `(2, 4)`) or truncates upon `truncated` (`steps == 40`). The training loop completes the TD update using the `next_state` returned by `step()` before calling `env.reset()` for the next episode.
7. **How training and evaluation differ:**  
   - **Training:** Runs 1,500 episodes with $\varepsilon$-greedy exploration ($\varepsilon: 1.0 \to 0.05$), random tie-breaking, and Q-table TD updates after every step.
   - **Evaluation:** Runs with $\varepsilon = 0.0$, fixed lowest-index tie-breaking, and **no updates** to the Q-table, tracing a single deterministic greedy rollout per starting position.

#### Planned Recorded Quantities (Task 2)
- **Per training episode:** `return`, `goal_reached`, `epsilon`, `invalid_moves`, `timeout` (`truncated`), and `steps`, summarized with a 50-episode moving average.
- **Greedy evaluation:** `trajectory` (sequence of `(r, c)` positions), `actions`, `length` (steps), `goal_reached`, `timeout`, `invalid_moves`, and `return`.
- **Random-policy baseline (100 seeded episodes):** `goal_reached_count`, `success_fraction`, `timeout_count`, `timeout_fraction`, `mean_steps_successful`, `total_invalid_moves`, and `mean_invalid_moves`.

---

## 2. Final Python Programs for Q-Learning and DQN (Submission Item 2)

### 2.1 Module Inventory
- [env.py](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/src/env.py): `SingleRobotWarehouseEnv`, `pos_to_index`, `pos_to_one_hot`, `propose_single_move`, `inspect_single_step`, and shared deterministic rollout helper `rollout_single_robot_policy`.
- [q_learning.py](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/src/q_learning.py): `create_q_table`, `linear_epsilon`, `select_epsilon_greedy_action`, `compute_td_target`, `q_learning_update`, `train_q_learning`, `evaluate_greedy_q_policy`, and `run_random_policy_baseline`.
- [dqn.py](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/src/dqn.py): `QNetwork` (`state_dim -> 64 ReLU -> 64 ReLU -> action_dim`), `ReplayBuffer`, `compute_dqn_loss`, `select_dqn_action`, `sync_target_network`, `train_dqn`, and `evaluate_greedy_dqn`.
- [two_robot_env.py](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/src/two_robot_env.py): `TwoRobotWarehouseEnv`, `encode_joint_action`, `decode_joint_action`, `encode_joint_state`, and `inspect_two_robot_step`.
- [plotting.py](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/src/plotting.py) & [cli.py](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/src/cli.py): plots and end-to-end experiment runner.

### 2.2 Task 6 Design Comparison: What Changes vs. Remains the Same

| Aspect | Remains Unchanged from Q-Learning | Changes in DQN |
|---|---|---|
| **Environment** | $5 \times 5$ grid, obstacles, start `(2,0)`, goal `(2,4)`, rewards `+10 / -1 / -0.1`, $\gamma = 0.95$, 40-step truncation. | Observations encoded as 25-dim float32 one-hot vectors (50-dim for two robots). |
| **Action Representation** | 5 discrete actions (`0..4`), $\varepsilon$-greedy exploration during training, deterministic lowest-index tie-breaking at evaluation. | 5 linear network outputs (`QNetwork`) replace table columns (25 outputs for two robots). |
| **Update Mechanics** | One-step TD target $y = r + \gamma (1 - d) \max_{a'} Q(s', a')$ with $d = 1$ only on true termination. | Table entry update $Q \leftarrow Q + \alpha(y - Q)$ replaced by mini-batch (`64`) MSE loss on `Q_online(s, a)` gathered at recorded `a`, Adam (`lr=0.001`), replay buffer (`20,000`, warm-up `500`, update every `4` env steps), and detached `target_net` synced every `250` optimizer updates. |
| **Budget & Schedule** | Evaluation remains greedy ($\varepsilon = 0$, no updates). | Step-based budget (`12,000` single-robot; `60,000` two-robot) with linear $\varepsilon$ decay `1.0 -> 0.05` over the first `80%` of steps. |

---

## 3. Prompts and Corrections (Submission Item 3)

The complete prompt log (including the Task 3, Task 6, and Task 7 specifications passed to the AI assistant) is recorded verbatim in [week09_prompt.md](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/docs/prompts/week09_prompt.md) and summarized in [prompt_log.md](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/docs/prompt_log.md).

### Key Verification & Corrections After Review
1. **Mutually exclusive goal vs. boundary rule at `(2, 4)`:** During initial testing of `test_single_robot_all_boundaries_and_obstacles`, stepping `Right` from `(2, 4)` hit the goal check first (`+10`, `terminated=True`) rather than returning `-1`. This confirmed that `SingleRobotWarehouseEnv.step` obeys the sheet's mutually exclusive reward precedence (`goal > invalid > step`), and the non-goal boundary test filter was updated to exclude `DEFAULT_GOAL`.
2. **Import & helper cleanup:** Removed duplicate single-robot rollout logic between Q-learning and DQN evaluation by extracting `rollout_single_robot_policy` in `env.py`, and fixed an initial `ACTION_LEFT` import source in `cli.py` and Ruff `E501` line lengths.
3. **Target isolation & `gather` confirmation:** Verified by gradient and bias-perturbation tests (`dqn_loss_tests.json`) that unchosen action outputs have zero effect on loss and `target_net` parameters accumulate `0.0` gradient norm.

---

## 4. Environment, TD-Update, DQN Loss & Two-Robot Tests (Submission Item 4)

### 4.1 Single-Robot Environment Tests (`results/env_tests.json`)

| Start Pos | Action | Next Pos | Reward | Terminated | Truncated | Invalid Move | Expected vs. Observed |
|---|---|---|---|---|---|---|---|
| `(0, 0)` | `up` (`0`) | `(0, 0)` | `-1.0` | `False` | `False` | `True` | Stay at `(0,0)`, `-1`, no term — **Match** |
| `(1, 1)` | `right` (`3`) | `(1, 1)` | `-1.0` | `False` | `False` | `True` | Stay at `(1,1)`, `-1`, no term — **Match** |
| `(2, 1)` | `right` (`3`) | `(2, 2)` | `-0.1` | `False` | `False` | `False` | Move to `(2,2)`, `-0.1` — **Match** |
| `(2, 1)` | `wait` (`4`) | `(2, 1)` | `-0.1` | `False` | `False` | `False` | Stay at `(2,1)`, `-0.1` — **Match** |
| `(2, 3)` | `right` (`3`) | `(2, 4)` | `+10.0` | `True` | `False` | `False` | Reach `(2,4)`, `+10`, terminate — **Match** |

- **40-step truncation rollout:** Stepping `Wait` 40 times from `(2, 0)` ends at step `40` with `next_pos=[2, 0]`, `reward=-0.1`, `terminated=False`, `truncated=True`, and `env.pos == (2, 0)` unchanged until explicit `reset()`.
- **All boundaries & obstacles:** All four outer edges and all four obstacle cells `{(0,2), (1,2), (3,2), (4,2)}` return stay-in-place and `reward=-1.0`.
- **Independent BFS Oracle (`test_bfs_shortest_path_oracle`):** Shortest valid path length from `(2, 0)` to `(2, 4)` is **4 steps** (`6` from `(0, 0)`).

### 4.2 Tabular TD-Update Synthetic Tests (`results/td_update_tests.json`) & Concept Table

Using $Q(s, a) = 0.4$, $\max_{a'} Q(s', a') = 2.0$, $\alpha = 0.2$, $\gamma = 0.95$:

| Case | $r$ | `terminated` | `truncated` | Expected Target | Measured Target | Expected New $Q$ | Measured New $Q$ |
|---|---|---|---|---|---|---|---|
| **Non-terminal** | `1.0` | `False` | `False` | `2.9` | `2.9` | `0.9` | `0.9` |
| **Terminal** | `5.0` | `True` | `False` | `5.0` | `5.0` | `1.32` | `1.32` |
| **Truncated** | `1.0` | `False` | `True` | `2.9` | `2.9` | `0.9` | `0.9` |

- **Which case should ignore the next-state value?** Only the **true terminal** case (`terminated=True`) ignores $\gamma \max_{a'} Q(s', a')$. The truncated case still bootstraps from $Q(s', a')$ because the 40-step horizon is an external collection cutoff rather than task failure.
- **Value Iteration Oracle (`test_qlearning_matches_value_iteration_oracle`):** Independent Value Iteration yields optimal step count **4** from `(2, 0)` and $V^*(2, 0) \approx 7.3675$; the learned Q-table matches both the 4-step optimal path and $V^*(2, 0)$.

#### Task 4 Concept-to-Code Mapping Table

| Concept | Function / Lines |
|---|---|
| **State and action representation** | `pos_to_index` (`env.py:46-49`), `ACTION_DELTAS` / `ACTION_NAMES` (`env.py:20-28`), `create_q_table` (`q_learning.py:23-25`) |
| **Reward and termination** | `SingleRobotWarehouseEnv.step` (`env.py:123-151`) |
| **Epsilon-greedy action choice** | `select_epsilon_greedy_action` (`q_learning.py:41-59`), `linear_epsilon` (`q_learning.py:28-38`) |
| **TD target and Q-table update** | `compute_td_target` (`q_learning.py:62-77`), `q_learning_update` (`q_learning.py:80-102`) |
| **Training and greedy evaluation** | `train_q_learning` (`q_learning.py:121-226`), `evaluate_greedy_q_policy` (`q_learning.py:229-246`) |

### 4.3 DQN Loss, Gradient Isolation & Replay Tests (`results/dqn_loss_tests.json`)

With $Q_\theta(s, a_{\text{rec}}) = 0.4$ (other actions nonzero) and $\max_{a'} Q_{\theta^-}(s', a') = 2.0$, $\gamma = 0.95$:
- **Non-terminal (`r=1.0`):** `q_selected = 0.4000`, `target = 2.9000`.
- **Terminal (`r=5.0`):** `q_selected = 0.4000`, `target = 5.0000`.
- **Truncated (`r=1.0`):** `q_selected = 0.4000`, `target = 2.9000`.
- **Batch MSE loss:** `11.2200` (exact match to $((0.4 - 2.9)^2 + (0.4 - 5.0)^2 + (0.4 - 2.9)^2)/3 = 11.22$).
- **Recorded-action `gather` check:** Perturbing unrecorded action output biases (`bias[0] = -999.0`) leaves the loss unchanged (`test_dqn_loss_targets_and_gather`).
- **Gradient isolation:** `online_grad_abs_sum = 6.4000`, `target_grad_abs_sum = 0.0` (`test_dqn_no_gradients_to_target`).
- **Target sync & replay buffer:** Sync fires strictly every `250` optimizer updates (`[250, 500]` in a 2,500-step check), and `ReplayBuffer` enforces FIFO capacity eviction (`len = 5` after 8 pushes at capacity 5).

#### Task 6 DQN Concept-to-Code Mapping Table

| Concept | Function / Lines |
|---|---|
| **Replay buffer** | `ReplayBuffer`, `ReplayBuffer.push` (`dqn.py:43-79`) |
| **Batch sampling** | `ReplayBuffer.sample` (`dqn.py:81-96`) |
| **Recorded-action gather & TD target** | `compute_dqn_loss`: `q_all.gather(1, actions.unsqueeze(1)).squeeze(1)` & `torch.no_grad()` block (`dqn.py:99-123`) |
| **Optimizer step** | `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()` inside `train_dqn` (`dqn.py:257-272`) |
| **Target-network synchronization** | `sync_target_network` (`dqn.py:147-149`), triggered every 250 updates (`dqn.py:274-276`) |

### 4.4 Two-Robot Environment Prediction Tests (`results/two_robot_env_tests.json`)

| Old `(A, B)` | Actions `(A, B)` | Prediction | Observed Next `(A, B)` | Reward | Terminated |
|---|---|---|---|---|---|
| `(2,1), (2,3)` | `right`, `left` | Same-cell collision at `(2,2)`, keep old, `-10`, term | `(2,1), (2,3)` | `-10.0` | `True` |
| `(2,1), (2,2)` | `right`, `left` | Swap collision, keep old, `-10`, term | `(2,1), (2,2)` | `-10.0` | `True` |
| `(2,1), (2,2)` | `right`, `right` | Allowed follow into vacated cell: `(2,2), (2,3)`, `-0.1` | `(2,2), (2,3)` | `-0.1` | `False` |
| `(2,1), (2,2)` | `up`, `wait` | Allowed: A to `(1,1)`, B stays `(2,2)`, `-0.1` | `(1,1), (2,2)` | `-0.1` | `False` |

Additional edge cases verified in `two_robot_env_tests.json` and `test_week09_rl.py`:
- **Goal-stay & no repeated arrival reward:** A at `(2,4)` requesting `right`, B at `(2,1)` `wait` $\to$ A stays at `(2,4)`, `invalid_moves = 0`, `newly_arrived = 0`, `reward = -0.1`.
- **Collision override:** A at `(2,3)` moving `right` into `(2,4)` occupied by waiting B $\to$ collision overrides arrival reward (`reward = -10.0`, `terminated = True`, old positions kept).
- **Obstacle-stay collision:** A at `(0,1)` moving `right` into obstacle `(0,2)` stays at `(0,1)`, colliding with B moving `right` from `(0,0)` into `(0,1)` (`same_cell_collision = True`, `reward = -10.0`).
- **Joint action round-trip & network dims:** All `25` joint actions encode/decode bijectively; input dimension `50`, output dimension `25`.

---

## 5. Training Plots and Greedy Trajectories (Submission Item 5)

### 5.1 Tabular Q-Learning (`seed=7`, `1,500` episodes, MA window = `50`)

![Tabular Q-Learning Training Curves](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/results/qlearning_training_curves.png)
![Tabular Q-Learning Greedy Trajectory](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/results/qlearning_greedy_trajectory.png)

- **Training totals (`qlearning_training.json`):** `1,334` goals reached, `166` timeouts, `2,590` invalid moves; final 50-episode moving average return = `9.6540`, success rate = `1.0000`.
- **Greedy evaluation (`qlearning_eval.json`):** `[(2,0), (2,1), (2,2), (2,3), (2,4)]` via actions `['right', 'right', 'right', 'right']` — length **4 steps** (matches the Task 1 / BFS / VI optimum), `0` invalid moves, return `9.7000`.

### 5.2 Random-Policy Baseline, Questions (a)–(c), and No-Exploration Study

| Measure | Random Policy (100 ep, seed 7) | Greedy Q-Policy (default start) |
|---|---|---|
| **Goal reached** | `18 / 100` (`0.1800` fraction) | `True` (`1` deterministic rollout) |
| **Steps to goal, if successful** | `26.9444` mean across 18 runs | `4` |
| **Timeouts** | `82 / 100` (`0.8200` fraction) | `False` (`0`) |
| **Invalid moves** | `986` total (`9.8600` mean / episode) | `0` |

- **(a) Why might the training curve remain noisy after a good route is learned?**  
  Because $\varepsilon$ decays only down to `0.05` (never zero), the agent still executes a uniform random action on `5%` of steps, occasionally stepping off the optimal corridor, hitting obstacles (`-1.0`), or stalling (`-0.1`).
- **(b) Does a high training return necessarily imply a good greedy policy?**  
  No. If early exploratory reward variance or optimism biases an action at one state, or if training reward came from lucky exploratory paths before Q-values settled, greedy action selection ($\varepsilon=0$) can still loop or fail—or conversely, training returns may look low due to high $\varepsilon$ while the underlying greedy policy is already optimal. Direct $\varepsilon=0$ evaluation is required.
- **(c) What is the difference between the learning rate $\alpha$ and the exploration probability $\varepsilon$?**  
  $\alpha$ controls the **update step size** in $Q(s, a) \leftarrow Q(s, a) + \alpha(y - Q(s, a))$ (how fast estimates track new TD targets). $\varepsilon$ controls **behavioural exploration** during action selection (how often the agent picks a random action instead of $\arg\max_a Q(s, a)$).
- **Optional no-exploration study (`no_exploration_study.json`, $\varepsilon = 0$, seeds `7` and `8`):**  
  Both seed `7` (`1,497 / 1,500` training goals, greedy length `4`, return `9.7`) and seed `8` (`1,496 / 1,500` training goals, greedy length `4`, return `9.7`) learned the optimal 4-step route without explicit $\varepsilon > 0$. Because `Q` starts at `0.0` everywhere while non-goal actions immediately return negative rewards (`-0.1` or `-1.0`), tried suboptimal actions drop below `0.0`, causing **random tie-breaking** among untried `0.0` actions to explore systematically until the `+10` goal is found.

### 5.3 Single-Robot DQN (`seed=7`, `12,000` steps, MA window = `50`)

![Single-Robot DQN Training Curves](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/results/dqn_training_curves.png)
![Single-Robot DQN Greedy Trajectory](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/results/dqn_greedy_trajectory.png)

- **Training totals (`dqn_training.json`):** `1,350` completed episodes, `2,876` optimizer updates, `11` target syncs (`250..2750`), `1,244` goals reached, `106` timeouts, `1,208` invalid moves; final MA-50 return = `9.6180`, final MA-50 success = `1.0000`, MSE loss dropped from `0.1924` to `0.0079`.
- **Greedy evaluation (`dqn_eval.json`):** `[(2,0), (2,1), (2,2), (2,3), (2,4)]`, length **4 steps**, `0` invalid moves, return `9.7000` — identical to tabular Q-learning.
- **Task 6 Think About It:** This 21-free-cell grid is solved cleanly by a $25 \times 5$ lookup table; DQN adds function approximation overhead (replay buffer, target network, mini-batch Adam steps) mainly to demonstrate deep RL mechanics. Because tabular Q-learning ran `1,500` episodes (variable step count) while DQN ran a fixed `12,000` environment steps, these budgets do not establish which method is more sample-efficient.

---

## 6. Two-Robot Specification and Results (Submission Item 6)

### 6.1 Task 7 Design Questions (a)–(e)
- **(a) Why observing only A's position is insufficient:** If the controller only knows $p_A$, it cannot observe whether B is blocking `(2,2)`, approaching `(2,1)`, or waiting at `(2,0)`, making collision outcomes and optimal yielding non-Markovian.
- **(b) Joint state representation:** Concatenate two 25-dim one-hot position vectors (`encode_joint_state(pos_a, pos_b)`) into a 50-dim vector: indices `0..24` encode $p_A$ and `25..49` encode $p_B$.
- **(c) Number of joint actions:** $5 \times 5 = 25$, encoded via $j = 5a_A + a_B$ and decoded via `divmod(j, 5)`.
- **(d) Possible collision-free route:** A crosses straight along row 2 (`(2,0)->(2,1)->(2,2)->(2,3)->(2,4)` in 4 steps) while B steps aside into row 3 (`(2,4)->(3,4)->(3,3)`), lets A pass the doorway, and then moves up to `(2,3)->(2,2)->(2,1)->(2,0)`.
- **(e) Where a robot needs to wait or move aside:** Because `(2,2)` is a one-cell bottleneck, one robot must wait or detour vertically into row `1` or `3` in its room (e.g., `(3,3)` or `(1,3)`) until the other clears `(2,2)`.

### 6.2 Movement, Collision, Reward & Epsilon-Schedule Specification
- **Simultaneous movement:** Both proposed moves are computed from the same old state `(old_a, old_b)`. A robot already at its goal remains there regardless of requested action (`b` counts invalid moves only for robots not yet at goal). Boundary/obstacle moves become stays.
- **Collisions:** Same final proposed cell (`prop_a == prop_b`) or swapping (`prop_a == old_b and prop_b == old_a`) constitutes a collision (including entering a waiting robot's cell; following into a vacated cell is allowed). On collision, old positions are retained, `reward = -10.0` (overriding all other terms), and the episode terminates.
- **Non-collision reward & stopping:** $r = -0.1 - b + 5k + 5I$ ($b$: invalid moves by non-goal robots; $k$: newly arrived robots, rewarded once only; $I = 1$ iff both at goal). Episode terminates on collision or both arriving; truncated at `40` joint steps.
- **Epsilon schedule assumption:** Using Task 6 settings on the `60,000`-step two-robot budget, $\varepsilon$ decays linearly from `1.0` to `0.05` over the first `80%` of training (`48,000` environment steps) and remains at `0.05` for the final `12,000` steps.

### 6.3 Two-Robot DQN Results (`seed=7`, `60,000` steps)

![Two-Robot DQN Training Curves](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/results/two_robot_training_curves.png)
![Two-Robot DQN Greedy Trajectories](file:///c:/Users/Samar/Documents/CS-F407-AI-Labs/week09_reinforcement_learning/results/two_robot_greedy_trajectories.png)

- **Training totals (`two_robot_training.json`):** `2,171` completed episodes, `14,876` optimizer updates, `59` target syncs, `585` goals reached, `646` collisions, `940` timeouts; final MA-50 return = `9.1320`, final MA-50 success = `0.7800`, final MA-50 collision = `0.0400`.
- **Greedy outcome (`two_robot_eval.json`):** `goal_reached = True`, `collision = False`, `timeout = False`, `steps = 8`, `invalid_moves = 0`, `return = 14.2000`.

#### Greedy Joint Position Table (`results/two_robot_eval.json`)

| Step | Robot A Pos | Robot B Pos | Action A | Action B | Reward | Invalid Moves |
|---|---|---|---|---|---|---|
| `0` | `(2, 0)` | `(2, 4)` | `—` | `—` | `—` | `0` |
| `1` | `(2, 1)` | `(3, 4)` | `right` | `down` | `-0.1` | `0` |
| `2` | `(2, 2)` | `(3, 3)` | `right` | `left` | `-0.1` | `0` |
| `3` | `(2, 3)` | `(4, 3)` | `right` | `down` | `-0.1` | `0` |
| `4` | `(2, 4)` | `(3, 3)` | `right` | `up` | `+4.9` | `0` |
| `5` | `(2, 4)` | `(2, 3)` | `right` (held at goal) | `up` | `-0.1` | `0` |
| `6` | `(2, 4)` | `(2, 2)` | `left` (held at goal) | `left` | `-0.1` | `0` |
| `7` | `(2, 4)` | `(2, 1)` | `right` (held at goal) | `left` | `-0.1` | `0` |
| `8` | `(2, 4)` | `(2, 0)` | `down` (held at goal) | `left` | `+9.9` | `0` |

### 6.4 Task 7 Conceptual Questions (a)–(d)
- **(a) Which robot entered the passage first?** Robot A entered the doorway `(2, 2)` first at step `2` and reached its goal `(2, 4)` at step `4`.
- **(b) Where did the other robot yield?** Robot B stepped down out of row 2 immediately on step `1` (`(2,4)->(3,4)`), yielded through `(3,3)` and `(4,3)` during steps `2–4` while A cleared row 2, and then returned up to `(2,3)` at step `5` to traverse the doorway at step `6`.
- **(c) Is avoiding collisions sufficient to count as success?** No. Avoiding collisions prevents the `-10` penalty, but both robots must reach their goals within 40 steps. As shown in `multi_seed.json`, two-robot DQN seeds `8` and `9` recorded `collision = False` and `0` invalid moves, yet timed out at 40 steps (`goal_reached = False`).
- **(d) How would the joint-action output size change for three robots?** With 5 actions per robot, three robots require $5^3 = 125$ joint-action outputs.

---

## 7. Comparison Table, Multi-Seed Outcomes & Additional Starts (Submission Item 7)

### 7.1 Three-Controller Summary Table (`results/comparison_table.json`)

| Controller | Budget & Seed | Outcome | Steps, if successful | Invalid moves |
|---|---|---|---|---|
| **Q-table, one robot** | `1,500` episodes, seed `7` | `success` | `4` | `0` |
| **DQN, one robot** | `12,000` steps, seed `7` | `success` | `4` | `0` |
| **DQN, two robots** | `60,000` steps, seed `7` | `success` | `8` | `0` |

> **Important methodological notes:**
> 1. **Do not compare raw returns between one-robot and two-robot tasks:** The single-robot task awards `+10` once, whereas the two-robot team reward awards `+5` per arrival plus `+5` on joint completion (`+14.2` here) and `-10` for collision.
> 2. **Deterministic evaluation:** Repeating a greedy rollout ($\varepsilon = 0$, fixed tie-breaking) from the same start state is identical every time and does **not** constitute independent evaluation trials.

### 7.2 Multi-Seed Reliability (`results/multi_seed.json`)

| Setting | Seeds Tested | Success Count | Exact Per-Seed Outcomes |
|---|---|---|---|
| **Tabular Q-learning (1 robot)** | `7, 8, 9, 10, 11` | `5 / 5` | All 5 succeeded in `4` steps with `0` invalid moves (`1,327–1,352` training goals each). |
| **DQN (1 robot, 12k steps)** | `7, 8, 9, 10, 11` | `5 / 5` | All 5 succeeded in `4` steps with `0` invalid moves (`1,244–1,382` training goals each). |
| **DQN (2 robots, 60k steps)** | `7, 8, 9` | `1 / 3` | Seed `7`: **success** in `8` steps (`0` invalid, `0` collision). Seed `8`: **timeout** at `40` steps (`0` invalid, `0` collision, `173/1,863` training goals). Seed `9`: **timeout** at `40` steps (`0` invalid, `0` collision, `178/1,876` training goals). |

Because primary Seed `7` succeeded in 8 steps, no larger-budget retry was triggered for Seed `7`; Seeds `8` and `9` are preserved and reported honestly as collision-free timeout failures.

### 7.3 Additional Start Positions Without Retraining (`results/additional_starts.json`)

| Controller (Trained from Default Start Only) | Additional Start | Outcome | Steps | Invalid Moves | Trajectory Summary |
|---|---|---|---|---|---|
| **Q-table, 1 robot** | `(0, 0)` | `success` | `6` | `0` | `(0,0)->(1,0)->(2,0)->(2,1)->(2,2)->(2,3)->(2,4)` |
| **DQN, 1 robot** | `(0, 0)` | `success` | `6` | `0` | `(0,0)->(0,1)->(1,1)->(2,1)->(2,2)->(2,3)->(2,4)` |
| **DQN, 2 robots** | `A=(0,0), B=(4,4)` | `success` | `10` | `0` | B traverses doorway `(2,2)` at `t=4` reaching `(2,0)` at `t=6`; A alternates `(1,1)<->(1,0)` yielding, then crosses `(2,1)->(2,2)->(2,3)->(2,4)` at `t=7..10`. |

**Explanation:** Policies trained from a single fixed start are only guaranteed to perform well on states visited adequately during $\varepsilon$-greedy exploration. Because early random exploration wandered into the corner cells `(0,0)` and `(4,4)` often enough, both single-robot controllers found shortest 6-step paths from `(0,0)` and the two-robot DQN generalized to a 10-step collision-free swap from `(0,0), (4,4)`—though without retraining, A exhibited minor back-and-forth oscillation (`(1,1)<->(1,0)`) while waiting rather than optimal standing still.

---

## 8. Environment Metadata, Reflection & Optional RLHF (Submission Item 8)

### 8.1 Reproducibility Metadata (`results/versions.json`)
- **Python / Platform / Device:** Python `3.13.1`, `Windows-11-10.0.26200-SP0`, `cpu`
- **Packages:** `numpy 2.5.3`, `torch 2.14.0+cpu`, `matplotlib 3.11.2`
- **Budgets & Seeds:** Q-learning `1,500` episodes (`1,200` $\varepsilon$-decay), DQN 1-robot `12,000` steps (`9,600` $\varepsilon$-decay), DQN 2-robot `60,000` steps (`48,000` $\varepsilon$-decay); primary seed `7`.

### 8.2 Task 8 Reflection Questions

1. **Which parts of the design did you specify before requesting code?**  
   - `TODO(student)`: Replace with your personal reflection. *Factual AI-assistant trace:* Before coding, `CHECKLIST.md` and `REPORT.md` Section 1 specified the single-robot MDP table, 25x5 Q-table indexing (`5r+c`), $\varepsilon$-greedy tie-breaking rules, termination vs. truncation TD targets, and recorded quantities.
2. **Did the LLM change any rewards, stopping rules, or algorithm details?**  
   - `TODO(student)`: Replace with your personal reflection. *Factual AI-assistant trace:* The AI assistant implemented the exact `+10 / -1 / -0.1` single-robot rewards, `-10` / `-0.1 - b + 5k + 5I` two-robot rewards, 40-step truncation cutoff, and `250`-update target sync schedule specified in the prompts without altering any rule.
3. **Which errors did your tests reveal?**  
   - `TODO(student)`: Replace with your personal reflection. *Factual AI-assistant trace:* Running `test_single_robot_all_boundaries_and_obstacles` revealed that evaluating a boundary move from goal cell `(2,4)` yields `+10` (goal reward precedence) rather than `-1`, confirming mutually exclusive reward order and refining the non-goal boundary test filter.
4. **Did the code use a replay buffer and target network as requested?**  
   - `TODO(student)`: Replace with your personal reflection. *Factual AI-assistant trace:* The AI assistant implemented `ReplayBuffer` (capacity `20,000`, uniform minibatch sampling of `64`) and `target_net` (`torch.no_grad()` targets synced via `sync_target_network` every `250` optimizer updates, verified by zero target gradients and spy assertions).
5. **Which generated functions can you now explain without consulting the LLM?**  
   - `TODO(student)`: Replace with your personal reflection. *Factual AI-assistant trace:* The AI assistant modularized the code into separate documented helpers (`SingleRobotWarehouseEnv.step`, `compute_td_target`, `q_learning_update`, `compute_dqn_loss`, and `TwoRobotWarehouseEnv.step`) mapped in Section 4's concept tables.
6. **What did you change, and what evidence shows the change was correct?**  
   - `TODO(student)`: Replace with your personal reflection. *Factual AI-assistant trace:* After test feedback and review, `rollout_single_robot_policy` was extracted to unify Q-learning and DQN greedy evaluation and non-goal boundary checks excluded `(2,4)`, with all 22 pytest cases (including BFS/VI oracles and 3 mutation tests) and `cli.py` passing afterwards.

### 8.3 Optional Section 8.1: Connecting the Exercise to RLHF

1. **What feedback would people provide?**  
   Human reviewers would provide **pairwise preference labels** (e.g., $\tau_1 \succ \tau_2$, or tie) comparing pairs of recorded two-robot trajectories based on qualitative criteria such as avoiding near-collisions or eliminating unnecessary waiting/oscillation.
2. **What would a learned reward model predict?**  
   A learned reward model $r_\phi(s, a)$ (or trajectory score $R_\phi(\tau) = \sum_t r_\phi(s_t, a_t)$ trained via Bradley–Terry cross-entropy on human pairwise preferences) predicts a scalar **preference-aligned reward** whose difference matches the log-odds that humans prefer one trajectory over another.
3. **How could an RL agent use that reward model?**  
   The RL agent replaces (or augments) the hand-engineered reward signal during experience collection / policy optimization with the predicted scalar rewards $r_\phi(s_t, a_t)$ (typically combined with a regularization penalty such as KL-divergence from a reference policy in language/control settings) and optimizes expected return via Q-learning, DQN, or policy gradient methods.
4. **Does editing the hand-written collision penalty train a reward model? Why is this different from learning a reward from preferences?**  
   No. Changing the collision penalty from `-10` to `-20` is **manual reward engineering**—a programmer adjusts a hard-coded formula directly using domain intuition. Learning a reward model from preferences infers a parameterized reward function automatically from human comparison data over behavior trajectories without manually specifying every trade-off weight.
