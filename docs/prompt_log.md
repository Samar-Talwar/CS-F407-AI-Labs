# CS F407 Lab, Week 4 | Author: Samar Talwar | Not licensed for reuse or submission by others.
## Prompt Log Entry

**Date**: 2026-09-30  
**Week**: 04  
**Prompt**: I want to implement a simple planning agent in Python.
Represent a state as a set of logical propositions.
Each action should contain:
• a name;
• positive preconditions;
• negative preconditions;
• positive effects;
• negative effects.
An action is applicable if all of its preconditions are satisfied by the current state.
When an action is applied:
1. remove its negative effects from the state;
2. add its positive effects;
Use breadth-first search to find a sequence of actions that achieves a specified goal.
The program should also:
• detect when no plan exists;
• print the resulting sequence of actions;
• print the states reached after each action.
Explain the implementation and identify any assumptions you make.
Run the generated program on the warehouse problem.

**What was changed after review**:
- Added `missing_preconditions()` helper for Task 0 diagnostics
- Added `neg_pre` and `neg_eff` fields to Action to fully support negative preconditions and effects
- Made `applicable()` and `apply_action()` exactly match the spec (remove neg_eff then add pos_eff)
- Added independent validator that re-implements applicable/apply logic inline (no code sharing)
- Added BFS planner that returns plan, states after each action, and nodes expanded
- Added grounding of warehouse actions (Move between A-B, B-A, B-C, C-B; PickUp/Drop at A,B,C)
- Added support for negative preconditions/effects via synthetic problem (UnlockDoor/Enter)
- Added Prolog integration via subprocess calls to swipl for independent verification
- Added cross-check: every Move step in Python plan must be accepted by Prolog valid_move/2
- Added proper handling of swipl absence (visible skip reason, not silent pass)

---
# CS F407 Lab, Week 8 | Author: Samar Talwar | Not licensed for reuse or submission by others.
**Date**: 2026-10-01
**Week**: 08
**Prompt**: Implement Bayesian Networks / autoregressive Markov language models per BN_lab.pdf. Build first-order and second-order Markov models on the 6-sentence canonical dataset with <START>/<END> tokens. Use only stdlib (collections, random, math, fractions, json). Implement greedy decoding (documented alphabetical tie-break), stochastic inverse-CDF sampling with seed control, cycle detection in greedy, unseen-context handling, chain-rule joint/log-probability evaluation, and a CLI. Write CHECKLIST.md mapping every requirement. Add pytest suite with independent fractions.Fraction oracles, normalization verification, 5+ hand-checked probabilities, N=20000 sampling convergence, mutation tests (monkeypatch actual src functions), and n-gram validity. Generate 8 unrounded JSON result files.

**What was changed after review**:
- Created CHECKLIST.md mapping all 14 questions to files/tests/keys
- Implemented dataset.py (padding tokens), markov_model.py (separate .counts/.cpt, predict_next, generate with cycle detection), metrics.py (model statistics), cli.py (pipeline)
- Added tests/test_markov_models.py (15 tests: exact Fraction oracle, normalization, hand-checked values, sampling convergence, greedy determinism, n-gram validity, 3 mutation tests)
- Generated results/ (counts_*.json, cpt_*.json, normalisation_checks.json, chain_rule_probabilities.json, generation.json, comparison.json) at full precision
- Wrote README.md (architecture, quickstart, key results) and REPORT.md (Questions 1-14 with real numbers from results/, reflection stubs)
- Updated root README.md status table; confirmed ruff check . and pytest -q pass; validated via fresh clone in $env:TEMP\fresh_w8

---

# CS F407 Lab, Week 5 | Author: Samar Talwar | Not licensed for reuse or submission by others.
**Date**: 2026-10-01
**Week**: 05
**Prompt**: Implement complete Week 5 Transformer lab from scratch (TinyGPT): causal self-attention in NumPy and PyTorch, single/multi-head projection, custom MHA with non-standard H=6/d_head=2/d_model=8, Pre-LN Transformer blocks, 4x ReLU FFN, 180-step AdamW training, temperature-controlled generation, 5 JSON result artifacts, 15-test pytest with real mutation tests, README/REPORT/checklist, fresh-clone gate, push.
**What was changed after review**:
- Created CHECKLIST.md mapping all notebook sections and requirements to files/tests/keys
- Added attention.py (NumPy attention oracle + PyTorch Head/MHA/CustomMHA with non-standard projection)
- Added model.py (TinyOneTokenLM baseline, FeedForward with 4x ReLU, Pre-LN TransformerBlock, TinyGPT)
- Added dataset.py (CharTokenizer, BigramModel with Laplace smoothing, repeated canonical corpus, get_batch)
- Added train.py (AdamW optimization loop, 180 steps, cross-entropy evaluation)
- Added generate.py (autoregressive token generation loop, temperature scaling softmax(z/tau))
- Added metrics.py (analytical parameter breakdown 60,313, variance scaling check)
- Added cli.py (standalone reproducibility generating all 5 unrounded JSON result artifacts)
- Added tests/test_transformers.py (15 tests: NumPy vs PyTorch oracle, analytical parameter oracle, causal invariance, variance scaling, temperature invariants, training convergence, 3 monkeypatch mutations)
- Generated results/*.json (unrounded machine outputs)
- Wrote README.md and REPORT.md (comprehensive mathematical derivations, tables, TODO(student) stubs)
- Updated root README.md; confirmed ruff check . and pytest -q pass; validated via fresh clone in $env:TEMP\fresh_w5

---
# CS F407 Lab, Week 7 | Author: Samar Talwar | Not licensed for reuse or submission by others.
**Date**: 2026-10-01
**Week**: 07
**Prompt**: Implement complete Week 7 Autoregressive Models, Transformers, Ollama & RAG lab module from first principles: PyTorch Transformer building blocks (scaled dot-product attention with causal mask, sinusoidal positional encoding, multi-head self/cross-attention, GPT-style decoder-only model, autoregressive training and text generation), Ollama REST client wrapper with offline deterministic stub and prompt chaining (`PromptTemplate | Client`), and RAG pipeline with word-level overlapping chunking, BM25/TF-IDF retrievers, strict system prompt assembly (`SYSTEM_PLAIN` vs `SYSTEM_RAG`), and benchmark evaluation (Recall@K, MRR). Write CHECKLIST.md, 22-test pytest suite with independent NumPy oracle, invariants, gradcheck, and 3 real mutation tests, generate all results, write README.md and REPORT.md, and pass the fresh-clone gate.

**What was changed after review**:
- Implemented `transformer.py` with causal mask upper-triangular indexing, sinusoidal PE, MHA, and decoder-only autoregressive model.
- Implemented `ollama_client.py` with health-check, list-models, generate endpoint, prompt templates, and chained pipeline with graceful offline stub fallback.
- Implemented `rag.py` with text chunking (`chunk_words=100`, `overlap=20`, `min_chars=30`), TF-IDF and BM25 retrievers, prompt construction, and Recall@K / MRR metrics.
- Added `tests/test_transformers_rag.py` (22 tests including NumPy attention oracle, row normalization, float64 gradcheck, permutation equivariance, deterministic training, Ollama fallback, and 3 real monkeypatch mutation tests).
- Resolved sequence length mismatch by setting `max_seq_len=256` in DecoderOnlyTransformer.
- Fixed line-length formatting with Ruff across all Week 7 modules.
- Generated all artifacts (`attention_matrix.json`, `loss_curve.png`, `ollama_results.json`, `original_notebook_outputs.json`, `rag_results.json`, `transformer_results.json`).
- Wrote `README.md` and `REPORT.md` referencing exact numbers from `results/` artifacts with student reflection stubs.
- Verified `ruff check .`, `pytest`, and the Windows fresh-clone gate.

---

# CS F407 Lab, Week 6 | Author: Samar Talwar | Not licensed for reuse or submission by others.
**Date**: 2026-10-01
**Week**: 06
**Prompt**: Audit `llm_bn.ipynb` from course repository against Week 6 implementation: dump notebook cells to temporary scratch file outside the repository, list every part, task, exercise, and question from Parts 1 through 10, update `CHECKLIST.md` with complete requirement-to-test mapping, complete `REPORT.md` with full coverage of all parts (including missing Part 5 MLE generation and Part 7 Bayesian estimation), include failure modes, AST validation, evaluation rubric, exact numeric citations from `results/*.json`, and grounded reflection stubs. Run ruff, pytest across the entire repository, perform the fresh-clone gate, and push.

**What was changed after review**:
- Dumped `original/llm_bn.ipynb` to `$env:TEMP\week06_dump\nb_dump_week06.txt` and verified all 74 cells against codebase.
- Corrected item numbering in `CHECKLIST.md` (item 7.2 under Part 7).
- Completely expanded `REPORT.md` to cover Parts 1 through 10 with exact citations to `results/*.json`, detailed discussion of structural vs. semantic error detection, AST safety check rules, and DRAFT reflection stubs grounded in measured data.
- Verified all 100 pytest tests pass cleanly.
- Executed Windows fresh-clone gate and verified full reproducibility.

---

# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
**Date**: 2026-11-28
**Week**: 09
**Prompt**: Implement Week 9 Reinforcement Learning and Deep RL (`docs/lab_sheets/RL_lab_2026.pdf`) autonomously from the lab sheet using NumPy (tabular Q-learning), CPU PyTorch (DQN and two-robot joint DQN), and Matplotlib (plots), with no RL library and no search/planner/action filter in learner or evaluation code. Follow two-phase ordering (CHECKLIST.md + MDP/Task 2 design in REPORT.md before code), include single-robot and two-robot environments, Task 4/6/7 validation checks, 100-episode random baseline, optional zero-exploration study, multi-seed experiments, additional-start evaluations, independent BFS and Value Iteration test oracles, three real monkeypatch mutation tests, full-precision JSON results, README/REPORT, prompt log in `docs/prompts/week09_prompt.md`, and fresh-clone quality gates.

**What was changed after review**:
- Added Week 9 source mapping in `docs/PROJECT_RULES.md`, registered `week09_reinforcement_learning` in `pyproject.toml`, and saved full session/task prompts in `docs/prompts/week09_prompt.md`.
- Wrote `CHECKLIST.md` and Phase 1 MDP/design sections in `REPORT.md` prior to coding.
- Implemented `src/env.py`, `src/q_learning.py`, `src/dqn.py`, `src/two_robot_env.py`, `src/plotting.py`, and `src/cli.py`.
- Refined `test_single_robot_all_boundaries_and_obstacles` in `tests/test_week09_rl.py` after the boundary loop hit goal cell `(2, 4)` and confirmed the mutually exclusive `+10` goal reward takes precedence over boundary penalty `-1`.
- Factored shared single-robot evaluation rollout logic into `src/env.py:rollout_single_robot_policy` to eliminate duplication between Q-learning and DQN evaluation.
- Verified 22 pytest cases (including BFS/VI oracles and 3 monkeypatch mutation tests), regenerated all 16 JSON files and 6 PNG plots via `python -m week09_reinforcement_learning.src.cli`, and passed the Windows fresh-clone gate.

---

# CS F407 Lab, Week 5 | Author: Samar Talwar | Not licensed for reuse or submission by others.
**Date**: 2026-11-28
**Week**: 05 (and Week 02 timings split)
**Prompt**: Fix Week 5 CLI reproducibility so two fresh runs of `python -m week05_transformers_ar.src.cli` produce byte-identical `training_loss.json`, `comparison.json`, and `generation_samples.json`, add subprocess determinism/seed-sensitivity tests, separate wall-clock timings to `results/timings.json` where differing keys are wall-clock timing (Week 2), regenerate results, and sync Week 5 docs (`REPORT.md`, `README.md`, `CHECKLIST.md`).

**What was changed after review**:
- Added `set_deterministic_seed` (Python `random`, NumPy, PyTorch) and `deterministic_algorithms_context` (`torch.use_deterministic_algorithms(True)`) in `week05_transformers_ar/src/train.py`, called at the start of `week05_transformers_ar/src/cli.py:run_all()` BEFORE constructing `TinyGPT` and `CustomMultiHeadAttention` or drawing `torch.randn`.
- Updated `get_batch`, `generate_tokens`, `generate_text`, `evaluate_loss`, and `train_tiny_gpt` to use dedicated `torch.Generator` objects and explicit default seeds (`1337`) plus distinct per-call generation seeds in `cli.py` and `--seed` / `--results-dir` CLI options.
- Added subprocess determinism and seed-sensitivity tests in `week05_transformers_ar/tests/test_transformers.py`.
- Separated Week 2 wall-clock timing keys (`runtime_seconds`, `runtime_ratio_2x_to_orig`) into `week02_agents/results/timings.json` and documented Week 7 `rag_results.json` set-ordering nondeterminism without modifying Week 7.
- Regenerated Week 5 and Week 2 results and synchronized `REPORT.md`, `README.md`, and `CHECKLIST.md` to exact regenerated figures.


