# DACI Alignment and Release Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Correct manuscript/repository alignment, make incomplete-input handling fail closed, repair training instructions, and reduce unrelated release files without breaking the three-model pipeline.

**Architecture:** Keep `reproduce.py` and `daci/` as the public workflow. Add exact expected-image validation at the statistics input boundary and test it with a missing-image fixture. Keep manuscript-only corrections in the local LaTeX tree and document each code/paper divergence in `docs/MANUSCRIPT_ALIGNMENT.md`.

**Tech Stack:** Python 3.10, unittest, NumPy/SciPy, PaddleDetection YAML, LaTeX source, Git/GitHub.

---

### Task 1: Fail-closed statistics input validation

**Files:**
- Modify: `daci/statistics.py:377-409`
- Test: `tests/test_statistics.py`

- [ ] Add a fixture test that removes one expected image key and asserts `InputValidationError`.
- [ ] Run the focused test and confirm it fails with the current sparse-input behavior.
- [ ] Require `set(raw) == expected_image_keys` before counting; retain the existing unknown-key and inventory checks.
- [ ] Run the focused statistics tests and then the full unittest suite.

### Task 2: Training initializer and resume documentation

**Files:**
- Modify: `daci/pipeline.py`, `docs/REPRODUCE.md`, `docs/INSTALL.md`
- Test: `tests/test_pipeline.py`, `tests/test_resume.py`

- [ ] Add a test for a local initializer override or cache-only training command.
- [ ] Implement the smallest supported configuration override that avoids unconditional URL lookup while preserving recorded source/hash metadata.
- [ ] Replace the interrupted-run `model_final` example with a numeric checkpoint prefix and explain zero-based naming; keep `model_final` only for completed configured runs.
- [ ] Run focused pipeline/resume tests and the full suite.

### Task 3: Manuscript and configuration alignment

**Files:**
- Modify: local `latex/manchu_paper/main.tex`, `docs/MANUSCRIPT_ALIGNMENT.md`, `configs/manchu_ppyoloe.yml`, release docs with stale v1.0.1 wording.

- [ ] Update Eq. (2) and its explanatory text/appendix to describe per-building rates before Min-Max normalization and the epsilon convention used by EWM.
- [ ] Correct Table 9 displayed rounding and record the correction in the alignment checklist.
- [ ] Replace the stale PP-YOLOE header comment and update already-created-tag wording.
- [ ] Extract text from the local PDF source/build inputs to verify the changed formula/table text; do not add manuscript assets to GitHub.

### Task 4: Release scope cleanup

**Files:**
- Delete from `main`: `ppdet/utils/simfang.ttf`, historical non-wrapper scripts, generic upstream model tests/assets, and other explicitly unrelated files identified in the approved audit.
- Preserve: `daci/`, unified CLI, required configs/metadata/tests/docs, and eagerly imported `ppdet` dependencies.

- [ ] Enumerate exact deletion paths and verify no supported import/config references them.
- [ ] Delete only the approved paths and run imports, focused tests, full tests, and published verification.
- [ ] Push verified `main`; delete exact remote `master` ref only after confirming it is the historical branch requested by the user; retain tags and commits for recovery.

### Task 5: Final verification and handoff

- [ ] Confirm clean worktree, current `main` SHA, tag preservation, private visibility, and successful CI trigger.
- [ ] Report local manuscript changes separately from GitHub changes, residual reproducibility limits, and any cleanup that was intentionally retained for imports.
