# DACI Alignment and Release Cleanup Design

**Goal:** Align the local manuscript and the reproducibility repository with the executable paper-v837 pipeline, close incomplete-input and training-documentation gaps, and remove explicitly unrelated release baggage.

**Scope:** The paper's three detectors (Faster R-CNN, PP-YOLOE+, RT-DETR), fixed dataset and checkpoint workflows, test/inference/DACI statistics, L1/L2/L3 validation, local manuscript source, and the private GitHub `main` branch. Dataset archives and trained weights remain external Baidu links. The manuscript and framework figure are not uploaded to GitHub.

**Design:** Treat the executable code and recorded reference artifacts as the source of truth for the original experiment. The statistics stage will require exact expected image-key coverage by default, while preserving no silent sparse-input certification. Training documentation will use a supported local initializer path and real numeric checkpoint prefixes for interruption recovery. Historical scripts, generic upstream tests/assets, and the unused bundled font will be removed only after import and regression checks; the vendored `ppdet` modules needed by eager registration remain.

**Verification:** Add failing tests before production changes, then run the focused tests, all repository tests, published verification, effective-config checks, and a clean GitHub/remote-state audit. Keep the repository private and publish only the updated `main` branch after verification.
