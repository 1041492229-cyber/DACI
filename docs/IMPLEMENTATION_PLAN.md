# DACI paper reproduction implementation plan

Goal: publish a self-contained software workflow for the existing paper v837
dataset, three detectors and L1/L2/L3 analysis. Images and weights remain at the
existing Baidu download links. No manuscript or framework figure is required.

Architecture: `reproduce.py` dispatches isolated model processes, resolves paths
from explicit arguments, validates downloaded inputs, and records commands,
configurations and hashes. Pure CPU metrics and statistics are independently
tested. All required inherited model configurations are bundled from the local
experiment source. Reference numbers are verification targets, never substitutes
for missing predictions or metrics.

- [x] Bundle and validate the exact recursive configuration dependency closure.
- [x] Test and implement safe archive preparation, canonical model paths, fixed
      split checks and reproducibility metadata.
- [x] Implement training with validation, deterministic seed recording, checkpoint
      discovery, validation evaluation and isolated inference for each detector.
- [x] Implement test P/R/F1 and the confidence 0.5/0.6/0.7 sweep from predictions.
- [x] Implement complete-input EWM, six weight schemes, L1/L2/L3 and explicit
      certification output; compare against archived paper experiment results.
- [x] Replace training entry points with compatibility dispatchers and remove
      misleading instructions and unneeded framework figure references.
- [x] Rewrite installation, downloads and detailed paper reproduction tutorials.
- [x] Run CPU regressions, full held-out/validation evaluation where feasible,
      village inference, analysis and short train/validation checkpoint checks.
- [x] Review changes and record verification evidence and manuscript alignment.

Release policy: integrate into the default main branch with a version tag only
after final remote-head verification. The remote branch/tag identifies the actual
publication state; no change of repository visibility is part of this task.

Validation distinguishes software tests, actual model execution, short training
smoke tests and full multi-hour training. No unexecuted experiment is reported as
executed. The historical split is retained as requested; training with a new seed
can change the exact scores and the best epoch.

Checkpoint 2026-09-08: all three published checkpoints reproduce validation mAP
91.11/91.30/91.31, all test class P/R/F1, threshold ablation and all 1,097 spatial
images per model. All 708 numeric comparisons and 63 unit tests pass. Each model
completed an initial one-epoch/four-image smoke run, two more resumed epochs and
best-weight reload inference. Clean CPU installation, dependency checks, three
two-image detector runs and full statistical re-verification pass. Archive GBK
filenames, tagged YAML overrides and resume state safeguards have regression
tests. See docs/VALIDATION.md and metadata/validation for evidence and limitations.
The repository remains private until the author chooses to make it public after
paper publication. Integration uses main; the obsolete master branch is deleted and
release tags are retained without rewriting history.
