# AGENTS.md

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
uv pip install -r requirements.txt pytest flask                                                       # CI adds --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match; flask is only for tests/test_flask_rest_api.py
python -m pytest tests/ -m "not network"                                                              # python -m puts the repo root on sys.path; bare `pytest` fails with "No module named 'utils'"
python -m pytest tests/test_invariant_export.py::test_export_edgetpu_no_shell_true                    # one test
python train.py --imgsz 64 --batch 32 --weights yolov5n.pt --cfg yolov5n.yaml --epochs 1 --device cpu # CI smoke train
```

- CI (`.github/workflows/ci-testing.yml`) runs no pytest: it runs train/val/detect/predict/export smoke commands for detect, segment and classify plus `hubconf.py` and `torch.hub.load('.', 'custom', ...)`, on push/PR to `master` and daily.
- CI matrix: Python 3.15 on Ubuntu, Windows and macOS, plus Ubuntu Python 3.8 with `torch==1.8.0 torchvision==0.9.0`; the Benchmarks job (`benchmarks.py` with `--hard-fail` mAP floors) runs on Python 3.12. Code must work on Python 3.8 and torch 1.8.

## Where to look

- Detection scripts → `train.py`, `val.py`, `detect.py`; segmentation and classification → `segment/` and `classify/` (`predict.py` instead of `detect.py`); all export formats → `export.py`; export + val across formats → `benchmarks.py`.
- Model build from YAML → `models/yolo.py` (`models/*.yaml`, P6 and variants in `models/hub/`, `models/segment/`); layers, `DetectMultiBackend`, `AutoShape`/`Detections` → `models/common.py`; checkpoint loading → `models/experimental.py` `attempt_load`.
- PyTorch Hub entry points → `hubconf.py`; weight downloads (GitHub `v7.0` release assets) → `utils/downloads.py` `attempt_download`.
- Loggers (CSV, TensorBoard, Ultralytics Platform, W&B, ClearML, Comet) → `utils/loggers/__init__.py` and `utils/loggers/<name>/`.
- Docker images (`latest`, `latest-cpu`, `latest-arm64`, pushed on `master` pushes to `ultralytics/yolov5` only) → `.github/workflows/docker.yml`, `utils/docker/`.

## Conventions

- Run from a repo clone: `pyproject.toml` pins version `7.0.0` and nothing publishes to PyPI, so don't bump it. The default branch is `master`.
- Many helpers come from the `ultralytics` pip package (`ultralytics>=8.4.233` in `requirements.txt` and `pyproject.toml`); prefer reusing them over re-adding local copies, and only use APIs that exist at that floor.

## Pitfalls

- Official `.pt` checkpoints pickle the full model, so every class they reference must stay importable from `models.common`, `models.yolo` and `models.experimental` under its current name (e.g. the `Concat` re-export with `# noqa: F401` in `models/common.py`). Don't flag those "unused" imports.
- `hubconf.py` function names and signatures (`custom`, `yolov5n` … `yolov5x6`) are public `torch.hub.load` API.
- Env is read at import time: `RANK`/`LOCAL_RANK`/`WORLD_SIZE` (`train.py`, `utils/torch_utils.py`), `YOLOv5_DATASETS_DIR`, `YOLOv5_AUTOINSTALL` (`utils/general.py`), `COMET_*` (`utils/loggers/comet/__init__.py`).
