# AGENTS.md

## Core Principles

**Delete > Replace > Add.** The best change removes code, the next best edits what exists, and new code is the last resort, because every line kept costs review, maintenance and runtime. Duplicated code, and work spent improving code that should not exist, are our most common failures. Apply these to code you write and to code you review:

1. **Question it first.** Reason from first principles, not from the code or request as given: what real problem does this solve, and what breaks without it? Never optimize, extend or fix something that should not exist. When it solves no real problem for anyone, outside users included, delete it if it is in scope, otherwise say so before building on it.
2. **Deduplicate: modify existing code before adding new code.** Most duplication is new code written where existing code should have changed. Before adding a function, component, route, setting, workflow or file, search the whole repository for code that already does the job or nearly does it. Search for what the code does (the calls, constants, messages and strings it would contain), because a copy rarely has the same name. Then change that code to cover the new case: add a parameter or hook, or extract the shared part and call it from both places. Never copy a function, parent method or component to change one step, and never paste the same block into several places. When you add a shared owner, move every existing copy to it and delete the old code in the same PR. When the same change belongs in two copies, merge them first. Before opening a PR, compare every addition with the rest of the diff and with existing code outside it, and merge any copies. Keep two similar pieces only when they must behave differently, cannot share code, or merging them would leave more code, never because merging them is more work.
3. **Fix causes, not symptoms, without growing the code.** Change the code that causes the problem instead of hiding it behind a guard, flag, retry or `try/except`, or keeping two copies of state in sync. A bug fix should add no net lines of code, not counting docs and comments: correct the faulty lines, or delete what made the bug possible. If it cannot, add the fewest lines that solve it, and be able to say what breaks without each one.
4. **Keep it small: every line must earn its place.** Build the simplest complete solution to the problem at hand: no speculative options, compatibility shims, helpers with one caller, handling for states that cannot occur, or unrelated cleanup. There is no fixed line limit, but the more code a PR adds, not counting docs and comments, the stronger its reason must be for why it cannot be smaller. Add a test only for a high-risk path that existing tests miss.
5. **Keep it fast.** Do not add latency, memory, network calls, bundle size or cost that the result does not need. Look for repeated work, extra requests and queries, and sequential calls that could be batched. When you touch a hot path or claim a speedup, measure the complete operation before and after, and drop an optimization that does not earn its code.
6. **Ship it working.** Keep existing behavior unless removing it is the point of the change and the evidence shows nobody needs it. Run the real changed path, but never against production, remove everything the change leaves unused, and say what you did not verify.

**Review gate: duplication comes first, before looking for bugs.** Take each function, method, component, route, script and block of several lines the diff under review adds, one by one but with the searches batched, and search for its twin as principle 2 describes: in the rest of its file and parent class, elsewhere in the diff, and in the rest of the repository. Report every twin as a blocking finding, with the other copy's `file:line` and the change that leaves one owner, unless the code shows that a principle 2 exception applies. Then ask whether each addition should exist at all, whether deleting or modifying existing code would have been enough, and whether it makes anything measurably slower than the result needs. Those are blocking findings too, never suggestions. Judge the code, not the PR's title or description: they may be missing, outdated or wrong, and that is never a finding.

**Follow-up reviews finish a review, they do not start it over.** Check that earlier findings are settled, then review everything that changed since the last review as strictly as the first time, including fixes the reviewer asked for. On code that was already reviewed, raise something new only if it is HIGH or CRITICAL. Accept a maintainer's decision, and any rejection that holds up in the code. In every review, give the smallest fix for each finding, preferably one that deletes or changes lines, and never ask for a guard, option, test or abstraction that the problem does not need.

## PR Workflow

Work on a feature branch in a new git worktree (`git fetch origin master && git worktree add --no-track ../<name> -b <branch> origin/master`), because the primary checkout may hold in-flight work. Read your full diff against the Core Principles and fix what you find, then open a PR. Never push to `master` and never force-push. After opening a PR:

1. **Wait for the `actions` check and the review**, then pull. The check pushes an auto-format commit when needed. `UltralyticsAssistant` posts the opening review, except on PRs opened by bots or by that account. Every push runs the check, so a green check does not mean that a review you requested has arrived: look for the review itself.
2. **Handle every finding**, from `UltralyticsAssistant` and from people, suggestions included. Check each one against the code and the Core Principles first, since reviewers can be wrong:
   - **Accept:** fix it at its owner, everywhere it applies, push all fixes together, and reply with the commit.
   - **Reject:** reply with the evidence. Reject a finding whose fix would add code for a case that does not happen.
   - **Do not let fixes grow the PR.** Look first for the fix that deletes or changes code. When a round of fixes adds more code than it removes, ask whether the code that attracts the findings should exist at all.

   Reply in the finding's own thread and resolve it, or in the PR discussion if it has no thread. When you reject a person's finding, leave it for them to resolve. Silence is not an answer: the next review reads those replies.

3. **Request a new review** (`gh pr edit <number> --add-reviewer UltralyticsAssistant`) once your fixes are pushed, your replies are posted and the `actions` check for that push has finished, because a push does not start one. Then repeat from step 1. Skip it on that account's own PRs, when its last review left nothing blocking open on the live head, or when no commit or reply followed that review. Make **at most 3 requests per PR**, counting everyone's. Never flip code back and forth between findings: keep the version that fits the Core Principles and say why in the thread. Handle the last requested review like the others, then stop requesting. If a serious finding is still open, the approach is usually wrong: reconsider the change from principle 1, and comment on the PR with what is open and what you recommend, for a maintainer to decide.
4. **Read the full diff once more** against the Core Principles, or have a fresh agent do it when the automated review failed or did not run. Call the PR ready, or merge it, only when that read is clean on the live head, checks pass, every finding is answered, and no serious finding or person's objection is open.
5. **Share the branch.** Bots and people push to it too: `git pull --rebase` before pushing, and never reset or revert commits you did not author.
6. **Clean up after the merge:** remove the PR's worktree and branch, and fast-forward local `master` if nobody is working in it.

## Commands

```bash
uv pip install -r requirements.txt pytest flask
YOLOv5_AUTOINSTALL=false python -m pytest tests -m "not network"                                      # bare `pytest` cannot import `utils`
python train.py --imgsz 64 --batch 32 --weights yolov5n.pt --cfg yolov5n.yaml --epochs 1 --device cpu # CI smoke train
```

- Scripts pip-install missing requirements into the active environment unless `YOLOv5_AUTOINSTALL=false`, and download datasets to `../datasets`, outside the checkout, unless `YOLOv5_DATASETS_DIR` is set.
- CI runs no pytest, so run it yourself. CI runs the real scripts on CPU: one training epoch per task, validation, prediction, TorchScript exports, hub loading and export benchmarks. It never covers a GPU, multi-GPU training or the minimum `ultralytics` version: say which of these your change affects and you did not test.
- Training and validation plots are drawn in threads, so a broken plot prints a traceback while the run and CI still pass. After a change to plotting or to the `ultralytics` version, read the log and check that the images were written.

## What users depend on

Most users run this repository unpinned: `torch.hub.load("ultralytics/yolov5", ...)` and a fresh clone get the current `master`, and every push to `master` also publishes the `latest` Docker images. A merge is a release. Leave the version in `pyproject.toml` alone: nothing here publishes to PyPI, and the `yolov5` package there is a third party's.

- **Checkpoints** pickle the whole model. Every class they name must stay importable from `models.common`, `models.yolo` or `models.experimental` under its current name. Unpickling skips `__init__`, so an attribute you add there is missing on every existing checkpoint: set it in `attempt_load`, as it does for `names` and `stride`.
- **New checkpoints** must load on other operating systems and Python versions, so save plain values, never `Path` objects.
- **Exported models** from older releases must still load and validate. For example, v6.2 classification TorchScript files store class names as a list, not a dict.
- **Public API:** the functions in `hubconf.py`, CLI flags, the `run()` keywords of each script, and AutoShape results such as `results.xywh`.
- **Files on users' disks:** before changing a cache format, file name or folder layout, work out what happens to existing files on upgrade. Renaming the image cache, for example, would make users write hundreds of gigabytes again.
- Imports marked `# noqa: F401` are re-exports that checkpoints, other modules or user scripts use. They are not unused.

## The `ultralytics` package

Many helpers come from the `ultralytics` package, and reusing one is better than a local copy. Two things go wrong:

- **Same name, different result.** These stay local on purpose: `xyxy2xywh` (the package rejects the 6-column AutoShape boxes), `intersect_dicts` (the package has no `exclude` and reshapes, which would overwrite configured anchors), `clean_str`, `scale_boxes` and `compute_ap`. Before you replace any other helper, compare its outputs, defaults and argument order on real inputs.
- **Versions.** CI installs the newest release, so a new `ultralytics` release can break `master` without a commit here, and a green CI does not show that the minimum version works. When you use a newer API, raise the minimum in both `requirements.txt` and `pyproject.toml` and test with exactly that version. Do not pin an exact version.

Other minimum versions stay low because Python 3.8 with torch 1.8 is supported and tested. Raise one only to a release that installs there.

## Changes

- Start from a command or `torch.hub` call that a user can run and that fails on `master`, and show its output before and after. A fix for a branch that no command reaches gets closed.
- Detection, `segment/` and `classify/` have their own train, val and predict scripts with much of the same code. Check a fix in all three, and prefer moving the shared part into `utils/` over fixing it three times.
- [ultralytics/yolov3](https://github.com/ultralytics/yolov3) shares much of this code. Say in the PR when a fix applies there too.
- W&B, Comet, ClearML and TensorBoard logging are supported features. Do not remove them as third-party code.
- `README.zh-CN.md` mirrors `README.md`, so update both. The YOLOv5 tutorials are in [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics/tree/main/docs/en/yolov5), so a change to documented behavior needs a PR there.
