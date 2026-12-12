# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Weights & Biases training logger."""

import logging
import os
from contextlib import contextmanager
from pathlib import Path

from utils.general import LOGGER

try:
    import wandb

    assert hasattr(wandb, "__version__")  # verify package import not local dir
except (ImportError, AssertionError):
    wandb = None


def wandb_enabled():
    """Authenticate only when training uses W&B, respecting local runs without credentials."""
    if not wandb or os.getenv("WANDB_MODE") == "disabled":
        return False
    if wandb.run or os.getenv("WANDB_MODE") in {"offline", "dryrun"}:
        return True
    try:
        return wandb.login(timeout=30)
    except wandb.errors.Error:
        return False  # No credentials in a non-interactive session


class WandbLogger:
    """Log training metrics, validation images and model artifacts to Weights & Biases."""

    def __init__(self, opt, run_id=None, job_type="Training"):
        """Start a training run or reuse the active W&B run."""
        self.data_dict = opt.data if isinstance(opt.data, dict) else None
        self.wandb_run = wandb.run or wandb.init(
            config=opt,
            resume="allow" if run_id else None,
            project="YOLOv5" if opt.project == "runs/train" else Path(opt.project).stem,
            entity=opt.entity,
            name=opt.name if opt.name != "exp" else None,
            job_type=job_type,
            id=run_id,
            allow_val_change=True,
        )
        if job_type == "Training":
            self.setup_training(opt)

    def setup_training(self, opt):
        """Initialize log_dict, current_epoch, and bbox_interval for a training run.

        Args:
            opt (namespace): Commandline arguments for this run.
        """
        self.log_dict, self.current_epoch = {}, 0
        self.bbox_interval = opt.bbox_interval
        if opt.bbox_interval == -1:
            self.bbox_interval = opt.bbox_interval = (opt.epochs // 10) if opt.epochs > 10 else 1
            if opt.evolve or opt.noplots:
                self.bbox_interval = opt.bbox_interval = opt.epochs + 1  # disable bbox_interval

    def log_model(self, path, opt, epoch, fitness_score, best_model=False):
        """Log the model checkpoint as W&B artifact.

        Args:
            path (Path): Path of directory containing the checkpoints
            opt (namespace): Command line arguments for this run
            epoch (int): Current epoch number
            fitness_score (float): fitness score for current epoch
            best_model (boolean): Boolean representing if the current checkpoint is the best yet.
        """
        model_artifact = wandb.Artifact(
            f"run_{wandb.run.id}_model",
            type="model",
            metadata={
                "original_url": str(path),
                "epochs_trained": epoch + 1,
                "save period": opt.save_period,
                "project": opt.project,
                "total_epochs": opt.epochs,
                "fitness_score": fitness_score.item(),
            },
        )
        model_artifact.add_file(str(path / "last.pt"), name="last.pt")
        wandb.log_artifact(
            model_artifact,
            aliases=["latest", "last", f"epoch-{self.current_epoch}"] + (["best"] if best_model else []),
        )
        LOGGER.info(f"Saving model artifact on epoch {epoch + 1}")

    def log(self, log_dict):
        """Save the metrics to the logging dictionary.

        Args:
            log_dict (Dict): metrics/media to be logged in current step
        """
        if self.wandb_run:
            self.log_dict.update(log_dict)

    def end_epoch(self):
        """Commit the accumulated log_dict to W&B and reset it."""
        if self.wandb_run:
            with all_logging_disabled():
                try:
                    wandb.log(self.log_dict)
                except (wandb.errors.Error, OSError, ValueError, TypeError) as e:
                    LOGGER.info(
                        f"An error occurred in wandb logger. The training will proceed without interruption. More info\n{e}"
                    )
                    self.wandb_run.finish()
                    self.wandb_run = None
                self.log_dict = {}

    def finish_run(self):
        """Log metrics if any and finish the current W&B run."""
        if self.wandb_run:
            if self.log_dict:
                with all_logging_disabled():
                    wandb.log(self.log_dict)
            self.wandb_run.finish()


@contextmanager
def all_logging_disabled(highest_level=logging.CRITICAL):
    """Source - https://gist.github.com/simon-weber/7853144
    A context manager that will prevent any logging messages triggered during the body from being processed.
    :param highest_level: the maximum logging level in use.
      This would only need to be changed if a custom level greater than CRITICAL is defined.
    """
    previous_level = logging.root.manager.disable
    logging.disable(highest_level)
    try:
        yield
    finally:
        logging.disable(previous_level)
