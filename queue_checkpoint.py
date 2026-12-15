"""Publish complete resume checkpoints for one stage of one queued job."""

import shutil
import tempfile
from pathlib import Path

from queue_train import checkpoint_available, read_json, write_json


class QueueCheckpoint:
    def __init__(self, job_dir, stage):
        self.directory = job_dir / "resume" / stage
        self.locator = self.directory / "latest.json"
        self.stop_requested = False

    def request_stop(self, *_):
        self.stop_requested = True

    def resume_path(self):
        record = read_json(self.locator)
        if record is None:
            return None
        path = self.directory / record["checkpoint"]
        if (path.resolve().parent == self.directory.resolve()
                and path.name.startswith("checkpoint-") and checkpoint_available(path)):
            return path
        return None

    def save(self, save_training_state):
        self.directory.mkdir(parents=True, exist_ok=True)
        previous = self.resume_path()
        for orphan in self.directory.glob("checkpoint-*"):
            if orphan != previous:
                shutil.rmtree(orphan, ignore_errors=True)
        checkpoint = Path(tempfile.mkdtemp(prefix="checkpoint-", dir=self.directory))
        try:
            save_training_state(checkpoint)
            if not checkpoint_available(checkpoint):
                raise ValueError(f"Incomplete training checkpoint: {checkpoint}")
            # A killed trainer cannot publish a partially written checkpoint.
            write_json(self.locator, {"checkpoint": checkpoint.name})
        except Exception:
            shutil.rmtree(checkpoint, ignore_errors=True)
            raise
        if previous is not None:
            shutil.rmtree(previous, ignore_errors=True)
        return checkpoint

    def clear(self):
        shutil.rmtree(self.directory, ignore_errors=True)
