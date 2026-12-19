"""Run and recover a claimed Drama job one stage at a time."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from queue_checkpoint import QueueCheckpoint
from queue_train import (ROOT, TrainingQueue, WorkerControl, checkpoint_available, read_json, stage_record,
                         stop_grace_seconds, warmup_key, write_json)


class JobRunner:
    def __init__(self, queue, job, fds, *, control=None):
        self.queue = queue
        self.job = job
        self.directory = queue.job_dir(job["id"])
        self.config = self.directory / "config.json"
        self.fds = fds
        self.control = control
        self.stopping = False
        self.stop_grace = stop_grace_seconds()

    def stop(self, *_):
        self.stopping = True

    def execute(self, stage, warmup=None):
        """Return the trainer's exit code, or None if a stop request prevents launch."""
        if self.stopping:
            return 143
        job = self.job
        env = {
            **os.environ,
            "DRAMA_QUEUE_JOB_DIR": str(self.directory),
            "DRAMA_QUEUE_JOB": job["id"],
            "DRAMA_QUEUE_STAGE": stage,
            "DRAMA_QUEUE_ATTEMPT": str(job["attempts"]),
            "DRAMA_QUEUE_EXPERIMENT": job.get("experiment") or "",
            "DRAMA_QUEUE_WARMUP_RUN": (warmup or {}).get("run_id") or "",
            "DRAMA_GPU_TYPE": job["gpu_type"],
        }
        command = [sys.executable, "-u", str(ROOT / "train.py"), "--config_path", str(self.config)]
        collector_bits = job.get("warmup_hash_bits")
        if stage == "warmup":
            command += ["--JointTrainAgent.Retrieval.enable", "True", "--JointTrainAgent.Retrieval.save_warmup", "True"]
            if collector_bits is not None:
                command += ["--JointTrainAgent.Retrieval.hash_bits", str(collector_bits)]
        else:
            enabled = str(stage == "retrieval")
            if warmup:
                command += ["--branch_checkpoint", warmup["checkpoint"], "--branch_mode", enabled]
                if stage == "retrieval" and collector_bits is not None:
                    command += ["--rebuild_retrieval_on_resume"]
            else:
                command += ["--JointTrainAgent.Retrieval.enable", enabled]
        start = self.control.allow_start() if self.control is not None else nullcontext(True)
        with start as allowed:
            if self.stopping:
                return 143
            if not allowed:
                return None
            print(f"[{job['gpu_type']}] {job['game']}/{job['seed']} {stage} ({job['id']})", flush=True)
            child = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True, pass_fds=self.fds)
        deadline = None
        while child.poll() is None:
            if self.stopping and deadline is None:
                self.signal_group(child.pid, signal.SIGTERM)
                deadline = time.monotonic() + self.stop_grace
            if deadline is not None and time.monotonic() >= deadline:
                self.signal_group(child.pid, signal.SIGKILL)
                break
            time.sleep(0.2)
        code = child.wait()
        self.signal_group(child.pid, signal.SIGTERM)
        if self.stopping:
            return 143
        return code if code >= 0 else 128 - code

    @staticmethod
    def signal_group(pid, sig):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            pass

    def completed(self, stage):
        record = stage_record(self.directory, stage)
        if record.get("state") == "completed" and record.get("job_id") == self.job["id"]:
            return record
        return None

    def explicit_warmup(self):
        import torch

        path = Path(self.job["resume_from"])
        if not checkpoint_available(path):
            raise ValueError(f"Shared warmup is missing or incomplete: {path}")
        config = torch.load(path / "config.pt", map_location="cpu", weights_only=True)
        model = self.job["gpu_type"]
        provenance = read_json(path.parent / "queue_run.json")
        if provenance and provenance.get("gpu_type") != model:
            raise ValueError(f"Shared warmup was collected on {provenance.get('gpu_type')}, expected {model}")
        if warmup_key(model, config) != self.job["warmup_key"]:
            # The trainer adds parameter counts to the checkpoint config after model construction.
            for settings in config["Models"].values():
                for key in tuple(settings):
                    if key.endswith("ParamNum"):
                        del settings[key]
            if warmup_key(model, config) != self.job["warmup_key"]:
                raise ValueError(f"Shared warmup configuration does not match this job: {path}")
        return {"checkpoint": str(path), "run_id": path.parent.name, "state": "completed", "gpu_type": model}

    def select_warmup(self):
        lock_in = self.directory / "warmup.json"
        pinned = read_json(lock_in)
        if pinned:
            if not checkpoint_available(pinned["checkpoint"]):
                raise ValueError(f"Pinned shared warmup is missing: {pinned['checkpoint']}")
            return pinned, 0
        catalog = self.queue.catalog(self.job["warmup_key"])
        if self.job.get("resume_from"):
            record = self.explicit_warmup()
        else:
            record = read_json(catalog)
            if not record or not checkpoint_available(record["checkpoint"]):
                record = self.completed("warmup")
            if not record or not checkpoint_available(record["checkpoint"]):
                code = self.execute("warmup")
                record = self.completed("warmup")
                if code is None or (code and (self.stopping or not record)):
                    return None, code
                if not record or not checkpoint_available(record["checkpoint"]):
                    raise ValueError("Trainer exited without publishing its shared warmup")
            write_json(catalog, record)
        write_json(lock_in, record)
        return record, 0

    def run(self, *, once):
        write_json(self.config, self.job["config"])
        warmup, branches_run = None, 0
        for stage in self.job["stages"]:
            if self.stopping:
                return "pending", "Worker interrupted", 143
            if stage == "warmup":
                warmup, code = self.select_warmup()
            elif self.completed(stage):
                code = 0
            elif once and branches_run:
                return "pending", None, 0
            else:
                code = self.execute(stage, warmup)
                if not self.stopping and self.completed(stage):
                    code = 0
                elif code == 0:
                    raise ValueError(f"{stage} exited without writing its completion record")
                branches_run += 1
            if code is None:
                return "pending", None, 0
            if code:
                status = "pending" if self.stopping else "failed"
                return status, f"{stage} exited with code {code}", code
            QueueCheckpoint(self.directory, stage).clear()
            if (stage != "warmup" and self.job.get("gpu_type") == "A6000"
                    and socket.gethostname().split(".")[0].upper() == "A6000"
                    and self.queue.directory == ROOT / "training_queue"):
                if str(ROOT.parent) not in sys.path:
                    sys.path.append(str(ROOT.parent))
                try:
                    from archive_100k import launch
                    launch(ROOT, self.queue.directory, self.job["id"])
                except ImportError as exc:
                    print(f"NAS archive deferred: {exc}", file=sys.stderr, flush=True)
        return "completed", None, 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue_dir", type=Path)
    parser.add_argument("job_id")
    parser.add_argument("fds")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--stop-support", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    queue = TrainingQueue(args.queue_dir)
    job = queue.get(args.job_id)
    control = WorkerControl(queue.directory, job["worker"]) if args.stop_support else None
    runner = JobRunner(queue, job, tuple(map(int, args.fds.split(","))), control=control)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, runner.stop)
    try:
        status, error, code = runner.run(once=args.once)
    except Exception as exc:
        queue.finish(args.job_id, "pending" if runner.stopping else "failed", str(exc))
        raise
    queue.finish(args.job_id, status, error)
    if error:
        print(f"{args.job_id}: {error}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
