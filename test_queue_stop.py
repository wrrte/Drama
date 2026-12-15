"""Exercise per-GPU stop requests without a real GPU or training run."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from enqueue_train import DEFAULT_CONFIG, load_config, make_spec
from queue_job import JobRunner
from queue_train import ROOT, TrainingQueue, WorkerControl, lock, stage_record


class QueueStopTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.queue = TrainingQueue(self.root / "custom-queue")
        self.device = {"index": "3", "gpu_type": "3090", "uuid": "GPU-abc3", "host": "fixture"}
        self.config = load_config(DEFAULT_CONFIG)
        self.config["JointTrainAgent"]["Retrieval"]["enable"] = "Both"
        self.locks = self.root / "gpu-locks"

    def submit(self, seed, priority):
        spec = make_spec(self.config, "Pong", seed, "3090", priority, None)
        return self.queue.enqueue(lambda _: [spec])[0]["id"]

    def test_only_active_drama_worker_can_be_stopped_and_request_resets(self):
        with patch.dict(os.environ, {"DRAMA_GPU_LOCK_DIR": str(self.locks)}):
            control = WorkerControl(self.queue.directory, self.device)
            with lock(control.gpu_lock, blocking=False):
                # A shared GPU lock alone may belong to STORM or an older worker.
                with self.assertRaisesRegex(ValueError, "No active Drama"):
                    control.request_stop()
            with control.worker():
                control.request_stop()
                with control.allow_start() as allowed:
                    self.assertFalse(allowed)
            with control.worker(), control.allow_start() as allowed:
                self.assertTrue(allowed)

    def test_stop_before_launch_leaves_warmup_pending(self):
        self.submit(11, 10)
        job, lease = self.queue.claim(self.device)
        with patch.dict(os.environ, {"DRAMA_GPU_LOCK_DIR": str(self.locks)}):
            control = WorkerControl(self.queue.directory, self.device)
            with lease, control.worker(), patch("queue_job.subprocess.Popen") as launch:
                control.request_stop()
                runner = JobRunner(self.queue, job, (), control=control)
                self.assertEqual(runner.run(once=False), ("pending", None, 0))
                launch.assert_not_called()

    def test_stop_finishes_active_stage_and_another_gpu_runs_remaining_stage(self):
        for name in ("3_train.sh", "4_train.sh", "queue_train.sh", "queue_train.py", "queue_job.py",
                     "queue_checkpoint.py", "stop.py"):
            shutil.copyfile(ROOT / name, self.root / name)
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "python").symlink_to(sys.executable)
        nvidia_smi = bin_dir / "nvidia-smi"
        nvidia_smi.write_text('''#!/bin/bash
if [[ "$1" == "--query-gpu=name,uuid" ]]; then
    printf 'NVIDIA GeForce RTX 3090, GPU-abc%s\n' "$4"
fi
''')
        nvidia_smi.chmod(0o755)
        (self.root / "train.py").write_text('''
import os
from pathlib import Path
import time

from queue_train import write_json

stage = os.environ["DRAMA_QUEUE_STAGE"]
attempt = int(os.environ["DRAMA_QUEUE_ATTEMPT"])
directory = Path(os.environ["DRAMA_QUEUE_JOB_DIR"])
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
if stage == "retrieval":
    write_json(directory / "retrieval-started.json", {"gpu": gpu})
    deadline = time.monotonic() + 15
    while not (directory / "finish-retrieval").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Retrieval was not released")
        time.sleep(0.05)
record = {"state": "completed", "job_id": os.environ["DRAMA_QUEUE_JOB"],
          "run_id": f"{stage}-{attempt}", "attempt": attempt, "gpu": gpu}
if stage == "warmup":
    checkpoint = directory / "shared-warmup"
    checkpoint.mkdir()
    for name in ("config.pt", "training_state.pt"):
        (checkpoint / name).write_bytes(b"fixture")
    record["checkpoint"] = str(checkpoint)
write_json(directory / "stages" / f"{stage}.json", record)
''')
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
               "DRAMA_QUEUE_DIR": str(self.queue.directory), "DRAMA_GPU_LOCK_DIR": str(self.locks),
               "DRAMA_QUEUE_STOP_GRACE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        active = self.submit(12, 20)
        self.config["JointTrainAgent"]["Retrieval"]["enable"] = False
        waiting = self.submit(13, 10)
        active_dir = self.queue.job_dir(active)
        worker = subprocess.Popen(["bash", "3_train.sh"], cwd=self.root, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(self.finish_worker, worker)
        deadline = time.monotonic() + 10
        while not (active_dir / "retrieval-started.json").exists():
            if worker.poll() is not None:
                self.fail(worker.communicate()[0])
            if time.monotonic() >= deadline:
                self.fail("Timed out waiting for retrieval")
            time.sleep(0.05)

        wrong_gpu = self.invoke([sys.executable, "stop.py", "--4"], env)
        self.assertEqual(wrong_gpu.returncode, 1)
        self.assertIn("No active Drama", wrong_gpu.stderr)
        for arguments in (["--3"], ["3", "--queue-dir", str(self.queue.directory)]):
            stopped = self.invoke([sys.executable, "stop.py", *arguments], env)
            self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertIsNone(worker.poll())
        self.assertEqual(self.queue.get(active)["status"], "running")
        (active_dir / "finish-retrieval").touch()
        output, _ = worker.communicate(timeout=10)
        self.assertEqual(worker.returncode, 0, output)
        self.assertEqual(self.queue.get(active)["status"], "pending")
        self.assertEqual(self.queue.get(waiting)["attempts"], 0)
        self.assertFalse(stage_record(active_dir, "baseline"))

        for gpu, args in [(4, ["--max-jobs", "1"]), (3, ["--once"])]:
            result = self.invoke(["bash", f"{gpu}_train.sh", *args], env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(stage_record(active_dir, "retrieval")["gpu"], "GPU-abc3")
        self.assertEqual(stage_record(active_dir, "baseline")["gpu"], "GPU-abc4")
        self.assertEqual(stage_record(self.queue.job_dir(waiting), "baseline")["gpu"], "GPU-abc3")
        self.assertEqual([self.queue.get(job)["status"] for job in (active, waiting)], ["completed", "completed"])

    def invoke(self, arguments, env):
        return subprocess.run(arguments, cwd=self.root, env=env, text=True, capture_output=True, timeout=10)

    @staticmethod
    def finish_worker(worker):
        if worker.poll() is None:
            worker.terminate()
        worker.communicate(timeout=10)


if __name__ == "__main__":
    unittest.main()
