import concurrent.futures
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enqueue_train import DEFAULT_CONFIG, load_config, make_spec
from queue_checkpoint import QueueCheckpoint
from queue_job import JobRunner
from queue_train import TrainingQueue, stage_record, write_json


class TrainingQueueTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.queue = TrainingQueue(Path(directory.name))
        self.config = load_config(DEFAULT_CONFIG)
        self.device = {"gpu_type": "3090", "uuid": "GPU-1234", "host": "fixture"}

    def submit(self, seed, priority, experiment=None):
        spec = make_spec(self.config, "Pong", seed, "3090", priority, experiment)
        return self.queue.enqueue(lambda _: [spec], experiment=experiment)[0]["id"]

    def test_priority_fifo_and_recovery(self):
        low = self.submit(11, 3)
        first = self.submit(12, 5)
        second = self.submit(13, 5)
        self.assertEqual(self.queue.claim({"gpu_type": "A6000"}), (None, None))
        job, lease = self.queue.claim(self.device)
        self.assertEqual(job["id"], first)
        lease.close()
        recovered, lease = self.queue.claim(self.device)
        with lease:
            self.assertEqual((recovered["id"], recovered["attempts"]), (first, 2))
            self.queue.finish(first, "completed")
        job, lease = self.queue.claim(self.device)
        with lease:
            self.assertEqual(job["id"], second)
            self.queue.finish(second, "completed")
        self.queue.reprioritize(low, 20)
        job, lease = self.queue.claim(self.device)
        with lease:
            self.assertEqual((job["id"], job["priority"]), (low, 20))

    def test_simultaneous_claims_take_one_job_only(self):
        job_id = self.submit(12, 5)
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            claims = list(executor.map(self.queue.claim, (self.device, self.device)))
        self.assertEqual([job["id"] for job, _ in claims if job], [job_id])
        for _, lease in claims:
            if lease:
                lease.close()

    def test_incomplete_resume_save_preserves_the_last_published_checkpoint(self):
        job_dir = self.queue.job_dir(self.submit(12, 5))
        resume = QueueCheckpoint(job_dir, "retrieval")

        def save_complete(path):
            (path / "config.pt").write_bytes(b"config")
            (path / "training_state.pt").write_bytes(b"state")

        self.assertIsNone(resume.resume_path())
        previous = resume.save(save_complete)
        partial = resume.directory / "checkpoint-abandoned"
        partial.mkdir()
        (partial / "training_state.pt").write_bytes(b"partial")

        with self.assertRaisesRegex(ValueError, "Incomplete training checkpoint"):
            resume.save(lambda path: (path / "config.pt").write_bytes(b"config"))
        self.assertEqual(resume.resume_path(), previous)
        self.assertFalse(partial.exists())
        self.assertIsNone(QueueCheckpoint(job_dir, "baseline").resume_path())

        replacement = resume.save(save_complete)
        self.assertEqual(resume.resume_path(), replacement)
        self.assertFalse(previous.exists())
        resume.clear()
        self.assertIsNone(resume.resume_path())

    def test_retry_reuses_warmup_and_skips_completed_branch(self):
        job_id = self.submit(12, 5)
        calls = []

        def execute(runner, stage, warmup=None):
            calls.append(stage)
            if stage == "baseline" and calls.count(stage) == 1:
                return 7
            info = {"job_id": job_id, "stage": stage, "state": "completed", "attempt": runner.job["attempts"]}
            if stage == "warmup":
                path = runner.directory / "shared_warmup"
                path.mkdir()
                for name in ("config.pt", "training_state.pt"):
                    (path / name).write_bytes(b"fixture")
                info["checkpoint"] = str(path)
            else:
                self.assertTrue(Path(warmup["checkpoint"]).is_dir())
            write_json(runner.directory / "stages" / f"{stage}.json", info)
            return 0

        with patch.object(JobRunner, "execute", execute):
            job, lease = self.queue.claim(self.device)
            with lease:
                status, error, code = JobRunner(self.queue, job, ()).run(once=False)
                self.assertEqual((status, code), ("failed", 7))
                self.queue.finish(job_id, status, error)
            self.queue.retry(job_id)
            job, lease = self.queue.claim(self.device)
            with lease:
                self.assertEqual(JobRunner(self.queue, job, ()).run(once=False), ("completed", None, 0))
        self.assertEqual(calls, ["warmup", "retrieval", "baseline", "baseline"])
        self.assertEqual(stage_record(self.queue.job_dir(job_id), "retrieval")["attempt"], 1)


if __name__ == "__main__":
    unittest.main()
