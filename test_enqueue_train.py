"""Exercise saved selections and sweep expansion through the queue entry point."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from enqueue_train import main
from queue_job import JobRunner
from queue_train import TrainingQueue, read_jobs, write_json
from results.queue_report import collect, save_excel


class EnqueueTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.queue_dir = self.root / "queue"
        seeds = self.root / "seeds"
        write_json(seeds / "type_A6000.json", {"gpu_type": "A6000", "game_seeds": [
            {"game": "Pong", "seed": 1000000, "enabled": True},
            {"game": "Alien", "seed": 1000001, "enabled": False},
        ]})
        write_json(seeds / "type_3090.json", {"gpu_type": "3090", "game_seeds": [
            {"game": "Amidar", "seed": 2000000},
        ]})
        seed_dir = patch("enqueue_train.SEED_DIR", seeds)
        seed_dir.start()
        self.addCleanup(seed_dir.stop)

    def enqueue(self, *arguments):
        output = StringIO()
        with redirect_stdout(output):
            main(["--queue-dir", str(self.queue_dir), *arguments])
        return output.getvalue().splitlines()

    def test_default_selection_and_explicit_disabled_pair(self):
        for gpu, game, seed in [("A6000", "Pong", 1000000), ("3090", "Amidar", 2000000)]:
            rows = self.enqueue("--gpu-type", gpu, "--dry-run")
            self.assertEqual(len(rows), 2)
            job = json.loads(rows[0])
            self.assertEqual((job["game"], job["seed"]), (game, seed))
        self.assertFalse(self.queue_dir.exists())

        self.enqueue("--game-seeds", '[["Alien",1000001]]')
        jobs = read_jobs(self.queue_dir)
        self.assertEqual([(job["game"], job["seed"]) for job in jobs], [("Alien", 1000001)])

    def test_seed_allocation_excludes_unqueued_saved_pairs(self):
        arguments = ("--games", "Alien", "--new-seeds", "1")
        preview = json.loads(self.enqueue(*arguments, "--dry-run")[0])
        self.assertEqual(preview["seed"], 1000002)
        self.assertFalse(self.queue_dir.exists())
        self.enqueue(*arguments)
        self.assertEqual(read_jobs(self.queue_dir)[0]["seed"], preview["seed"])

    def test_sweep_runs_each_variant_and_pairs_it_with_one_baseline(self):
        from openpyxl import load_workbook

        arguments = ("--experiment", "grid", "--warmup-offset-pairs", '[[40000,-2],[50000,-3]]',
                     "--hash-target-pairs", '[[9,4],[12,16]]')
        self.assertEqual(self.enqueue(*arguments)[-1], "Enqueued 6 jobs")
        self.assertEqual(self.enqueue(*arguments)[-1], "Enqueued 0 jobs")
        jobs = read_jobs(self.queue_dir)
        self.assertEqual(len({job["warmup_key"] for job in jobs}), 2)
        self.assertEqual(len({job["comparison_group"] for job in jobs}), 2)
        for job in jobs:
            settings = job["config"]["JointTrainAgent"]["Retrieval"]
            if "retrieval" in job["stages"]:
                self.assertIn((settings["hash_bits"], settings["target"]), {(9, 4), (12, 16)})
                self.assertEqual(job["warmup_hash_bits"], 10)

        queue = TrainingQueue(self.queue_dir)
        device = {"gpu_type": "A6000", "uuid": "GPU-fixture", "host": "fixture"}
        warmups, branches = [], []

        def execute(runner, stage, warmup=None):
            job = runner.job
            record = {"state": "completed", "job_id": job["id"], "attempt": job["attempts"]}
            if stage == "warmup":
                warmups.append(job["warmup_key"])
                checkpoint = runner.directory / "checkpoint"
                checkpoint.mkdir()
                for name in ("config.pt", "training_state.pt"):
                    (checkpoint / name).write_bytes(b"fixture")
                record["checkpoint"] = str(checkpoint)
            else:
                branches.append((stage, warmup["checkpoint"]))
                score = 10 if stage == "retrieval" else 3
                record.update(eval_return=score, eval_hns=score / 10)
            write_json(runner.directory / "stages" / f"{stage}.json", record)
            return 0

        with patch.object(JobRunner, "execute", execute):
            for _ in jobs:
                job, lease = queue.claim(device)
                with lease:
                    status, error, code = JobRunner(queue, job, ()).run(once=False)
                    self.assertEqual((status, error, code), ("completed", None, 0))
                    queue.finish(job["id"], status)
        self.assertEqual(len(warmups), 2)
        self.assertEqual(len(branches), 6)
        for path in {path for _, path in branches}:
            self.assertCountEqual([stage for stage, checkpoint in branches if checkpoint == path],
                                  ["retrieval", "retrieval", "baseline"])

        jobs = [dict(job, directory=self.queue_dir) for job in read_jobs(self.queue_dir)]
        rows = collect(jobs, offline=True, entity="", project="")
        output = self.root / "report.xlsx"
        save_excel(output, rows, jobs)
        workbook = load_workbook(output, read_only=True)
        self.addCleanup(workbook.close)
        pairs = list(workbook["O-X 비교"].values)[1:]
        self.assertEqual(len(pairs), 4)
        self.assertTrue(all(row[5:8] == (10, 3, 7) for row in pairs))

    def test_invalid_sweeps_do_not_create_a_queue(self):
        for option, value in [("--hash-target-pairs", '[[9,4],[9,4]]'),
                              ("--warmup-offset-pairs", '[["dynamic_warmup",-2],[-1,-2]]'),
                              ("--hash-target-pairs", '[[63,4]]')]:
            with self.subTest(option=option, value=value), patch("sys.stderr", new_callable=StringIO):
                with self.assertRaises(SystemExit) as error:
                    self.enqueue(option, value)
                self.assertEqual(error.exception.code, 1)
                self.assertFalse(self.queue_dir.exists())


if __name__ == "__main__":
    unittest.main()
