"""End-to-end screening with a temporary SQLite queue and small CPU checkpoints."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from enqueue_train import DEFAULT_CONFIG, load_config, make_spec
from queue_five_seeds import assignments, main
from queue_job import JobRunner
from queue_train import TrainingQueue, read_jobs, read_json, write_json


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name) / "queue"
        self.args = ["--queue-dir", str(self.directory), "--gpu-type", "A6000", "--games", "Pong"]
        self.queue = None

    def enqueue(self, *args, flash=False):
        output = StringIO()
        with redirect_stdout(output):
            main(self.args + list(args), flash=flash)
        if self.directory.exists():
            self.queue = TrainingQueue(self.directory)
        return output.getvalue()

    def candidates(self, decision):
        with self.queue.connect() as db:
            return {r["seed"]: r["source"] for r in db.execute(
                "SELECT * FROM screening_seeds WHERE decision=?", (decision,))}

    def complete(self, score):
        job, lease = self.queue.claim({"gpu_type": "A6000"})
        with lease:
            if score is None:
                self.queue.finish(job["id"], "failed", "fixture")
                return job

            runner = JobRunner(self.queue, job, ())

            def execute(stage, warmup=None):
                config = deepcopy(job["config"])
                config["Models"]["WorldModel"]["TotalParamNum"] = 123
                ret = config["JointTrainAgent"]["Retrieval"]
                ret.update(enable=stage != "baseline", save_warmup=stage == "warmup")
                record = dict(job_id=job["id"], gpu_type="A6000", state="completed", config=config,
                              run_id=job["id"] + stage, stage=stage, attempt=job["attempts"])
                if stage == "warmup":
                    path = runner.directory / record["run_id"] / "shared_warmup"
                    path.mkdir(parents=True)
                    torch.save(config, path / "config.pt")
                    torch.save({"fixture": True}, path / "training_state.pt")
                    record.update(checkpoint=str(path), next_step=50_123)
                    write_json(path.parent / "queue_run.json", record)
                else:
                    record.update(checkpoint=warmup["checkpoint"], warmup_run_id=warmup["run_id"],
                                  next_step=105_000, eval_return=score, eval_hns=(score + 21) / 36)
                write_json(runner.directory / "stages" / f"{stage}.json", record)
                return 0

            with patch.object(runner, "execute", execute):
                status, error, code = runner.run(once=False)
            self.assertEqual((status, error, code), ("completed", None, 0))
            self.queue.finish(job["id"], status)
        return job

    def test_assignment_and_preview(self):
        self.assertEqual(len(assignments(["A6000"], None)), 15)
        self.assertEqual(len(assignments(["3090"], None)), 11)
        with self.assertRaises(ValueError):
            assignments(["3090"], ["Pong"])
        self.assertIn("Would add 5", self.enqueue("--dry-run"))
        self.assertFalse(self.directory.exists())
        self.enqueue("--no-wandb")
        self.assertIn("Added 0", self.enqueue())
        jobs = read_jobs(self.directory)
        self.assertEqual(len({j["seed"] for j in jobs}), 5)
        for job in jobs:
            self.assertEqual(job["stages"], ["warmup", "baseline"])
            self.assertEqual(job["priority"], 10)
            self.assertEqual(job["config"]["Evaluate"]["EpisodeNum"], 10)
            self.assertEqual(job["config"]["Wandb"]["Init"]["Mode"], "disabled")

    def test_replacement_and_pinned_flash(self):
        self.enqueue()
        worst = self.complete(-20)
        for _ in range(4):
            self.complete(14)
        self.assertEqual(set(self.candidates("rejected")), {worst["seed"]})
        self.assertEqual(len(read_jobs(self.directory)), 6)
        self.assertIn("Added 0", self.enqueue(flash=True))
        self.complete(14)
        selected = self.candidates("accepted")
        self.assertEqual(len(selected), 5)
        self.assertIn("Would add 5", self.enqueue("--dry-run", flash=True))
        self.assertEqual(len(read_jobs(self.directory)), 6)
        self.assertIn("Added 5", self.enqueue(flash=True))
        self.assertIn("Added 0", self.enqueue(flash=True))
        for _ in range(5):
            job = self.complete(-21)
            self.assertEqual(job["stages"], ["warmup", "retrieval"])
            self.assertEqual(job["priority"], 0)
            self.assertEqual(job["resume_from"], selected[job["seed"]])
            self.assertFalse((self.queue.job_dir(job["id"]) / "stages/warmup.json").exists())
            settings = job["config"]["JointTrainAgent"]["Retrieval"]
            self.assertEqual([settings[k] for k in ("hash_method", "hash_bits", "target", "anchor_offset",
                                                     "z_score_threshold", "anchor_weight_r")],
                             ["pca_itq", 10, 4, -2, 3.5, 1])
        self.assertIn("Added 0", self.enqueue(flash=True))
        self.assertEqual(self.candidates("accepted"), selected)

        from openpyxl import load_workbook
        from queue_status import report_screening
        from results.queue_report import collect, save_excel

        with redirect_stdout(StringIO()) as output:
            report_screening(self.directory, ["A6000"])
        self.assertIn("Pong accepted 5/5", output.getvalue())
        jobs = [dict(j, directory=self.directory) for j in read_jobs(self.directory)]
        rows = collect(jobs, offline=True, entity="", project="")
        path = self.directory / "report.xlsx"
        save_excel(path, rows, jobs)
        book = load_workbook(path, read_only=True)
        self.addCleanup(book.close)
        pairs = [row for row in book["O-X 비교"].values if row[2] in selected]
        self.assertEqual(len(pairs), 5)
        self.assertTrue(all(row[5:8] == (-21, 14, -35) for row in pairs))

    def test_existing_baselines_top_five_and_threshold_equality(self):
        self.queue = TrainingQueue(self.directory)
        config = load_config(DEFAULT_CONFIG)
        config["JointTrainAgent"]["Retrieval"].update(enable=False, save_warmup=True)
        config["JointTrainAgent"]["Retrieval"].pop("hash_method")
        specs = [make_spec(config, "Pong", seed, "A6000", 0, None) for seed in range(6)]
        self.queue.enqueue(lambda _: specs)
        for score in [-21, 13, 13, 13, 13, 14]:
            self.complete(score)
        self.assertIn("accepted", self.enqueue())
        self.assertEqual(set(self.candidates("accepted")), set(range(1, 6)))
        self.assertEqual(set(self.candidates("rejected")), {0})
        self.assertIn("Added 5", self.enqueue(flash=True))
        self.complete(11)  # Validate explicit reuse of a legacy PCA checkpoint for PCA-ITQ.

    def test_failure_waits_for_retry_and_missing_warmup_is_skipped(self):
        self.enqueue()
        failed = self.complete(None)
        for _ in range(4):
            self.complete(20)
        self.assertIn("retry " + failed["id"], self.enqueue())
        self.assertFalse(self.candidates("accepted"))
        self.assertEqual(len(read_jobs(self.directory)), 5)
        self.queue.retry(failed["id"])
        self.complete(20)
        source = self.candidates("accepted")[failed["seed"]]
        (Path(source) / "training_state.pt").write_bytes(b"corrupt")
        self.assertIn("Added 4", self.enqueue(flash=True))
        flash_failed = self.complete(None)
        output = self.enqueue(flash=True)
        self.assertIn("retry " + flash_failed["id"], output)
        self.assertIn("Added 0", output)

    def test_duplicate_seed_and_wrong_evaluation_do_not_count(self):
        self.queue = TrainingQueue(self.directory)
        config = load_config(DEFAULT_CONFIG)
        config["JointTrainAgent"]["Retrieval"].update(enable=False, save_warmup=True)
        for episodes, seed in [(10, 12), (10, 12), (100, 14)]:
            config["Evaluate"]["EpisodeNum"] = episodes
            self.queue.enqueue(lambda _: [make_spec(config, "Pong", seed, "A6000", 0, None)])
            self.complete(20)
        self.assertIn("Added 4", self.enqueue())
        candidates = self.candidates("candidate")
        self.assertEqual(len(candidates), 5)
        self.assertIn(12, candidates)
        self.assertNotIn(14, candidates)

    def test_concurrent_completions_create_one_replacement(self):
        self.enqueue()
        with ThreadPoolExecutor(2) as executor:
            list(executor.map(self.complete, [0, 0, 0, 0, 0]))
        self.assertEqual(len(self.candidates("rejected")), 1)
        self.assertEqual(len(self.candidates("candidate")), 5)
        self.assertEqual(len(read_jobs(self.directory)), 6)

    def test_wrong_baseline_provenance_blocks_acceptance(self):
        self.enqueue()
        job = self.complete(20)
        path = self.queue.job_dir(job["id"]) / "stages/baseline.json"
        write_json(path, dict(read_json(path), warmup_run_id="different"))
        for _ in range(4):
            self.complete(20)
        self.assertIn("screening blocked", self.enqueue())
        self.assertIn("Added 0", self.enqueue(flash=True))


if __name__ == "__main__":
    unittest.main()
