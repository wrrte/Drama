"""Show the Drama training queues for the GPU models installed on this machine."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
import sqlite3
import subprocess
import sys

from queue_train import (SCREENING_TARGET, SCREENING_TOLERANCE, TrainingQueue, checkpoint_available,
                         gpu_type, queue_directory, read_jobs, read_json, retry_command, stage_record)


STAGE_LABELS = {"baseline": "baseline 학습·평가", "retrieval": "retrieval 학습·평가"}
STATUS_ORDER = {"running": 0, "pending": 1}


def detect_models(driver_dir=Path("/proc/driver/nvidia/gpus")):
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        names = []
    if not names:
        for path in driver_dir.glob("*/information"):
            for line in path.read_text().splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "Model" and value.strip():
                    names.append(value.strip())
                    break
    models = set()
    for name in names:
        try:
            models.add(gpu_type(name))
        except ValueError:
            continue
    if not models:
        raise ValueError("이 서버의 Drama 지원 GPU를 감지하지 못했습니다. --gpu-type으로 지정하세요.")
    return sorted(models)


def describe_warmup(directory, job_dir, job):
    pinned = read_json(job_dir / "warmup.json")
    if pinned:
        if not checkpoint_available(pinned["checkpoint"]):
            return "지정 warmup 확인 필요", False
        record = pinned
    elif source := job.get("resume_from"):
        label = "기존 warmup 지정" if checkpoint_available(source) else "지정 warmup 확인 필요"
        return label, False
    else:
        cached = read_json(directory / "warmups" / f"{job['warmup_key']}.json") or {}
        record = cached if cached.get("checkpoint") and checkpoint_available(cached["checkpoint"]) else None
        if record is None:
            local = stage_record(job_dir, "warmup")
            if (local.get("state") == "completed" and local.get("job_id") == job["id"]
                    and checkpoint_available(local["checkpoint"])):
                record = local

    if record:
        label = "신규 warmup 수집" if record.get("job_id") == job["id"] else "기존 warmup 재사용"
        return label, True
    labels = {"pending": "신규 warmup 수집 예정", "running": "warmup 준비·수집 중"}
    return labels.get(job["status"], "warmup 미확정"), False


def describe_job(directory, job):
    job_dir = directory / "jobs" / job["id"]
    stages = job["stages"]
    steps = []
    warmup_ready = True
    if "warmup" in stages:
        warmup, warmup_ready = describe_warmup(directory, job_dir, job)
        steps.append(warmup)
    branches = [stage for stage in stages if stage != "warmup"]
    remaining = []
    for stage in branches:
        steps.append(STAGE_LABELS[stage])
        record = stage_record(job_dir, stage)
        if record.get("state") != "completed" or record.get("job_id") != job["id"]:
            remaining.append(stage)
    progress = f"{len(branches) - len(remaining)}/{len(branches)}"
    if job["status"] == "running" and remaining:
        progress += f" · {remaining[0] if warmup_ready else 'warmup 준비·수집'}"
    return " → ".join(steps), progress


def report_screening(directory, models):
    """Show persisted decisions, including seeds selected from older experiments."""
    with TrainingQueue(directory, preview=True).connect() as db:
        for group in db.execute("SELECT * FROM screening ORDER BY gpu_type,game"):
            model, game = group["gpu_type"], group["game"]
            if model not in models:
                continue
            rows = db.execute("""SELECT s.seed,s.score,j.id,j.status FROM screening_seeds s
                                 JOIN jobs j ON j.id=s.job_id WHERE s.gpu_type=? AND s.game=?
                                 AND s.decision IN ('candidate','accepted') ORDER BY s.score DESC,j.seq""",
                              (model, game)).fetchall()
            random, human, paper = json.loads(group["reference"])
            floor = (paper - random) / (human - random) - SCREENING_TOLERANCE
            done = [r for r in rows if r["score"] is not None]
            top = done[:SCREENING_TARGET]
            mean = f"{fmean((r['score'] - random) / (human - random) for r in top):.6f}" if top else "-"
            print(f"{model} {game} {group['status']} {len(done)}/{len(rows)} "
                  f"mean HNS={mean} minimum={floor:.6f} seeds={[r['seed'] for r in top]}")
            for row in rows:
                if row["status"] == "failed":
                    print(f"  {retry_command(directory, row['id'])}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include completed and failed jobs")
    parser.add_argument("--gpu-type", action="append", type=gpu_type,
                        help="Show this GPU pool instead of detecting local GPUs. Can be repeated.")
    parser.add_argument("--queue-dir", type=Path, default=queue_directory())
    args = parser.parse_args(argv)
    try:
        models = sorted(set(args.gpu_type)) if args.gpu_type else detect_models()
        directory = args.queue_dir.expanduser().resolve()
        jobs = read_jobs(directory)
        for model in models:
            selected = [job for job in jobs if job["gpu_type"] == model
                        and (args.all or job["status"] in STATUS_ORDER)]
            # read_jobs already orders by priority and enqueue order within each state.
            selected.sort(key=lambda job: STATUS_ORDER.get(job["status"], 2))
            counts = Counter(job["status"] for job in selected)
            summary = f"실행 중 {counts['running']}개 · 대기 {counts['pending']}개"
            if args.all:
                summary += f" · 완료 {counts['completed']}개 · 실패 {counts['failed']}개"
            print(f"\n[{model}] {summary}")
            for job in selected:
                description, progress = describe_job(directory, job)
                worker = job["worker"] or {}
                device = f"GPU {worker['index']} · " if "index" in worker else ""
                error = f" · {job['error']}" if job["error"] else ""
                print(f"  {job['status']:<9} p={job['priority']}  {job['game']}/{job['seed']}  "
                      f"{device}{description}  [{progress}]  {job['id']}{error}")
        if args.all:
            report_screening(directory, models)
    except (KeyError, OSError, ValueError, sqlite3.Error) as error:
        print(f"큐 조회 오류 · {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
