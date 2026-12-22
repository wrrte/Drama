"""Baseline-only five-seed screening and matched FLASH jobs in the Drama queue."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean
from zipfile import BadZipFile, ZipFile

import yaml

from enqueue_train import DEFAULT_CONFIG, SEED_DIR, game_name, load_config, make_spec, read_seed_selections
from queue_status import detect_models
from queue_train import (SCREENING_TARGET as TARGET, SCREENING_TOLERANCE, TrainingQueue,
                         checkpoint_available, gpu_type, job_row, json_text,
                         queue_directory, read_json, retry_command, stage_record, warmup_key)

FLASH = dict(hash_method="pca_itq", use_pca=True, hash_bits=10, target=4, anchor_offset=-2,
             trigger_mode="z_score", z_score_threshold=3.5, anchor_weight_r=1,
             batch_size_reduction="retrieved", warmup_steps=50_000)


def assignments(models, games):
    owners = {}
    for (game, _), (model, enabled) in read_seed_selections(SEED_DIR).items():
        if enabled and owners.setdefault(game, model) != model:
            raise ValueError(f"Multiple GPU assignments for {game}")
    selected = list(dict.fromkeys(map(game_name, games))) if games else [
        game for game, model in owners.items() if model in models]
    if not selected:
        raise ValueError(f"No enabled games assigned to {models}")
    for game in selected:
        if owners.get(game) not in models:
            raise ValueError(f"{game} is outside the enabled game allocation for {models}")
    return [(owners[game], game) for game in selected]


def baseline_config():
    config = load_config(DEFAULT_CONFIG)
    config["Evaluate"].update(DuringTraining="End", EpisodeNum=10, EverySteps=105_000)
    training = config["JointTrainAgent"]
    training.update(SampleMaxSteps=105_000, FreezeWorldModelAfterSteps=100_000,
                    FreezeBehaviourAfterSteps=100_000)
    training["Retrieval"].update(FLASH, enable=False, save_warmup=True)
    return config


def game_jobs(db, model, game):
    return [job_row(row) for row in db.execute(
        "SELECT * FROM jobs WHERE gpu_type=? AND json_extract(payload,'$.game')=? ORDER BY seq",
        (model, game))]


def compatible(job, config):
    expected = make_spec(config, job["game"], job["seed"], job["gpu_type"], 0, None)
    return (job.get("warmup_key") == expected["warmup_key"]
            and job["config"]["Evaluate"] == config["Evaluate"]
            and "warmup" in job["stages"] and "baseline" in job["stages"])


def baseline_result(queue, job):
    """Use the local, published baseline record and its exact pinned collector."""
    directory = queue.job_dir(job["id"])
    record = stage_record(directory, "baseline")
    pinned = read_json(directory / "warmup.json") or {}
    model = job["gpu_type"]
    score = record.get("eval_return")
    source = record.get("checkpoint")
    if (record.get("job_id") != job["id"] or record.get("stage") != "baseline"
            or record.get("state") != "completed" or record.get("gpu_type") != model
            or not 0 < record.get("attempt", 0) <= job["attempts"]
            or record.get("next_step") != 105_000 or type(score) not in (int, float) or not math.isfinite(score)
            or record["config"]["JointTrainAgent"]["Retrieval"]["enable"] is not False
            or record["config"]["Evaluate"] != job["config"]["Evaluate"]
            or warmup_key(model, record["config"]) != job["warmup_key"]
            or not source or pinned.get("checkpoint") != source
            or pinned.get("state") != "completed" or pinned.get("gpu_type") != model
            or pinned.get("run_id") != Path(source).parent.name
            or pinned["run_id"] != record.get("warmup_run_id")):
        raise ValueError(f"Invalid baseline evaluation or warmup identity for {job['id']}")
    check_warmup(job, source)
    return score, source


def check_warmup(job, source):
    path = Path(source)
    origin = read_json(path.parent / "queue_run.json") or {}
    if (not checkpoint_available(path) or origin.get("state") != "completed"
            or origin.get("stage") != "warmup" or origin.get("checkpoint") != source
            or origin.get("gpu_type") != job["gpu_type"] or origin.get("run_id") != path.parent.name
            or not 50_000 <= origin.get("next_step", 0) < 105_000
            or warmup_key(job["gpu_type"], origin["config"]) != job["warmup_key"]):
        raise ValueError(f"Missing or incompatible warmup: {source}")
    # Inspect the archive directory without reading the large replay tensors.
    for name in ("config.pt", "training_state.pt"):
        with ZipFile(path / name) as archive:
            if not any(item.filename.endswith("/data.pkl") and item.file_size for item in archive.infolist()):
                raise ValueError(f"Incomplete {name}: {source}")


def register(db, job):
    db.execute("""INSERT INTO screening_seeds(gpu_type,game,seed,job_id) VALUES(?,?,?,?)""",
               (job["gpu_type"], job["game"], job["seed"], job["id"]))


def fill(queue, db, group, count):
    model, game = group["gpu_type"], group["game"]
    config = json.loads(group["config"])
    reserved = {seed for _, seed in read_seed_selections(SEED_DIR)}
    seeds = queue.seed_candidates(model, count, db, reserved=reserved)
    specs = [make_spec(config, game, seed, model, group["priority"], "five-seeds") for seed in seeds]
    jobs = queue.insert_jobs(db, specs, seeds=seeds)
    if len(jobs) != count:
        raise ValueError(f"Could not reserve {count} new seeds for {game}")
    for job in jobs:
        register(db, job)
    print(f"+ {model} {game} baseline {seeds}")


def start(queue, db, model, game, config, reference, priority):
    db.execute("""INSERT OR IGNORE INTO screening(gpu_type,game,config,priority,reference)
                  VALUES(?,?,?,?,?)""", (model, game, json_text(config), priority, json_text(reference)))
    group = db.execute("SELECT * FROM screening WHERE gpu_type=? AND game=?", (model, game)).fetchone()
    if group["status"] == "accepted":
        print(f"{model} {game}: five seeds already selected")
        return
    config = json.loads(group["config"])
    known = {r[0] for r in db.execute("SELECT seed FROM screening_seeds WHERE gpu_type=? AND game=?", (model, game))}
    # A seed counts only once, even if it appears in several experiments.
    jobs = game_jobs(db, model, game)
    rank = {"completed": 0, "running": 1, "pending": 2, "failed": 3}
    for job in sorted(jobs, key=lambda j: rank[j["status"]]):
        if job["seed"] in known or not compatible(job, config):
            continue
        register(db, job)
        known.add(job["seed"])
    decide(queue, db, model, game)


def decide(queue, db, model, game):
    """Run under BEGIN IMMEDIATE so simultaneous completions cannot both replace a seed."""
    group = db.execute("SELECT * FROM screening WHERE gpu_type=? AND game=? AND status='screening'",
                       (model, game)).fetchone()
    if not group:
        return
    rows = db.execute("""SELECT j.* FROM screening_seeds s JOIN jobs j ON j.id=s.job_id
                         WHERE s.gpu_type=? AND s.game=? AND s.decision='candidate' ORDER BY j.seq""",
                      (model, game)).fetchall()
    scores = []
    for row in rows:
        job = job_row(row)
        if job["status"] == "failed":
            print(f"{game}/{job['seed']}: retry with {retry_command(queue.directory, job['id'])}")
        if job["status"] != "completed":
            continue
        try:
            score, source = baseline_result(queue, job)
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
            db.execute("UPDATE screening_seeds SET score=NULL,source=NULL WHERE job_id=?", (job["id"],))
            print(f"{game}/{job['seed']}: screening blocked, check job {job['id']}: {error}")
            continue
        db.execute("UPDATE screening_seeds SET score=?,source=? WHERE job_id=?", (score, source, job["id"]))
        scores.append((score, job))

    random, human, paper = json.loads(group["reference"])
    floor = (paper - random) / (human - random) - SCREENING_TOLERANCE
    if len(rows) < TARGET:
        fill(queue, db, group, TARGET - len(rows))
    expected = max(TARGET, len(rows))
    if len(scores) < expected:
        print(f"{model} {game}: screening {len(scores)}/{expected}, minimum mean HNS={floor:.6f}")
        return
    scores.sort(key=lambda pair: -pair[0])
    mean = fmean((score - random) / (human - random) for score, _ in scores[:TARGET])
    passed = mean + 1e-12 >= floor
    for i, (_, job) in enumerate(scores):
        if not passed and i < TARGET - 1:
            continue
        decision = "accepted" if passed and i < TARGET else "rejected"
        db.execute("UPDATE screening_seeds SET decision=? WHERE job_id=?", (decision, job["id"]))
        queue.event(db, job["id"], "seed_" + decision, dict(mean_hns=mean, minimum=floor))
    if passed:
        db.execute("UPDATE screening SET status='accepted' WHERE gpu_type=? AND game=?", (model, game))
        seeds = [job["seed"] for _, job in scores[:TARGET]]
        print(f"{model} {game}: accepted {seeds}, mean HNS={mean:.6f} >= {floor:.6f}")
    else:
        worst = scores[TARGET - 1][1]["seed"]
        print(f"{model} {game}: mean HNS={mean:.6f} < {floor:.6f}, replacing seed {worst}")
        fill(queue, db, group, 1)


def matching_flash(queue, job, spec):
    if ("retrieval" not in job["stages"] or job["seed"] != spec["seed"]
            or job.get("warmup_key") != spec["warmup_key"]
            or job["config"]["Evaluate"] != spec["config"]["Evaluate"]):
        return False
    retrieval = job["config"]["JointTrainAgent"]["Retrieval"]
    if any(retrieval.get(k) != v for k, v in FLASH.items()):
        return False
    pinned = read_json(queue.job_dir(job["id"]) / "warmup.json") or {}
    source = pinned.get("checkpoint") or job.get("resume_from")
    if not source and job["status"] in ("pending", "running"):
        catalog = read_json(queue.catalog(job["warmup_key"])) or {}
        source = catalog.get("checkpoint")
    return source == spec["resume_from"]


def add_flash(queue, db, model, game, priority, no_wandb):
    selected = db.execute("""SELECT j.*, s.source FROM screening_seeds s JOIN jobs j ON j.id=s.job_id
                             WHERE s.gpu_type=? AND s.game=? AND s.decision='accepted'
                             AND j.status='completed' ORDER BY s.seed""", (model, game)).fetchall()
    if len(selected) != TARGET:
        print(f"{model} {game}: skip until five seeds are selected")
        return
    jobs = game_jobs(db, model, game)
    for row in selected:
        baseline = job_row(row)
        seed = baseline["seed"]
        try:
            check_warmup(baseline, row["source"])
        except (OSError, ValueError, TypeError, KeyError, BadZipFile) as error:
            print(f"{model} {game}/{seed}: skip unavailable warmup: {error}")
            continue
        config = deepcopy(baseline["config"])
        config["JointTrainAgent"]["Retrieval"].update(FLASH, enable=True, save_warmup=True)
        if no_wandb:
            config["Wandb"]["Init"]["Mode"] = "disabled"
        spec = make_spec(config, game, seed, model, priority, "full-flash", row["source"])
        if spec["warmup_key"] != baseline["warmup_key"]:
            raise ValueError(f"FLASH settings are incompatible with the selected warmup: {game}/{seed}")
        existing = next((j for j in jobs if matching_flash(queue, j, spec)), None)
        if existing:
            if existing["status"] == "failed":
                print(f"{game}/{seed}: retry with {retry_command(queue.directory, existing['id'])}")
            continue
        spec["baseline_job_id"] = baseline["id"]
        if queue.insert_jobs(db, [spec]):
            print(f"+ {model} {game} retrieval seed={seed}")


def main(argv=None, *, flash=False):
    parser = argparse.ArgumentParser(description="Queue full FLASH on selected seeds." if flash else
                                     "Select five shared warmups by DramaXS baseline mean HNS.")
    parser.add_argument("--gpu-type", type=gpu_type, action="append", help="Default: detected local GPUs")
    parser.add_argument("--games", nargs="+", help="Default: all enabled games assigned to these GPUs")
    parser.add_argument("--queue-dir", type=Path, default=queue_directory())
    parser.add_argument("--priority", type=int, default=0 if flash else 10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    try:
        pairs = assignments(args.gpu_type or detect_models(), args.games)
        if not flash:
            from check_shared_warmup_results import load_references

            references = load_references()
            config = baseline_config()
            if args.no_wandb:
                config["Wandb"]["Init"]["Mode"] = "disabled"
        queue = TrainingQueue(args.queue_dir.expanduser(), preview=args.dry_run)
        if args.dry_run:
            print("Preview only. No changes to the training queue.")
        print(f"{len(pairs)} games, 50k warmup, 100k updates, 105k final, 10 episodes. "
              "FLASH: PCA-ITQ 10 bits, target 4, anchor_weight_r=1")
        with queue.connect() as db:
            before = db.execute("SELECT count(*) FROM jobs").fetchone()[0]
            for model, game in pairs:
                if flash:
                    add_flash(queue, db, model, game, args.priority, args.no_wandb)
                else:
                    ref = references[game]
                    start(queue, db, model, game, config, (ref.random, ref.human, ref.paper), args.priority)
            count = db.execute("SELECT count(*) FROM jobs").fetchone()[0] - before
        print(f"{'Would add' if args.dry_run else 'Added'} {count} job(s)")
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error, yaml.YAMLError) as error:
        parser.exit(1, f"Drama queue: {error}\n")
