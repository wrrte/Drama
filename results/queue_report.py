"""CSV and Excel reports for tracked Drama training jobs."""

from collections import Counter, defaultdict
from copy import deepcopy
import csv
import io
from math import isfinite
from pathlib import Path
from statistics import fmean, median
import sys
from tempfile import NamedTemporaryFile

from queue_train import ROOT, fingerprint, lock, read_jobs, read_json, report_stage_record, stage_record, write_atomic, write_json


FIELDS = (
    "Job ID", "Experiment", "GPU", "Priority", "Game", "Seed", "Stage", "State", "Attempt",
    "Backbone", "Policy", "Settings ID", "Warmup Steps", "Warmup Step", "Batch Size Reduction", "Hash Bits",
    "Retrieval Target", "Anchor Offset", "Anchor Weight", "Eval Return", "Eval HNS", "Eval Source",
    "Run ID", "W&B Run", "Warmup Run ID", "Warmup Path", "Error",
)


def settings_id(config, *, warmup_hash_bits=None):
    settings = deepcopy(config)
    del settings["BasicSettings"]["Seed"], settings["BasicSettings"]["Env_name"]
    settings.pop("n", None)
    settings.pop("Wandb", None)
    if warmup_hash_bits is not None:
        settings["warmup_hash_bits"] = warmup_hash_bits
    return fingerprint(settings)[:12]


def remote_evaluation(api, record, job, stage, entity, project):
    run = api.run(f"{record.get('entity') or entity}/{record.get('project') or project}/{record['run_id']}")
    metadata = run.config.get("DramaQueue", {})
    if any(metadata.get(key) != value for key, value in {
            "job_id": job["id"], "stage": stage, "attempt": record["attempt"], "gpu_type": job["gpu_type"],
    }.items()):
        return None, None
    if run.state != "finished" or run.summary.get("_step") != job["config"]["JointTrainAgent"]["SampleMaxSteps"]:
        return None, None
    score = run.summary.get("evaluate/score")
    hns = run.summary.get("evaluate/normalised_score")
    return (score if isinstance(score, (int, float)) and isfinite(score) else None,
            hns if isinstance(hns, (int, float)) and isfinite(hns) else None)


def collect(jobs, *, offline, entity, project):
    rows = []
    api = None
    for job in jobs:
        directory = job["directory"] / "jobs" / job["id"]
        pinned = read_json(directory / "warmup.json") or {}
        warmup = pinned or stage_record(directory, "warmup")
        config = job["config"]
        retrieval = config["JointTrainAgent"]["Retrieval"]
        setting = settings_id(config, warmup_hash_bits=job.get("warmup_hash_bits"))
        unfinished = False
        for stage in job["stages"]:
            record = report_stage_record(directory, stage)
            if stage == "warmup" and pinned:
                record = pinned
            expected = record.get("attempt") == job["attempts"]
            error = None
            if record.get("state") == "completed":
                state = "completed"
            elif not unfinished and job["status"] in ("running", "failed"):
                state = job["status"]
                error = job["error"]
            else:
                state = "pending"
            unfinished = unfinished or state != "completed"
            score = record.get("eval_return")
            hns = record.get("eval_hns")
            source = "local" if score is not None else None
            run_id = record.get("run_id") if state == "completed" or expected else None
            if (not offline and score is None and run_id and stage != "warmup" and state == "completed"
                    and config["Evaluate"]["DuringTraining"] == "End"):
                import wandb

                try:
                    if api is None:
                        api = wandb.Api(timeout=20)
                    score, hns = remote_evaluation(api, record, job, stage, entity, project)
                except wandb.errors.Error as exc:
                    print(f"W&B run {run_id}: {exc}", file=sys.stderr)
                if score is not None:
                    source = "wandb"
            run_entity = record.get("entity") or entity
            run_project = record.get("project") or config["Wandb"]["Init"]["Project"]
            run_url = f"https://wandb.ai/{run_entity}/{run_project}/runs/{run_id}" if run_id else None
            rows.append(dict(zip(FIELDS, (
                job["id"], job.get("experiment"), job["gpu_type"], job["priority"], job["game"], job["seed"],
                stage, state, record.get("attempt") if state == "completed" or expected else None,
                config["Models"]["WorldModel"]["Backbone"], config["Models"]["Agent"]["Policy"], setting,
                retrieval["warmup_steps"] if "warmup" in job["stages"] else None,
                warmup.get("next_step"), retrieval["batch_size_reduction"], retrieval["hash_bits"],
                retrieval["target"], retrieval["anchor_offset"],
                f"r={retrieval['anchor_weight_r']}" if retrieval.get("anchor_weight_r") is not None
                else retrieval["anchor_weight"],
                score, hns, source, run_id, run_url, warmup.get("run_id"),
                warmup.get("checkpoint") or job.get("resume_from"), error,
            ))))
    return rows


def save_excel(path, rows, jobs=()):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    summary = book.active
    summary.title = "진행률"
    summary.append(("GPU", "단계", "대기", "실행 중", "완료", "실패", "전체"))
    states = defaultdict(Counter)
    by_job = defaultdict(dict)
    comparisons = {job["id"]: job["comparison_group"] for job in jobs if job.get("comparison_group")}
    # Full FLASH can follow an existing baseline from a different experiment.
    matched = {job["id"]: job["baseline_job_id"] for job in jobs if job.get("baseline_job_id")}
    matched_ids = set(matched.values())
    sweep_baselines = {}
    sweep_retrievals = set()
    runs = book.create_sheet("Runs")
    runs.append(FIELDS)
    for row in rows:
        runs.append(tuple(row[field] for field in FIELDS))
        if row["W&B Run"]:
            cell = runs.cell(runs.max_row, FIELDS.index("W&B Run") + 1)
            cell.hyperlink = row["W&B Run"]
            cell.style = "Hyperlink"
        states[row["GPU"], row["Stage"]][row["State"]] += 1
        if row["Stage"] != "warmup":
            by_job[row["Job ID"]][row["Stage"]] = row
            group = comparisons.get(row["Job ID"])
            if group and row["Stage"] == "retrieval":
                sweep_retrievals.add(group)
            if group and row["Stage"] == "baseline" and row["State"] == "completed" and row["Warmup Path"]:
                sweep_baselines.setdefault((group, row["Warmup Path"]), row)
    for (model, stage), counts in sorted(states.items()):
        summary.append((model, stage, *(counts[key] for key in ("pending", "running", "completed", "failed")),
                        sum(counts.values())))

    paired = book.create_sheet("O-X 비교")
    paired.append(("GPU", "게임", "시드", "설정 ID", "Job ID", "O 점수", "X 점수", "O−X", "O HNS", "X HNS", "Δ HNS"))
    groups = defaultdict(list)
    for stages in by_job.values():
        on, off = stages.get("retrieval", {}), stages.get("baseline", {})
        first = on or off
        comparison = comparisons.get(first["Job ID"])
        if on and first["Job ID"] in matched:
            baseline = by_job.get(matched[first["Job ID"]], {}).get("baseline")
            if baseline and on["Warmup Path"] and baseline["Warmup Path"] == on["Warmup Path"]:
                off = baseline
        elif not on and first["Job ID"] in matched_ids:
            continue
        elif comparison and on:
            off = sweep_baselines.get((comparison, on["Warmup Path"]), off)
        elif comparison in sweep_retrievals:
            continue
        o, x = on.get("Eval Return"), off.get("Eval Return")
        oh, xh = on.get("Eval HNS"), off.get("Eval HNS")
        delta = o - x if o is not None and x is not None else None
        delta_hns = oh - xh if oh is not None and xh is not None else None
        key = first["GPU"], first["Game"], first["Settings ID"]
        paired.append((*key[:2], first["Seed"], key[2], first["Job ID"], o, x, delta, oh, xh, delta_hns))
        if delta_hns is not None:
            groups[key].append((oh, xh, delta_hns))

    settings = book.create_sheet("설정별 HNS")
    settings.append(("GPU", "게임", "설정 ID", "비교 시드 수", "O Mean HNS", "X Mean HNS", "Mean Δ HNS", "Median Δ HNS"))
    for key, values in sorted(groups.items()):
        on, off, differences = zip(*values)
        settings.append((*key, len(values), fmean(on), fmean(off), fmean(differences), median(differences)))
    for sheet in book:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for column in sheet.columns:
            for cell in column:
                if cell.row == 1:
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill("solid", fgColor="24425A")
                elif type(cell.value) is float:
                    cell.number_format = "0.0000"
                elif cell.data_type == "f":
                    cell.data_type = "s"
            width = max(len(str(cell.value or "")) for cell in column)
            sheet.column_dimensions[get_column_letter(column[0].column)].width = min(58, max(12, width + 3))

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        book.save(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(args):
    jobs_by_id = {}
    for directory in args.queue_dir:
        directory = directory.expanduser().resolve()
        for job in read_jobs(directory):
            previous = jobs_by_id.get(job["id"])
            if previous is None or previous["attempts"] < job["attempts"]:
                jobs_by_id[job["id"]] = dict(job, directory=directory)
    jobs = list(jobs_by_id.values())
    if args.list_experiments:
        for name, count in sorted(Counter(job["experiment"] for job in jobs if job["experiment"]).items()):
            print(f"{name}\t{count} jobs")
        return
    jobs = [job for job in jobs if (not args.experiment or job["experiment"] == args.experiment)
            and (not args.gpu_type or job["gpu_type"] == args.gpu_type)
            and (not args.job_id or job["id"] in args.job_id)]
    if not jobs and (args.experiment or args.job_id):
        raise ValueError("No jobs match the selected experiment or job IDs")
    jobs.sort(key=lambda job: (-job["priority"], job["created"], job["id"]))
    directory = ROOT / "results" / "experiments" / (args.experiment or "_all")
    output = Path(args.output) if args.output else directory / "runs.csv"
    excel = Path(args.excel_output) if args.excel_output else directory / "results.xlsx"
    manifest = directory / "manifest.json"
    manifest_lock = manifest.with_suffix(".lock")
    reserved = {manifest.resolve(), manifest_lock.resolve()}
    if output.resolve() in reserved or ((args.excel or args.excel_output) and
            (excel.suffix.lower() != ".xlsx" or excel.resolve() in reserved | {output.resolve()})):
        raise ValueError("Choose separate CSV, JSON manifest, and .xlsx paths")
    with lock(manifest_lock):
        rows = collect(jobs, offline=args.offline, entity=args.entity, project=args.project)
        contents = io.StringIO(newline="")
        writer = csv.DictWriter(contents, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        write_atomic(output, contents.getvalue())
        manifest_jobs = [{key: job.get(key) for key in ("id", "experiment", "gpu_type", "game", "seed", "stages",
                                                      "config", "warmup_key", "resume_from", "warmup_hash_bits",
                                                      "comparison_group", "baseline_job_id")} for job in jobs]
        write_json(manifest, {"experiment": args.experiment, "jobs": manifest_jobs})
        print(f"{len(jobs)} jobs, {len(rows)} stages → {output}")
        if args.excel or args.excel_output:
            save_excel(excel, rows, jobs)
            print(f"Excel → {excel}")
