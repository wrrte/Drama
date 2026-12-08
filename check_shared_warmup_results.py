"""Report Drama's local shared warmups and their linked final evaluations."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sqlite3
from statistics import fmean, median
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
import yaml

from queue_train import GPU_MODELS, experiment_name, gpu_type, queue_directory, read_jobs, stage_record
from results.convert_csv_to_excel import REFERENCE_SCORES


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ATARI_PERFORMANCE = ROOT / "atari_performance.csv"
WARMUP_STEP = 50_000
FINAL_STEP = 105_000
FREEZE_STEP = 100_000
EVAL_EPISODES = 10
SEED_COUNTS = (2, 3, 4)
FOLLOWUP_SUFFIX = "-followup"
DATA_ERRORS = (OSError, ValueError, KeyError, TypeError, BadZipFile)


@dataclass(frozen=True)
class Reference:
    random: float
    human: float
    paper: float

    def hns(self, score):
        return (score - self.random) / (self.human - self.random)


@dataclass(frozen=True)
class Warmup:
    path: Path
    run_id: str
    game: str
    seed: int
    gpu: str | None
    step: int | None
    branches: str | None


@dataclass(frozen=True)
class Evaluation:
    warmup: Warmup
    run_id: str
    setting: tuple
    score: float
    source: str


def finite_number(value):
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise ValueError(f"Expected a numeric value, found {value!r}")
    number = float(str(value).replace(",", ""))
    if not isfinite(number):
        raise ValueError(f"Expected a finite value, found {value!r}")
    return number


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def load_references():
    with ATARI_PERFORMANCE.open(newline="", encoding="utf-8") as stream:
        benchmarks = {row["Task"]: row for row in csv.DictReader(stream)}
    return {
        game: Reference(finite_number(benchmarks["Random"][game]), finite_number(benchmarks["Human"][game]), paper)
        for game, (_, _, paper) in REFERENCE_SCORES.items()
    }


def load_legacy_seed_counts(path):
    with path.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            rows = book["Games"].values
            header = next(rows, ())
            game_index, count_index = header.index("Game"), header.index("N")
            counts = {}
            for row in rows:
                game, count = row[game_index], row[count_index]
                if game is None and count is None:
                    continue
                if game not in REFERENCE_SCORES or game in counts or count not in SEED_COUNTS:
                    raise ValueError(f"Invalid Drama seed count: {game!r}, {count!r}")
                counts[game] = int(count)
        finally:
            book.close()
    if set(counts) != set(REFERENCE_SCORES):
        raise ValueError("The Drama seed count workbook must cover the 26 Atari games")
    return counts


def load_allocation(path, references):
    if path is None:
        return {}
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book["게임 배정"].iter_rows(max_col=3, values_only=True)
        if next(rows, ()) != ("GPU", "게임", "권장 시드 수"):
            raise ValueError("Expected GPU, 게임, 권장 시드 수 in the 게임 배정 sheet")
        allocation = {}
        for gpu, game, count in rows:
            if (gpu, game, count) == (None, None, None):
                continue
            gpu = gpu_model(gpu)
            if (gpu not in GPU_MODELS or game not in references or game in allocation
                    or type(count) is not int or count not in SEED_COUNTS):
                raise ValueError(f"Invalid allocation row: {gpu!r}, {game!r}, {count!r}")
            allocation[game] = (gpu, count)
    finally:
        book.close()
    if set(allocation) != set(references):
        raise ValueError("The allocation must assign all 26 games to a supported GPU")
    return allocation


def gpu_model(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return gpu_type(value)
    except ValueError:
        return value.strip()


def recorded_gpu(metadata):
    return gpu_model(metadata.get("gpu") or metadata.get("gpu_type"))


def run_ids(wandb_dir):
    runs = {}
    for path in sorted(wandb_dir.glob("*run-*/files")):
        run_id = path.parent.name.rsplit("-", 1)[-1]
        runs[run_id] = path
    return runs


class RunRecords:
    def __init__(self, wandb_dir, project):
        self.local = run_ids(wandb_dir)
        self.project = project
        self.api = None
        if project:
            import wandb

            self.api = wandb.Api()
            self.comm_error = wandb.errors.CommError

    def read(self, run_id, *, config=False):
        files = self.local.get(run_id)
        metadata = summary = settings = None
        if files:
            metadata_path = files / "wandb-metadata.json"
            summary_path = files / "wandb-summary.json"
            if metadata_path.is_file():
                metadata = read_json(metadata_path)
            if summary_path.is_file():
                summary = read_json(summary_path)
            if config and (files / "config.yaml").is_file():
                data = yaml.safe_load((files / "config.yaml").read_text(encoding="utf-8"))
                settings = {key: value["value"] for key, value in data.items()
                            if isinstance(value, dict) and "value" in value}
        if self.api and (not recorded_gpu(metadata or {}) or summary is None or config and not settings):
            try:
                run = self.api.run(f"{self.project}/{run_id}")
            except self.comm_error as error:
                print(f"Could not read W&B run {run_id}: {error}", file=sys.stderr)
            else:
                summary = summary or dict(run.summary)
                settings = settings or run.config
                metadata = metadata if recorded_gpu(metadata or {}) else run.metadata
        return metadata or {}, summary or {}, settings or {}


def load_run_scores(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"Run ID", "State", "Game", "Seed", "Retrieval", "Eval Return"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing run columns in {path}")
        rows = {}
        for row in reader:
            run_id = row["Run ID"]
            if not run_id:
                continue
            if run_id in rows and rows[run_id] != row:
                raise ValueError(f"Conflicting archived rows for run {run_id}")
            rows[run_id] = row
        return rows


def identity(config):
    basic = config["BasicSettings"]
    prefix, game = basic["Env_name"].split("/", 1)
    seed = basic["Seed"]
    if prefix != "ALE" or not game.endswith("-v5") or game[:-3] not in REFERENCE_SCORES:
        raise ValueError(f"Outside the Drama Atari benchmark: {basic['Env_name']}")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"Invalid seed: {seed!r}")
    return game[:-3], seed


def inspect_warmup(path, records, local_gpu):
    import torch
    from pickle import UnpicklingError

    config = path / "config.pt"
    state = path / "training_state.pt"
    try:
        settings = torch.load(config, map_location="cpu", weights_only=True)
        # Read the archive directory without loading the checkpoint's models or replay.
        with ZipFile(state) as archive:
            if not any(file.filename.endswith("/data.pkl") and file.file_size for file in archive.infolist()):
                raise ValueError("training_state.pt has no PyTorch checkpoint data")
    except (RuntimeError, EOFError, UnpicklingError) as error:
        raise ValueError(f"Unreadable checkpoint: {error}") from error
    game, seed = identity(settings)
    if settings["JointTrainAgent"]["Retrieval"]["warmup_steps"] != WARMUP_STEP:
        raise ValueError("Warmup target is outside the 50,000-step cohort")

    run_id = path.parent.name
    queue_run = path.parent / "queue_run.json"
    aliases = [path]
    metadata, step = {}, None
    if queue_run.is_file():
        metadata = read_json(queue_run)
        step = metadata.get("next_step")
        if metadata.get("checkpoint"):
            aliases.append(Path(metadata["checkpoint"]))
    elif records is not None:
        metadata, summary, _ = records.read(run_id)
        step = summary.get("Retrieval/shared_warmup_ended_at_step")
    if step is not None:
        numeric = finite_number(step)
        if not numeric.is_integer() or not WARMUP_STEP <= numeric < FINAL_STEP:
            raise ValueError(f"Invalid saved warmup step: {step}")
        step = int(numeric)
    manifest = path / "branches.json"
    if manifest.is_file():
        original = Path(read_json(manifest)["checkpoint_dir"])
        if original.is_absolute():
            aliases.append(original)
    status = None
    if (path / "branch_results.json").is_file():
        progress = read_json(path / "branch_results.json")
        exit_codes = progress.get("exit_codes", {})
        status = " · ".join([progress.get("status") or "미기록", *(
            f"{branch}={code}" for branch, code in exit_codes.items()
        )])
    return Warmup(path, run_id, game, seed, recorded_gpu(metadata) or local_gpu, step, status), aliases


def inspect_evaluation(path, warmup, resume, records=None, archive=None, *, queued_run=None):
    run_id = path.parent.name
    step = resume["next_step"]
    if (type(step) is not int or not WARMUP_STEP <= step < FINAL_STEP
            or warmup.step is not None and step != warmup.step):
        raise ValueError("Resume step does not match the shared warmup")
    enabled = resume["retrieval_enabled"]
    if type(enabled) is not bool:
        raise ValueError("Resume record does not identify a baseline or retrieval branch")
    ckpt = path.parent / "ckpt"
    if not (ckpt / "training_complete.json").is_file():
        raise ValueError("Final training completion marker is missing")
    complete = read_json(ckpt / "training_complete.json")
    if complete["next_step"] != FINAL_STEP or any(
        not (ckpt / filename).is_file() or (ckpt / filename).stat().st_size == 0
        for filename in ("world_model.pth", "agent.pth")
    ):
        raise ValueError("Training completion marker or final models do not match Drama's final step")

    queue_run = path.parent / "queue_run.json"
    local = queued_run if queued_run is not None else (read_json(queue_run) if queue_run.is_file() else {})
    if local.get("state") == "completed":
        metadata, config, summary = local, local["config"], {}
    else:
        metadata, summary, config = records.read(run_id, config=True)
    if not config:
        raise ValueError("Evaluation settings are missing from the run config")
    if identity(config) != (warmup.game, warmup.seed):
        raise ValueError("Run game or seed does not match the warmup")
    gpu = recorded_gpu(metadata)
    if gpu and warmup.gpu and gpu.upper() != warmup.gpu.upper():
        raise ValueError(f"Evaluation GPU {gpu} differs from the warmup GPU {warmup.gpu}")
    training = config["JointTrainAgent"]
    retrieval = training["Retrieval"]
    evaluate = config["Evaluate"]
    protocol = (training["SampleMaxSteps"], training["FreezeWorldModelAfterSteps"],
                training["FreezeBehaviourAfterSteps"], evaluate["DuringTraining"], evaluate["EpisodeNum"])
    if protocol != (FINAL_STEP, FREEZE_STEP, FREEZE_STEP, "End", EVAL_EPISODES):
        raise ValueError(f"Evaluation protocol differs from the Drama benchmark: {protocol}")
    if retrieval["enable"] is not enabled:
        raise ValueError("Run config and resume record disagree on retrieval mode")
    final_score = summary.get("evaluate/score")
    if queued_run is not None and local.get("eval_return") is None:
        raise ValueError("Completed queue stage has no recorded final evaluation score")
    if queued_run is not None or local.get("state") == "completed" and local.get("eval_return") is not None:
        expected_stage = "retrieval" if enabled else "baseline"
        if local["stage"] != expected_stage or local["run_id"] != run_id or local["next_step"] != FINAL_STEP:
            raise ValueError("Local evaluation record does not match the completed run")
        score, source = finite_number(local["eval_return"]), "로컬 평가"
    elif final_score is not None:
        eval_step = summary.get("_step")
        if eval_step is not None and eval_step != FINAL_STEP:
            raise ValueError(f"Score was logged at step {eval_step}, expected {FINAL_STEP}")
        score, source = finite_number(final_score), "W&B summary"
    else:
        row = archive.get(run_id)
        mode = "O" if enabled else "X"
        if (row is None or row["State"].strip().lower() != "finished" or
                (row["Game"], row["Seed"], row["Retrieval"]) != (warmup.game, str(warmup.seed), mode)):
            raise ValueError("No finished evaluation score for this run ID")
        score, source = finite_number(row["Eval Return"]), "W&B CSV"
    models = config["Models"]
    setting = (enabled, models["WorldModel"]["Backbone"], models["Agent"]["Policy"],
               retrieval.get("hash_bits") if enabled else None,
               retrieval.get("target") if enabled else None,
               retrieval.get("anchor_offset") if enabled else None,
               retrieval.get("anchor_weight") if enabled else None,
               retrieval.get("batch_size_reduction") if enabled else None)
    return Evaluation(warmup, run_id, setting, score, source)


def collect(saved_models, records, archive, local_gpu):
    warmups, aliases, evaluations, issues = [], defaultdict(set), [], []
    for path in sorted({path.resolve() for path in saved_models.rglob("shared_warmup")}):
        if not path.is_dir():
            continue
        try:
            warmup, paths = inspect_warmup(path.resolve(), records, local_gpu)
        except (*DATA_ERRORS, yaml.YAMLError) as error:
            issues.append(("warmup", str(path), None, str(error)))
            continue
        warmups.append(warmup)
        for name in paths:
            aliases[name].add(warmup)

    for path in sorted({path.resolve() for path in saved_models.rglob("shared_warmup.json")}):
        checkpoint = None
        try:
            resume = read_json(path)
            checkpoint = Path(resume["checkpoint"])
            candidates = aliases.get(checkpoint) or aliases.get(checkpoint.resolve())
            if not candidates or len(candidates) != 1:
                raise ValueError("Resume record does not resolve to one verified local warmup")
            warmup = next(iter(candidates))
            evaluations.append(inspect_evaluation(path, warmup, resume, records, archive))
        except (*DATA_ERRORS, yaml.YAMLError) as error:
            issues.append(("평가", str(path), str(checkpoint) if checkpoint else None, str(error)))
    return warmups, evaluations, issues


def completed_queue_stage(job_dir, job, stage):
    record = stage_record(job_dir, stage)
    if record.get("state") != "completed":
        return None
    if (record.get("job_id"), record.get("stage"), record.get("gpu_type"), record.get("experiment")) != (
        job["id"], stage, job["gpu_type"], job.get("experiment")
    ) or not 0 < record["attempt"] <= job["attempts"]:
        raise ValueError("Completed stage does not match this queue job")
    return record


def collect_queue_results(jobs):
    warmups, evaluations, issues = {}, [], []
    for job in jobs:
        job_dir = job["directory"] / "jobs" / job["id"]
        checkpoint = warmup = None
        if "warmup" in job["stages"]:
            try:
                pin = job_dir / "warmup.json"
                source = read_json(pin) if pin.is_file() else completed_queue_stage(job_dir, job, "warmup")
                if source:
                    checkpoint = Path(source["checkpoint"]).resolve()
                    candidate = warmups.get(checkpoint)
                    if candidate is None:
                        candidate, _ = inspect_warmup(checkpoint, None, job["gpu_type"])
                    if (candidate.game, candidate.seed, candidate.gpu) != (job["game"], job["seed"], job["gpu_type"]):
                        raise ValueError("Shared warmup does not match this job's game, seed or GPU")
                    warmup = warmups[checkpoint] = candidate
            except (*DATA_ERRORS, yaml.YAMLError) as error:
                issues.append(("warmup", str(job_dir), str(checkpoint) if checkpoint else None, str(error)))

        for stage in job["stages"]:
            if stage == "warmup":
                continue
            path = job_dir / "stages" / f"{stage}.json"
            try:
                record = completed_queue_stage(job_dir, job, stage)
                if record is None:
                    if job["status"] == "completed":
                        raise ValueError("Completed job is missing its branch completion record")
                    continue
                if warmup is None:
                    raise ValueError("Completed branch has no verified shared warmup")
                run_dir = Path(record["run_dir"]).resolve()
                if not run_dir.is_relative_to((job_dir / "runs").resolve()):
                    raise ValueError("Run directory is outside this queue job")
                path = run_dir / "shared_warmup.json"
                resume = read_json(path)
                if (Path(resume["checkpoint"]).resolve() != checkpoint
                        or Path(record["checkpoint"]).resolve() != checkpoint):
                    raise ValueError("Completed branch did not use this job's shared warmup")
                evaluations.append(inspect_evaluation(path, warmup, resume, queued_run=record))
            except (*DATA_ERRORS, yaml.YAMLError) as error:
                issues.append(("평가", str(path), str(checkpoint) if checkpoint else None, str(error)))
    return list(warmups.values()), evaluations, issues


def queue_seed_counts(jobs):
    seeds_by_group = defaultdict(lambda: defaultdict(set))
    for job in jobs:
        seeds_by_group[job["game"], job["gpu_type"]][job.get("experiment")].add(job["seed"])

    counts = defaultdict(dict)
    for (game, gpu), by_experiment in seeds_by_group.items():
        required_seeds = set()
        for experiment, seeds in by_experiment.items():
            if (experiment and experiment.endswith(FOLLOWUP_SUFFIX)
                    and experiment.removesuffix(FOLLOWUP_SUFFIX) in by_experiment):
                continue
            required_seeds.update(seeds)
        counts[game][gpu] = len(required_seeds)
    return counts


def make_sheet(book, name, headers):
    sheet = book.create_sheet(name)
    sheet.append(headers)
    sheet.freeze_panes = "A2"
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="24425A")
    return sheet


def append_row(sheet, values):
    sheet.append(values)
    for cell in sheet[sheet.max_row]:
        if type(cell.value) is float:
            cell.number_format = "0.0000"
        elif cell.data_type == "f":
            cell.data_type = "s"


def setting_name(setting):
    enabled, backbone, policy, bits, target, offset, weight, reduction = setting
    method = (f"Retrieval on (h={bits}, t={target}, offset={offset}, weight={weight}, {reduction})"
              if enabled else "Retrieval off")
    return f"{backbone}/{policy} · {method}"


def combo_verdict(scores, required, paper, tolerance):
    if not scores:
        return "조합 자료 부족"
    if len(scores) < required:
        return "권장 시드 수 미달"
    mean = fmean(scores)
    if mean >= paper:
        return "논문 이상"
    if mean >= paper - tolerance:
        return "허용 오차 이내"
    return "미충족"


PASS = {"논문 이상", "허용 오차 이내"}


def report(args, references, allocation, warmups, evaluations, issues, queue_rows=(), *,
           queued_seed_counts=None, legacy_seed_counts=None):
    book = Workbook()
    book.remove(book.active)
    overview = make_sheet(book, "HNS 요약", (
        "GPU", "보고 게임 수", "권장 시드 수 충족", "성능 충족", "Mean HNS", "Median HNS"))
    summary = make_sheet(book, "게임별 추천", (
        "GPU", "게임", "권장 시드 수", "로컬 warmup 시드 수", "평가 시드 수", "조합 시드 수",
        "조합 평균 HNS", "논문 HNS", "논문 허용 하한 HNS", "차이 (평균 − 논문)", "판정", "설정 범위", "선택 시드"))
    options = make_sheet(book, "시드 수별 조합", (
        "GPU", "게임", "시드 수", "최고 평균 HNS", "가능한 평균 최저", "설정 범위", "선택 시드"))
    detail = make_sheet(book, "조합 체크포인트", (
        "GPU", "게임", "조합 시드 수", "시드", "원점수", "HNS", "실제 run 설정",
        "평가 run ID", "평가 출처", "shared warmup 경로"))
    inventory = make_sheet(book, "warmup 목록", (
        "GPU", "게임", "시드", "저장 스텝", "평가 수", "경로 최고 HNS", "권장 조합 사용",
        "브랜치 상태", "warmup run ID", "shared warmup 경로"))
    progress = make_sheet(book, "평가 기록", (
        "GPU", "게임", "시드", "원점수", "HNS", "실제 run 설정", "평가 run ID", "평가 출처", "shared warmup 경로"))
    excluded = make_sheet(book, "확인 필요", ("구분", "파일", "shared warmup 경로", "사유"))
    queue = make_sheet(book, "큐 진행", (
        "GPU", "게임", "시드", "실험", "우선순위", "단계", "상태", "Run ID", "shared warmup 경로", "사유"))
    criteria = make_sheet(book, "기준", ("항목", "내용"))
    for row in queue_rows:
        append_row(queue, tuple(row[key] for key in (
            "GPU", "Game", "Seed", "Experiment", "Priority", "Stage", "State", "Run ID", "Warmup Path", "Error")))

    local_seeds, scores, by_path, observed = defaultdict(set), defaultdict(list), defaultdict(list), defaultdict(set)
    for warmup in warmups:
        local_seeds[warmup.gpu, warmup.game].add(warmup.seed)
        observed[warmup.game].add(warmup.gpu)
    for result in evaluations:
        warmup = result.warmup
        hns = references[warmup.game].hns(result.score)
        scores[warmup.gpu, warmup.game].append(result)
        by_path[warmup.path].append(hns)
        if args.gpu_type is None or warmup.gpu == args.gpu_type or warmup.gpu is None:
            append_row(progress, (warmup.gpu or "미확인", warmup.game, warmup.seed, result.score, hns,
                                  setting_name(result.setting), result.run_id, result.source, str(warmup.path)))

    aggregates = defaultdict(list)
    used = {}
    for game, ref in references.items():
        if allocation:
            groups = [allocation[game]]
        elif queued_seed_counts is not None:
            groups = sorted(queued_seed_counts.get(game, {}).items())
        else:
            gpus = [args.gpu_type] if args.gpu_type else sorted(observed[game] or {None}, key=lambda gpu: gpu or "")
            groups = [(gpu, legacy_seed_counts[game]) for gpu in gpus]
        for gpu, required in groups:
            if args.gpu_type and gpu != args.gpu_type:
                continue
            label = gpu or "미확인"
            candidates = {}
            lowest = {}
            for result in scores[gpu, game]:
                seed = result.warmup.seed
                lowest[seed] = min(lowest.get(seed, result.score), result.score)
                if seed not in candidates or candidates[seed].score < result.score:
                    candidates[seed] = result
            best = sorted(candidates.values(), key=lambda item: (-item.score, item.warmup.seed))
            worst = sorted(lowest.values())
            selected = best[:required]
            for count in range(1, min(max(4, required), len(best)) + 1):
                combo = best[:count]
                append_row(options, (label, game, count, fmean(ref.hns(item.score) for item in combo),
                                     fmean(ref.hns(score) for score in worst[:count]),
                                     "동일 설정" if len({item.setting for item in combo}) == 1 else "설정 혼합",
                                     ", ".join(str(item.warmup.seed) for item in combo)))
                for result in combo:
                    append_row(detail, (label, game, count, result.warmup.seed, result.score, ref.hns(result.score),
                                        setting_name(result.setting), result.run_id, result.source, str(result.warmup.path)))

            hns = [ref.hns(item.score) for item in selected]
            mean = fmean(hns) if hns else None
            paper = ref.hns(ref.paper)
            verdict = combo_verdict(hns, required, paper, args.paper_tolerance)
            passed = verdict in PASS and gpu in GPU_MODELS
            if verdict in PASS and not passed:
                verdict = "GPU 미확인 · " + verdict if gpu is None else "배정 대상 외 · " + verdict
            full_count = len(selected) == required
            aggregates[label].append((full_count, passed, mean))
            append_row(summary, (label, game, required, len(local_seeds[gpu, game]), len(best), len(hns),
                                 mean, paper, paper - args.paper_tolerance, mean - paper if hns else None, verdict,
                                 ("동일 설정" if len({item.setting for item in selected}) == 1 else "설정 혼합")
                                 if selected else None, ", ".join(str(item.warmup.seed) for item in selected) or None))
            for item in selected:
                used[item.warmup.path] = "확보" if passed else verdict
    for label, rows in aggregates.items():
        means = [mean for full_count, _, mean in rows if full_count]
        append_row(overview, (label, len(rows), len(means), sum(passed for _, passed, _ in rows),
                              fmean(means) if means else None, median(means) if means else None))

    for item in warmups:
        if args.gpu_type and item.gpu not in (args.gpu_type, None):
            continue
        hns = by_path[item.path]
        append_row(inventory, (item.gpu or "미확인", item.game, item.seed, item.step, len(hns),
                               max(hns) if hns else None, used.get(item.path), item.branches, item.run_id, str(item.path)))
    for issue in issues:
        append_row(excluded, issue)
    experiments = sorted({row["Experiment"] for row in queue_rows if row["Experiment"]})
    for row in (
        ("권장 시드 수", str(args.allocation) if allocation else (
            "GPU·게임별 등록 시드 수 · 원 실험과 함께 조회한 -followup은 평가 후보로만 포함"
            if queued_seed_counts is not None else f"{args.reference}의 Games 시트 N")),
        ("실험", ", ".join(experiments) if args.experiment else "전체"),
        ("지원 GPU", "3090 · A6000 · TITAN RTX"),
        ("과거 모델 조회 경로", str(args.saved_models) if args.saved_models else None),
        ("GPU 근거", "로컬 큐 기록, W&B GPU 메타데이터 또는 사용자가 지정한 로컬 GPU 유형"),
        ("메타데이터 미기록 시 로컬 GPU", args.local_gpu_type),
        ("warmup 확인", "config.pt와 training_state.pt의 체크포인트 구조 및 50,000스텝 목표 확인"),
        ("평가 조건", "Drama 기본값 · 모델 업데이트 100,000스텝까지 · 105,000스텝 종료 시 10에피소드"),
        ("평가 연결", "큐 작업의 완료 단계와 shared warmup 경로, run ID, 게임·시드·모드, 학습 완료 표시를 확인"),
        ("논문 기준", "Drama 논문 표 1의 DramaXS 원점수 및 Random/Human · REFERENCE_SCORES와 atari_performance.csv"),
        ("논문 하방 허용 오차 (HNS)", args.paper_tolerance),
        ("HNS", "(점수 − Random) / (Human − Random)"),
        ("조합 점수", "시드별 최고 HNS를 구한 뒤 상위 시드를 선택 · 시드마다 실제 평가 설정이 다를 수 있음"),
        ("Mean·Median HNS", "권장 수를 채운 게임의 조합 평균 HNS를 게임당 하나씩 집계"),
        ("아카이브 점수", str(args.runs_csv) if args.saved_models else None),
        ("W&B 로컬 로그", str(args.wandb_dir) if args.saved_models else None),
        ("W&B 프로젝트", args.wandb_project if args.saved_models else None),
    ):
        append_row(criteria, row)

    for sheet in book:
        sheet.auto_filter.ref = sheet.dimensions
        for column in sheet.columns:
            width = max(len(str(cell.value or "")) for cell in column)
            sheet.column_dimensions[get_column_letter(column[0].column)].width = min(100, max(14, width + 4))
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-type", type=gpu_type, help="Report only this GPU (plus unidentified inventory)")
    parser.add_argument("--experiment", type=experiment_name, help="Report a queued experiment and its NAME-followup jobs")
    parser.add_argument("--allocation", type=Path, help="XLSX with the 게임 배정 sheet and all 26 assigned games")
    parser.add_argument("--reference", type=Path, default=RESULTS / "main_performance_seeds.xlsx",
                        help="Read legacy seed counts from the Games sheet when no allocation is supplied")
    parser.add_argument("--saved-models", type=Path, help="Include legacy shared warmups from this directory")
    parser.add_argument("--queue-dir", type=Path, action="append", help="Tracked queue to include. Repeat to merge hosts.")
    parser.add_argument("--wandb-dir", type=Path, default=ROOT / "wandb")
    parser.add_argument("--wandb-project", help="Optionally fetch missing W&B records from ENTITY/PROJECT")
    parser.add_argument("--runs-csv", type=Path, default=RESULTS / "drama_wandb_runs.csv")
    parser.add_argument("--local-gpu-type", type=gpu_type, help="GPU for legacy warmups without metadata")
    parser.add_argument("--paper-tolerance", type=float, default=0.05,
                        help="Allowed HNS shortfall from the DramaXS paper score (default: %(default)s)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    directories = [path.expanduser().resolve() for path in args.queue_dir or [queue_directory()]]
    suffix = "".join(f"_{item}" for item in (args.experiment, (args.gpu_type or "").lower()) if item)
    output = args.output or RESULTS / f"shared_warmup_selection{suffix}_check.xlsx"
    if (output.suffix.lower() != ".xlsx" or output.resolve() in {
        path.resolve() for path in (args.reference, args.allocation, RESULTS / "drama_results.xlsx") if path
    }):
        parser.error("Choose a separate .xlsx output path")
    if not isfinite(args.paper_tolerance) or args.paper_tolerance < 0:
        parser.error("--paper-tolerance must be finite and nonnegative")
    has_queue = any((path / "queue.sqlite3").is_file() for path in directories)
    if args.experiment and args.saved_models:
        parser.error("Choose a queued experiment or include legacy saved models")
    if not has_queue and args.saved_models is None:
        if args.experiment or args.queue_dir:
            parser.error(f"Queue database not found in {', '.join(map(str, directories))}")
        args.saved_models = ROOT / "saved_models"
    if args.saved_models and not args.saved_models.is_dir():
        parser.error(f"Model directory does not exist: {args.saved_models}")
    if args.wandb_project and len(args.wandb_project.split("/")) != 2:
        parser.error("--wandb-project expects ENTITY/PROJECT")
    try:
        references = load_references()
        allocation = load_allocation(args.allocation, references)
        from results.queue_report import collect as collect_queue

        experiments = set()
        if args.experiment:
            experiments.add(args.experiment)
            if not args.experiment.endswith(FOLLOWUP_SUFFIX):
                experiments.add(args.experiment + FOLLOWUP_SUFFIX)
        jobs = {}
        for directory in directories:
            for job in read_jobs(directory):
                if args.gpu_type and args.gpu_type != job["gpu_type"]:
                    continue
                if experiments and job.get("experiment") not in experiments:
                    continue
                if job["id"] not in jobs or jobs[job["id"]]["attempts"] < job["attempts"]:
                    jobs[job["id"]] = dict(job, directory=directory)
        if args.experiment and not jobs:
            parser.error(f"No queue jobs match experiment {args.experiment!r}")
        warmups, evaluations, issues = collect_queue_results(jobs.values())
        queued_seed_counts = None
        legacy_seed_counts = None
        if args.saved_models:
            if not allocation:
                legacy_seed_counts = load_legacy_seed_counts(args.reference)
            records = RunRecords(args.wandb_dir, args.wandb_project)
            archived = load_run_scores(args.runs_csv)
            legacy = collect(args.saved_models, records, archived, args.local_gpu_type)
            warmups = list(dict.fromkeys([*warmups, *legacy[0]]))
            evaluations = list(dict.fromkeys([*evaluations, *legacy[1]]))
            issues.extend(legacy[2])
        else:
            queued_seed_counts = queue_seed_counts(jobs.values())
        queue_rows = collect_queue(jobs.values(), offline=True, entity="", project="")
        book = report(args, references, allocation, warmups, evaluations, issues, queue_rows,
                      queued_seed_counts=queued_seed_counts, legacy_seed_counts=legacy_seed_counts)
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, suffix=".xlsx", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            book.save(temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    except (*DATA_ERRORS, sqlite3.Error, yaml.YAMLError) as error:
        parser.exit(1, f"Cannot create Drama warmup workbook: {error}\n")
    print(f"{len(warmups)} local warmups, {len(evaluations)} linked evaluations, {len(issues)} items to check")
    print(f"Excel: {output}")


if __name__ == "__main__":
    main()
