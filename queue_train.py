"""Durable training queues with one worker per physical GPU."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
import fcntl
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import uuid


ROOT = Path(__file__).resolve().parent
QUEUE_DIR = ROOT / "training_queue"
GPU_MODELS = ("A6000", "3090", "TITAN_RTX")
SCREENING_TARGET = 5
SCREENING_TOLERANCE = 0.05
WARMUP_STAGES = ("warmup", "retrieval", "baseline")


def gpu_type(value):
    value = re.sub(r"[^A-Z0-9]", "", value.upper()).removeprefix("NVIDIA")
    for model, aliases in {
        "A6000": ("A6000", "RTXA6000"),
        "3090": ("3090", "RTX3090", "GEFORCERTX3090"),
        "TITAN_RTX": ("TITAN", "TITANRTX"),
    }.items():
        if value in aliases:
            return model
    raise ValueError("GPU model must be 3090, A6000, or TITAN RTX")


def experiment_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError("Invalid experiment name")
    return value


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, default=str)


def fingerprint(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def warmup_key(model, config, *, hash_bits=None):
    config = deepcopy(config)
    config.pop("n", None)
    config.pop("Wandb", None)
    if config["Evaluate"]["DuringTraining"] is not True:
        config.pop("Evaluate")
    for model_settings in config["Models"].values():
        # The trainer adds parameter counts after constructing the models.
        for key in tuple(model_settings):
            if key.endswith("ParamNum"):
                del model_settings[key]
        if "dtype" in model_settings:
            model_settings["dtype"] = str(model_settings["dtype"]).removeprefix("torch.")
    retrieval = config["JointTrainAgent"]["Retrieval"]
    for key in ("enable", "save_warmup", "target", "anchor_weight", "anchor_weight_r",
                "batch_size_reduction", "hash_method"):
        retrieval.pop(key, None)
    if hash_bits is not None:
        retrieval["hash_bits"] = hash_bits
    return fingerprint({"version": 1, "gpu_type": model, "config": config})


def planned_stages(config):
    retrieval = config["JointTrainAgent"]["Retrieval"]
    mode = retrieval["enable"]
    if mode == "Both":
        return list(WARMUP_STAGES)
    branch = "retrieval" if mode else "baseline"
    return ["warmup", branch] if retrieval["save_warmup"] else [branch]


def write_atomic(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    write_atomic(path, json_text(value) + "\n")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


@contextmanager
def lock(path, *, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield stream


def queue_directory():
    return Path(os.environ.get("DRAMA_QUEUE_DIR", str(QUEUE_DIR))).expanduser().resolve()


def retry_command(directory, job_id):
    command = ["python", "queue_train.py"]
    if directory != queue_directory():
        command.extend(["--queue-dir", str(directory)])
    return shlex.join([*command, "retry", job_id])


def stop_grace_seconds():
    seconds = float(os.environ.get("DRAMA_QUEUE_STOP_GRACE", "120"))
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("DRAMA_QUEUE_STOP_GRACE must be a finite, nonnegative number of seconds")
    return seconds


def stage_record(job_dir, stage):
    path = job_dir / "stages" / f"{stage}.json"
    record = read_json(path)
    if record and record["state"] == "running" and record.get("run_dir"):
        local = read_json(Path(record["run_dir"]) / "queue_run.json")
        if local and all(local.get(key) == record[key] for key in ("job_id", "stage", "attempt", "run_id")):
            return local
    return record or {}


def report_stage_record(job_dir, stage):
    """Training and recovery always use stage_record. Only reports consult the NAS."""
    local = stage_record(job_dir, stage)
    if (stage not in ("baseline", "retrieval") or local.get("state") != "completed"
            or local.get("gpu_type") != "A6000" or socket.gethostname().split(".")[0].upper() != "A6000"
            or job_dir.parent != QUEUE_DIR / "jobs"):
        return local
    run = Path(local.get("run_dir") or ".")
    if not run.is_relative_to(job_dir / "runs") or ".." in run.parts:
        return local
    weight = run / "ckpt/world_model.pth"
    archive = Path("/mnt/nas_storage/choemj/A6000/Drama")
    if not weight.is_symlink() or weight.readlink() != archive / weight.relative_to(ROOT):
        return local
    record = read_json(archive / run.relative_to(ROOT) / "queue_run.json")
    if record is None:
        return local
    if any(record.get(k) != local.get(k) for k in ("job_id", "stage", "run_id", "attempt", "gpu_type", "state", "next_step")):
        raise ValueError(f"NAS result does not match the completed stage: {run}")
    return record


def checkpoint_available(path):
    path = Path(path)
    try:
        files = [(path / name).stat() for name in ("config.pt", "training_state.pt")]
        return all(stat.S_ISREG(info.st_mode) and info.st_size > 0 for info in files)
    except FileNotFoundError:
        return False


def read_jobs(directory):
    database = directory / "queue.sqlite3"
    if not database.is_file():
        return []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        return [job_row(row) for row in db.execute("SELECT * FROM jobs ORDER BY priority DESC, seq")]


def job_row(row):
    job = json.loads(row["payload"])
    return {**job, **{key: row[key] for key in ("id", "status", "priority", "attempts", "error", "created")},
            "worker": json.loads(row["worker"]) if row["worker"] else None}


class TrainingQueue:
    def __init__(self, directory, *, preview=False):
        self.directory = directory.resolve()
        self.database = self.directory / "queue.sqlite3"
        self.preview = preview
        if not preview:
            self.directory.mkdir(parents=True, exist_ok=True)
            with self.connect() as db:
                self.create_schema(db)

    @staticmethod
    def create_schema(db):
        db.execute("""CREATE TABLE IF NOT EXISTS jobs(
            seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, gpu_type TEXT NOT NULL,
            priority INTEGER NOT NULL, status TEXT NOT NULL, fingerprint TEXT NOT NULL,
            payload TEXT NOT NULL, worker TEXT, attempts INTEGER NOT NULL DEFAULT 0,
            error TEXT, created REAL NOT NULL)""")
        db.execute("CREATE INDEX IF NOT EXISTS job_claim ON jobs(gpu_type, status, priority DESC, seq)")
        db.execute("CREATE INDEX IF NOT EXISTS job_fingerprint ON jobs(fingerprint)")
        db.execute("CREATE TABLE IF NOT EXISTS experiments(name TEXT PRIMARY KEY, fingerprints TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS migrations(id TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS seed_reservations(seed INTEGER PRIMARY KEY)")
        db.execute("""CREATE TABLE IF NOT EXISTS game_seeds(
            game TEXT NOT NULL, seed INTEGER NOT NULL, gpu_type TEXT NOT NULL, PRIMARY KEY(game, seed))""")
        db.execute("""CREATE TABLE IF NOT EXISTS events(
            seq INTEGER PRIMARY KEY, job_id TEXT NOT NULL, event TEXT NOT NULL, details TEXT, time REAL NOT NULL)""")

        db.execute("""CREATE TABLE IF NOT EXISTS screening(
            gpu_type TEXT NOT NULL, game TEXT NOT NULL, config TEXT NOT NULL, priority INTEGER NOT NULL,
            reference TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'screening', PRIMARY KEY(gpu_type,game))""")
        db.execute("""CREATE TABLE IF NOT EXISTS screening_seeds(
            gpu_type TEXT NOT NULL, game TEXT NOT NULL, seed INTEGER NOT NULL, job_id TEXT NOT NULL UNIQUE,
            decision TEXT NOT NULL DEFAULT 'candidate', score REAL, source TEXT, PRIMARY KEY(gpu_type,game,seed))""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(":memory:" if self.preview else self.database, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            if self.preview and self.database.is_file():
                with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=30)) as source:
                    source.backup(db)
            db.execute("BEGIN IMMEDIATE")
            if self.preview:
                self.create_schema(db)
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def event(db, job_id, name, details=None):
        db.execute("INSERT INTO events(job_id, event, details, time) VALUES(?,?,?,?)",
                   (job_id, name, json_text(details), time.time()))

    @staticmethod
    def seed_candidates(model, count, db=None, *, reserved=()):
        start = (GPU_MODELS.index(model) + 1) * 1_000_000
        used = set(reserved)
        if db is not None:
            used.update(row[0] for row in db.execute(
                "SELECT seed FROM seed_reservations WHERE seed BETWEEN ? AND ? "
                "UNION SELECT seed FROM game_seeds WHERE seed BETWEEN ? AND ?",
                (start, start + 999_999, start, start + 999_999)))
        seeds = list(islice((seed for seed in range(start, start + 1_000_000) if seed not in used), count))
        if len(seeds) != count:
            raise ValueError(f"Seed range exhausted for {model}")
        return seeds

    def enqueue(self, build, *, experiment=None, migrations=None, allocate=None, reserved_seeds=()):
        with self.connect() as db:
            seeds = self.seed_candidates(*allocate, db, reserved=reserved_seeds) if allocate else None
            specs = build(seeds)
            return self.insert_jobs(db, specs, experiment=experiment, migrations=migrations, seeds=seeds)

    def insert_jobs(self, db, specs, *, experiment=None, migrations=None, seeds=None):
        """Insert jobs within the caller's transaction, including any seed reservations."""
        fingerprints = [fingerprint({key: value for key, value in spec.items() if key != "priority"})
                        for spec in specs]
        if experiment:
            for model in {spec["gpu_type"] for spec in specs}:
                scope = json_text([experiment, model])
                membership = json_text(sorted({key for spec, key in zip(specs, fingerprints)
                                              if spec["gpu_type"] == model}))
                row = db.execute("SELECT fingerprints FROM experiments WHERE name=?", (scope,)).fetchone()
                if row and row[0] != membership:
                    raise ValueError(f"{experiment!r} already identifies a different set of {model} jobs")
                db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)", (scope, membership))
        if seeds is not None:
            db.executemany("INSERT INTO seed_reservations VALUES (?)", ((seed,) for seed in seeds))
        added = []
        for index, (spec, signature) in enumerate(zip(specs, fingerprints)):
            if migrations and not db.execute("INSERT OR IGNORE INTO migrations VALUES (?)",
                                             (migrations[index],)).rowcount:
                continue
            existing = "SELECT 1 FROM jobs WHERE fingerprint=?"
            if not experiment:
                existing += " AND status IN ('pending','running')"
            if db.execute(existing, (signature,)).fetchone():
                continue
            game, seed, model = (spec[key] for key in ("game", "seed", "gpu_type"))
            owner = db.execute("SELECT gpu_type FROM game_seeds WHERE game=? AND seed=?", (game, seed)).fetchone()
            if owner and owner[0] != model:
                raise ValueError(f"{game}/{seed} is already assigned to {owner[0]}")
            db.execute("INSERT OR IGNORE INTO game_seeds VALUES (?,?,?)", (game, seed, model))
            job_id = uuid.uuid4().hex
            db.execute("""INSERT INTO jobs(id,gpu_type,priority,status,fingerprint,payload,created)
                          VALUES(?,?,?,'pending',?,?,?)""",
                       (job_id, model, spec["priority"], signature, json_text(spec), time.time()))
            self.event(db, job_id, "enqueued")
            added.append({**spec, "id": job_id})
        return added

    def job_dir(self, job_id):
        return self.directory / "jobs" / job_id

    def catalog(self, key):
        return self.directory / "warmups" / f"{key}.json"

    def lease(self, job_id):
        return self.job_dir(job_id) / "lease"

    def get(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown job {job_id}")
            return job_row(row)

    def claim(self, device):
        model = device["gpu_type"]
        lease = None
        try:
            with self.connect() as db:
                keys = set()
                for row in db.execute("SELECT id, payload FROM jobs WHERE status='running' AND gpu_type=?", (model,)):
                    try:
                        with lock(self.lease(row["id"]), blocking=False):
                            self.set_status(db, row["id"], "pending", "Worker ended before reporting completion")
                    except BlockingIOError:
                        key = json.loads(row["payload"]).get("warmup_key")
                        if key:
                            keys.add(key)
                for row in db.execute(
                    "SELECT * FROM jobs WHERE gpu_type=? AND status='pending' ORDER BY priority DESC, seq", (model,)
                ):
                    job = job_row(row)
                    key = job.get("warmup_key")
                    if key in keys:
                        cached = read_json(self.catalog(key))
                        if not cached or not checkpoint_available(cached["checkpoint"]):
                            continue
                    self.job_dir(job["id"]).mkdir(parents=True, exist_ok=True)
                    candidate = self.lease(job["id"]).open("a")
                    try:
                        fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        candidate.close()
                        continue
                    lease = candidate
                    db.execute("""UPDATE jobs SET status='running', worker=?, attempts=attempts+1, error=NULL
                                  WHERE id=?""", (json_text(device), job["id"]))
                    self.event(db, job["id"], "started", device)
                    job.update(status="running", worker=device, attempts=job["attempts"] + 1)
                    return job, lease
        except BaseException:
            if lease is not None:
                lease.close()
            raise
        return None, None

    def set_status(self, db, job_id, status, error=None):
        db.execute("UPDATE jobs SET status=?, worker=NULL, error=? WHERE id=?", (status, error, job_id))
        self.event(db, job_id, status, error)

    def finish(self, job_id, status, error=None):
        with self.connect() as db:
            if db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()[0] == "running":
                self.set_status(db, job_id, status, error)
                if status == "failed":
                    print(f"Retry with {retry_command(self.directory, job_id)}", flush=True)
                elif status == "completed":
                    group = db.execute("SELECT gpu_type,game FROM screening_seeds "
                                       "WHERE job_id=? AND decision='candidate'", (job_id,)).fetchone()
                    if group:
                        from queue_five_seeds import decide

                        decide(self, db, group["gpu_type"], group["game"])

    def retry(self, job_id):
        with self.connect() as db:
            if db.execute("SELECT 1 FROM jobs WHERE id=? AND status='failed'", (job_id,)).fetchone() is None:
                raise ValueError(f"No failed job with ID {job_id}")
            self.set_status(db, job_id, "pending")

    def reprioritize(self, job_id, priority):
        with self.connect() as db:
            if not db.execute("UPDATE jobs SET priority=? WHERE id=? AND status='pending'",
                              (priority, job_id)).rowcount:
                raise ValueError(f"No pending job with ID {job_id}")
            self.event(db, job_id, "priority", priority)


def detect_device(index):
    if not re.fullmatch(r"0|[1-9][0-9]*", index):
        raise ValueError("Supply one numeric GPU index")
    model, gpu_uuid = (part.strip() for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader", "-i", index], text=True).strip().split(","))
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", gpu_uuid):
        raise ValueError(f"Cannot identify physical GPU {index}")
    return {"index": index, "gpu_type": gpu_type(model), "uuid": gpu_uuid, "host": socket.gethostname()}


def gpu_busy(device):
    info = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
                                    "-i", device["uuid"]], text=True)
    return any(line.strip().isdigit() for line in info.splitlines())


def worker_key(device):
    return hashlib.sha256(f"{device['host']}:{device['uuid']}".encode()).hexdigest()[:24]


def gpu_lock_path(device):
    # Match the sibling STORM-1 worker's lock, including its UUID-derived name.
    storm = ROOT.parent / "STORM-1"
    directory = storm / "training_queue" if (storm / "queue_train.py").is_file() else queue_directory()
    directory = Path(os.environ.get("DRAMA_GPU_LOCK_DIR", str(directory))).expanduser()
    return directory / f"worker_{worker_key(device)}.lock"


class WorkerControl:
    """Serialize stop requests with job claims and trainer launches on one GPU."""

    def __init__(self, directory, device):
        self.gpu_lock = gpu_lock_path(device)
        control = directory / "workers" / worker_key(device)
        self.launch_lock = control / "launch.lock"
        self.active_lock = control / "active.lock"
        self.stop_file = control / "stop"

    @contextmanager
    def worker(self):
        with ExitStack() as active:
            with lock(self.launch_lock):
                guard = active.enter_context(lock(self.gpu_lock, blocking=False))
                active.enter_context(lock(self.active_lock, blocking=False))
                self.stop_file.unlink(missing_ok=True)
            yield guard

    @contextmanager
    def allow_start(self):
        with lock(self.launch_lock):
            yield not self.stop_file.exists()

    def request_stop(self):
        with lock(self.launch_lock):
            try:
                with lock(self.active_lock, blocking=False):
                    pass
            except BlockingIOError:
                self.stop_file.touch()
                return
            raise ValueError("No active Drama queue worker with stop support on this GPU")


def run_worker(directory, index, *, once=False, max_jobs=0):
    grace = stop_grace_seconds()
    device = detect_device(index)
    queue = TrainingQueue(directory)
    control = WorkerControl(queue.directory, device)
    processed = 0
    with control.worker() as guard:
        print(f"GPU {index} ({device['gpu_type']}), queue {queue.database}", flush=True)
        interrupted_by = None

        def stop(signum, _frame):
            nonlocal interrupted_by
            if interrupted_by is None:
                interrupted_by = signum

        signals = (signal.SIGINT, signal.SIGTERM)
        handlers = {sig: signal.signal(sig, stop) for sig in signals}
        try:
            while interrupted_by is None and not control.stop_file.exists():
                busy = gpu_busy(device)
                with control.allow_start() as allowed:
                    if interrupted_by is not None or not allowed:
                        break
                    job, lease = (None, None) if busy else queue.claim(device)
                if job is None:
                    if interrupted_by is not None:
                        break
                    if once:
                        return 0
                    time.sleep(5)
                    continue
                with lease:
                    if interrupted_by is not None:
                        queue.finish(job["id"], "pending")
                        break
                    code = run_claimed(queue, job, guard, lease, once, grace, lambda: interrupted_by is not None)
                if interrupted_by is not None:
                    break
                processed += 1
                if once or (max_jobs and processed >= max_jobs):
                    return code
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    if interrupted_by is None:
        print(f"GPU {index}: stopped taking queue jobs", flush=True)
        return 0
    return 128 + interrupted_by


def run_claimed(queue, job, guard, lease, once, grace, stopping):
    device = job["worker"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": device["uuid"]}
    fds = (guard.fileno(), lease.fileno())
    command = [sys.executable, "-u", str(ROOT / "queue_job.py"), str(queue.directory), job["id"],
               ",".join(map(str, fds)), "--stop-support"]
    if once:
        command.append("--once")
    try:
        child = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True, pass_fds=fds)
    except OSError as error:
        queue.finish(job["id"], "pending" if stopping() else "failed", str(error))
        return 1
    deadline = None
    while child.poll() is None:
        if stopping() and deadline is None:
            child.send_signal(signal.SIGTERM)
            deadline = time.monotonic() + grace + 10
        if deadline is not None and time.monotonic() >= deadline:
            # The trainer holds the lease if it survived a forced runner shutdown.
            child.kill()
            child.wait()
            return 143
        time.sleep(0.2)
    code = child.returncode
    if code >= 0:
        queue.finish(job["id"], "pending" if stopping() or code == 143 else "failed",
                     f"Runner exited before updating its status (exit {code})")
    return code if code >= 0 else 128 - code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-dir", type=Path, default=queue_directory())
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("gpu")
    limits = worker.add_mutually_exclusive_group()
    limits.add_argument("--once", action="store_true", help="Run at most one unfinished training branch")
    limits.add_argument("--max-jobs", type=int, default=0)
    status = commands.add_parser("status")
    status.add_argument("--gpu-type", type=gpu_type)
    status.add_argument("--all", action="store_true")
    status.add_argument("--experiment", type=experiment_name)
    commands.add_parser("retry").add_argument("job_id")
    priority = commands.add_parser("priority")
    priority.add_argument("job_id")
    priority.add_argument("value", type=int)
    migrate = commands.add_parser("migrate")
    migrate.add_argument("--gpu-type", type=gpu_type, required=True)
    migrate.add_argument("--file", type=Path)
    migrate.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            for job in read_jobs(args.queue_dir.resolve()):
                if (args.gpu_type and args.gpu_type != job["gpu_type"]
                        or args.experiment and args.experiment != job.get("experiment")
                        or not args.all and job["status"] == "completed"):
                    continue
                stages = ", ".join(f"{stage}={record['state']}" for stage in job["stages"]
                                   if (record := stage_record(args.queue_dir / "jobs" / job["id"], stage)))
                print(job["id"], job["gpu_type"], job["priority"], job["status"], job["game"], job["seed"],
                      job.get("experiment") or "", stages, job["error"] or "")
        elif args.command == "worker":
            if args.max_jobs < 0:
                parser.error("--max-jobs must be nonnegative")
            try:
                return run_worker(args.queue_dir, args.gpu, once=args.once, max_jobs=args.max_jobs)
            except BlockingIOError:
                parser.exit(1, f"Drama queue: GPU {args.gpu} already has a worker\n")
        elif args.command == "migrate":
            from enqueue_train import migrate_legacy

            migrate_legacy(args.queue_dir, args.gpu_type, args.file, args.dry_run)
        elif args.command == "priority":
            TrainingQueue(args.queue_dir).reprioritize(args.job_id, args.value)
        else:
            TrainingQueue(args.queue_dir).retry(args.job_id)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Drama queue: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
