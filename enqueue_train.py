"""Enqueue Atari training jobs in a Drama GPU pool."""

import argparse
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import re
import shlex
import sqlite3

import yaml

from queue_train import (ROOT, TrainingQueue, experiment_name, fingerprint, gpu_type,
                         json_text, planned_stages, queue_directory, warmup_key)


DEFAULT_CONFIG = ROOT / "config_files" / "configure.yaml"
GAMES = """Alien Amidar Assault Asterix BankHeist BattleZone Boxing Breakout
ChopperCommand CrazyClimber DemonAttack Freeway Frostbite Gopher Hero Jamesbond
Kangaroo Krull KungFuMaster MsPacman Pong PrivateEye Qbert RoadRunner Seaquest UpNDown""".split()
GAME_NAMES = {game.lower(): game for game in GAMES}


def game_name(value):
    game = re.sub(r"^ALE/|-v5$", "", value, flags=re.IGNORECASE)
    if game.lower() not in GAME_NAMES:
        raise ValueError(f"Unknown Atari 100k game: {value}")
    return GAME_NAMES[game.lower()]


def seed_number(value):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"Seed must be an integer between 0 and 4294967295: {value!r}")
    return value


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a training configuration in {path}")
    return config


def apply_overrides(config, overrides):
    for key, raw in overrides:
        keys = key.lstrip("-").split(".")
        node = config
        for part in keys[:-1]:
            if not isinstance(node.get(part), dict):
                raise ValueError(f"Unknown configuration key: {key}")
            node = node[part]
        leaf = keys[-1]
        if leaf not in node or isinstance(node[leaf], dict):
            raise ValueError(f"Unknown scalar configuration key: {key}")
        template = node[leaf]
        if keys == ["JointTrainAgent", "Retrieval", "enable"]:
            value = {"true": True, "false": False, "both": "Both"}.get(raw.lower())
            if value is None:
                raise ValueError("Retrieval.enable must be True, False, or Both")
        elif type(template) is bool:
            booleans = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
            if raw.lower() not in booleans:
                raise ValueError(f"{key} expects a boolean")
            value = booleans[raw.lower()]
        elif keys == ["Evaluate", "DuringTraining"]:
            value = {"true": True, "false": False, "end": "End"}.get(raw.lower())
            if value is None:
                raise ValueError("Evaluate.DuringTraining must be True, False, or End")
        elif isinstance(template, list):
            value = yaml.safe_load(raw)
            if not isinstance(value, list):
                raise ValueError(f"{key} expects a list")
        else:
            value = type(template)(raw)
        node[leaf] = value


def make_spec(config, game, seed, model, priority, experiment, resume=None):
    config = deepcopy(config)
    game, seed = game_name(game), seed_number(seed)
    name = Path(config["n"])
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Run name must be relative to the job's model directory")
    basic = config["BasicSettings"]
    basic.update(Env_name=f"ALE/{game}-v5", Seed=seed)
    if basic["Device"] not in ("cuda", "cuda:0"):
        raise ValueError("Queued workers expose a single GPU as cuda:0")
    basic["Device"] = "cuda:0"
    if model == "TITAN_RTX":
        basic["Use_amp"] = False
        if any(settings.get("dtype") == "bfloat16" for settings in config["Models"].values()):
            raise ValueError("TITAN RTX requires model dtypes other than bfloat16")
    training = config["JointTrainAgent"]
    retrieval = training["Retrieval"]
    mode = retrieval["enable"]
    if type(mode) is not bool and mode != "Both":
        raise ValueError("Retrieval.enable must be True, False, or Both")
    if training["NumEnvs"] != 1:
        raise ValueError("Drama training requires JointTrainAgent.NumEnvs=1")
    stages = planned_stages(config)
    if resume and "warmup" not in stages:
        stages.insert(0, "warmup")
    warmup_steps = retrieval["warmup_steps"]
    if warmup_steps < -1 or "warmup" in stages and warmup_steps >= training["SampleMaxSteps"]:
        raise ValueError("Invalid shared warmup length for the requested training steps")
    if retrieval["batch_size_reduction"] not in ("anchors", "retrieved", "half"):
        raise ValueError("Retrieval.batch_size_reduction must be anchors, retrieved, or half")
    spec = {"game": game, "seed": seed, "gpu_type": model, "priority": priority,
            "experiment": experiment, "config": config, "stages": stages}
    if "warmup" in stages:
        spec["warmup_key"] = warmup_key(model, config)
    if resume:
        spec["resume_from"] = str(resume)
    return spec


def migrate_legacy(directory, model, source, dry_run):
    suffix = "titan" if model == "TITAN_RTX" else model
    source = source or ROOT / f"job_queue_{suffix}.txt"
    if not source.is_file():
        if model == "TITAN_RTX" and source == ROOT / "job_queue_titan.txt":
            print(f"No {source.name} to import.")
            return
        raise ValueError(f"Queue file missing: {source}")
    specs, migrations = [], []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        words = shlex.split(line, comments=True)
        if not words:
            continue
        try:
            if (len(words) < 2 or not re.fullmatch(r"python(?:3(?:\.\d+)?)?", Path(words[0]).name)
                    or Path(words[1]).name != "train.py" or len(words) % 2):
                raise ValueError("expected a python train.py command with flag/value pairs")
            config = load_config(DEFAULT_CONFIG)
            overrides = dict(zip(words[2::2], words[3::2]))
            if "--resume_from" in overrides:
                raise ValueError("enqueue a resumed run with --resume-from and its explicit game and seed")
            apply_overrides(config, overrides.items())
            basic = config["BasicSettings"]
            specs.append(make_spec(config, basic["Env_name"], basic["Seed"], model, 0, None))
            migrations.append(fingerprint([model, words]))
        except (ValueError, KeyError) as error:
            raise ValueError(f"{source}:{line_number}: {error}") from error
    if dry_run:
        for spec in specs:
            print(json_text(spec))
        print(f"{len(specs)} legacy jobs validated")
    else:
        added = TrainingQueue(directory).enqueue(lambda _: specs, migrations=migrations)
        print(f"Imported {len(added)} of {len(specs)} legacy jobs from {source}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-type", type=gpu_type, default="A6000")
    parser.add_argument("--experiment", type=experiment_name)
    parser.add_argument("--queue-dir", type=Path, default=queue_directory())
    games = parser.add_mutually_exclusive_group(required=True)
    games.add_argument("--games", nargs="+")
    games.add_argument("--game-seeds", type=json.loads, help='Game-to-seeds JSON, e.g. {"Pong":[12,13]}')
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", nargs="+", type=int)
    seeds.add_argument("--new-seeds", type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", dest="overrides", nargs=2, action="append", default=[], metavar=("KEY", "VALUE"))
    parser.add_argument("--resume-from", type=Path, help="Reuse one compatible Drama shared_warmup directory")
    parser.add_argument("--priority", type=int, default=0, help="Higher numbers run first, then FIFO")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.games and not (args.seeds or args.new_seeds):
            raise ValueError("--games needs --seeds or --new-seeds")
        if args.new_seeds is not None and not 0 < args.new_seeds <= 1_000_000:
            raise ValueError("--new-seeds must be positive and within the GPU seed range")
        if args.game_seeds is not None and (args.seeds or args.new_seeds):
            raise ValueError("--game-seeds supplies its own seeds")
        if args.game_seeds is not None and (not isinstance(args.game_seeds, dict) or not args.game_seeds
                                          or any(not isinstance(values, list) or not values
                                                 for values in args.game_seeds.values())):
            raise ValueError("--game-seeds expects a nonempty object of games with seed lists")
        config = load_config(args.config)
        for key, _ in args.overrides:
            if key.lstrip("-") in ("BasicSettings.Env_name", "BasicSettings.Seed"):
                raise ValueError("Use the game and seed options to select each job")
        apply_overrides(config, args.overrides)
        allocate = (args.gpu_type, args.new_seeds) if args.new_seeds is not None else None
        resume = args.resume_from.expanduser().resolve() if args.resume_from else None

        def build(new_seeds):
            selection = args.game_seeds or {game: args.seeds or new_seeds for game in args.games}
            pairs = dict.fromkeys((game_name(game), seed_number(seed)) for game, values in selection.items()
                                  for seed in values)
            if resume and len(pairs) != 1:
                raise ValueError("--resume-from requires exactly one game and seed")
            return [make_spec(config, game, seed, args.gpu_type, args.priority, args.experiment, resume)
                    for game, seed in pairs]

        if args.dry_run:
            preview = None
            if allocate:
                database = args.queue_dir.resolve() / "queue.sqlite3"
                if database.is_file():
                    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                        preview = TrainingQueue.seed_candidates(*allocate, db)
                else:
                    preview = TrainingQueue.seed_candidates(*allocate)
            jobs = build(preview)
            for job in jobs:
                print(json_text(job))
            print(f"{len(jobs)} jobs validated")
        else:
            jobs = TrainingQueue(args.queue_dir).enqueue(build, experiment=args.experiment, allocate=allocate)
            for job in jobs:
                print(job["id"], job["gpu_type"], job["game"], job["seed"])
            print(f"Enqueued {len(jobs)} jobs")
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError, sqlite3.Error) as error:
        parser.exit(1, f"Drama enqueue: {error}\n")


if __name__ == "__main__":
    main()
