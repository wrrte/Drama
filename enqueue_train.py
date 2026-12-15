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
SEED_DIR = DEFAULT_CONFIG.parent / "game_seeds"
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


def read_seed_selections(directory):
    selections = {}
    for path in sorted(directory.glob("type_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        model = gpu_type(data["gpu_type"])
        if path.name != f"type_{model}.json" or not isinstance(data["game_seeds"], list):
            raise ValueError(f"Invalid GPU seed selection file: {path}")
        for entry in data["game_seeds"]:
            pair = game_name(entry["game"]), seed_number(entry["seed"])
            enabled = entry.get("enabled", True)
            if type(enabled) is not bool or pair in selections:
                raise ValueError(f"Invalid or duplicate game/seed selection {pair} in {path}")
            selections[pair] = model, enabled
    return selections


def parse_game_seeds(value):
    if isinstance(value, dict) and value and all(isinstance(seeds, list) and seeds for seeds in value.values()):
        value = [[game, seed] for game, seeds in value.items() for seed in seeds]
    if not isinstance(value, list) or not value or any(
            not isinstance(pair, list) or len(pair) != 2 for pair in value):
        raise ValueError('--game-seeds expects {"Pong":[12,13]} or [["Pong",12],["Pong",13]]')
    return list(dict.fromkeys((game_name(game), seed_number(seed)) for game, seed in value))


def parse_sweep_pairs(value, option, validate_pair):
    if not isinstance(value, list) or any(not isinstance(pair, list) or len(pair) != 2 for pair in value):
        raise ValueError(f"{option} expects a JSON list of two-element pairs")
    pairs = [validate_pair(*pair) for pair in value]
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"{option} contains duplicate pairs")
    return pairs


def sweep_pairs(config, warmups, hashes):
    training = config["JointTrainAgent"]
    retrieval = training["Retrieval"]
    max_steps = training["SampleMaxSteps"]
    max_bits = 62
    if hashes and retrieval.get("use_pca", True):
        model = config["Models"]["WorldModel"]
        max_bits = min(max_bits, model["CategoricalDim"] * model["ClassDim"], retrieval.get("max_pca_samples", 10000))

    def warmup_pair(steps, offset):
        if isinstance(steps, str) and steps.strip().lower() == "dynamic_warmup":
            steps = -1
        if type(steps) is not int or not -1 <= steps < max_steps or type(offset) is not int:
            raise ValueError(f"Warmup pairs require dynamic_warmup or integer steps in [-1, {max_steps}), "
                             "and an integer anchor offset")
        return steps, offset

    def hash_pair(bits, target):
        if type(bits) is not int or not 1 <= bits <= max_bits or type(target) is not int or target < 1:
            raise ValueError(f"Hash pairs require integer hash bits in [1, {max_bits}] and a positive integer target")
        return bits, target

    warmup_pairs = parse_sweep_pairs(warmups, "--warmup-offset-pairs", warmup_pair)
    hash_pairs = parse_sweep_pairs(hashes, "--hash-target-pairs", hash_pair)
    if hash_pairs:
        hash_pair(retrieval["hash_bits"], 1)
    return warmup_pairs, hash_pairs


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


def make_spec(config, game, seed, model, priority, experiment, resume=None, *, warmup_hash_bits=None):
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
        spec["warmup_key"] = warmup_key(model, config, hash_bits=warmup_hash_bits)
    if warmup_hash_bits is not None:
        spec["warmup_hash_bits"] = warmup_hash_bits
    if resume:
        spec["resume_from"] = str(resume)
    return spec


def make_sweep_specs(config, identity, resume, warmup_pairs, hash_pairs):
    if not warmup_pairs and not hash_pairs:
        return [make_spec(config, *identity, resume)]

    retrieval = config["JointTrainAgent"]["Retrieval"]
    warmups = warmup_pairs or [(retrieval["warmup_steps"], retrieval["anchor_offset"])]
    specs = []
    for steps, offset in warmups:
        shared = deepcopy(config)
        settings = shared["JointTrainAgent"]["Retrieval"]
        settings.update(warmup_steps=steps, anchor_offset=offset, save_warmup=True)
        mode = settings["enable"]
        if type(mode) is not bool and mode != "Both":
            raise ValueError("Retrieval.enable must be True, False, or Both")
        if not hash_pairs or mode is False:
            specs.append(make_spec(shared, *identity, resume))
            continue

        baseline = None
        if mode == "Both":
            settings["enable"] = False
            baseline = make_spec(shared, *identity, resume)
            group = fingerprint({key: value for key, value in baseline.items() if key != "priority"})
            baseline["comparison_group"] = group
        collector_bits = settings["hash_bits"]
        settings["enable"] = True
        for bits, target in hash_pairs:
            settings.update(hash_bits=bits, target=target)
            spec = make_spec(shared, *identity, resume, warmup_hash_bits=collector_bits)
            if baseline is not None:
                spec["comparison_group"] = group
            specs.append(spec)
        if baseline is not None:
            specs.append(baseline)
    return specs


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
    games = parser.add_mutually_exclusive_group()
    games.add_argument("--games", nargs="+", help="Games for explicit seeds. Defaults to the GPU's saved selection.")
    games.add_argument("--game-seeds", help='Exact JSON pairs, e.g. {"Pong":[12,13]} or [["Pong",12]]')
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", nargs="+", type=int)
    seeds.add_argument("--new-seeds", type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--warmup-offset-pairs", type=json.loads, default=[],
                        help="JSON list of [warmup_steps, anchor_offset] pairs")
    parser.add_argument("--hash-target-pairs", type=json.loads, default=[],
                        help="JSON list of [hash_bits, target] pairs for retrieval")
    parser.add_argument("--set", dest="overrides", nargs=2, action="append", default=[], metavar=("KEY", "VALUE"))
    parser.add_argument("--resume-from", type=Path, help="Reuse one compatible Drama shared_warmup directory")
    parser.add_argument("--priority", type=int, default=0, help="Higher numbers run first, then FIFO")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.new_seeds is not None and not 0 < args.new_seeds <= 1_000_000:
            raise ValueError("--new-seeds must be positive and within the GPU seed range")
        if bool(args.games) != (args.seeds is not None or args.new_seeds is not None):
            raise ValueError("Use --games with --seeds or --new-seeds; --game-seeds supplies exact pairs")
        config = load_config(args.config)
        for key, _ in args.overrides:
            if key.lstrip("-") in ("BasicSettings.Env_name", "BasicSettings.Seed"):
                raise ValueError("Use the game and seed options to select each job")
        apply_overrides(config, args.overrides)
        warmups, hashes = sweep_pairs(config, args.warmup_offset_pairs, args.hash_target_pairs)
        selections = read_seed_selections(SEED_DIR)
        explicit = parse_game_seeds(json.loads(args.game_seeds)) if args.game_seeds is not None else None
        allocate = (args.gpu_type, args.new_seeds) if args.new_seeds is not None else None
        reserved = {seed for _, seed in selections} if allocate else ()
        resume = args.resume_from.expanduser().resolve() if args.resume_from else None
        if resume and len(warmups) > 1:
            raise ValueError("--resume-from requires one warmup/offset pair")

        def build(new_seeds):
            if args.games:
                pairs = list(dict.fromkeys((game_name(game), seed_number(seed)) for game in args.games
                                           for seed in args.seeds or new_seeds))
            elif explicit is not None:
                pairs = explicit
            else:
                pairs = [pair for pair, (model, enabled) in selections.items() if model == args.gpu_type and enabled]
            if not pairs:
                raise ValueError(f"No enabled game/seed pairs for {args.gpu_type} in {SEED_DIR}. "
                                 "Supply --games with seeds or --game-seeds.")
            if resume and len(pairs) != 1:
                raise ValueError("--resume-from requires exactly one game and seed")
            specs = []
            for game, seed in pairs:
                owner, _ = selections.get((game, seed), (args.gpu_type, True))
                if owner != args.gpu_type:
                    raise ValueError(f"{game}/{seed} is assigned to {owner} in {SEED_DIR}")
                identity = (game, seed, args.gpu_type, args.priority, args.experiment)
                specs.extend(make_sweep_specs(config, identity, resume, warmups, hashes))
            return specs

        if args.dry_run:
            preview = None
            if allocate:
                database = args.queue_dir.resolve() / "queue.sqlite3"
                if database.is_file():
                    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                        preview = TrainingQueue.seed_candidates(*allocate, db, reserved=reserved)
                else:
                    preview = TrainingQueue.seed_candidates(*allocate, reserved=reserved)
            jobs = build(preview)
            for job in jobs:
                print(json_text(job))
            print(f"{len(jobs)} jobs validated")
        else:
            jobs = TrainingQueue(args.queue_dir).enqueue(build, experiment=args.experiment, allocate=allocate,
                                                        reserved_seeds=reserved)
            for job in jobs:
                print(job["id"], job["gpu_type"], job["game"], job["seed"])
            print(f"Enqueued {len(jobs)} jobs")
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError, sqlite3.Error) as error:
        parser.exit(1, f"Drama enqueue: {error}\n")


if __name__ == "__main__":
    main()
