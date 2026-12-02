import argparse
import csv
import os
from pathlib import Path
import re
import sqlite3
import sys
from datetime import datetime, timezone

RUN_NAME_RE = re.compile(
    r"^(?P<backbone>[^_]+)_(?P<policy>[^_]+)_(?P<game>.+)_seed(?P<seed>\d+)_(?P<mode>O|X|Both)$",
    re.IGNORECASE,
)

MANUAL_EVAL_RETURNS = {
    "Mamba2_AC_Assault_seed6010_O": 630,
    "Mamba2_AC_Assault_seed6010_X": 336,
    "Mamba2_AC_Pong_seed2010_O": 20,
    "Mamba2_AC_Pong_seed2010_X": 20,
}


def get_config_value(config, path, default="N/A"):
    value = config
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def parse_run_name(name):
    match = RUN_NAME_RE.match(str(name))
    if not match:
        return None
    values = match.groupdict()
    values["mode"] = values["mode"].upper()
    values["seed"] = int(values["seed"])
    return values


def as_text(value):
    return "N/A" if value is None else value


def is_missing(value):
    return value is None or str(value).strip().lower() in {"", "n/a", "na", "nan", "none"}


def main(argv=None):
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from queue_train import experiment_name, gpu_type, queue_directory

    parser = argparse.ArgumentParser(description="Export Drama W&B runs or tracked queue experiments.")
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY", "choemj-kaist"))
    parser.add_argument("--project", default=os.getenv("WANDB_PROJECT", "Mamba_dreamer"))
    parser.add_argument("--output")
    parser.add_argument("--experiment", type=experiment_name)
    parser.add_argument("--list-experiments", action="store_true")
    parser.add_argument("--queue-dir", action="append", type=Path, help="Read a queue directory. Repeat to merge hosts.")
    parser.add_argument("--gpu-type", type=gpu_type)
    parser.add_argument("--job-id", action="append")
    parser.add_argument("--offline", action="store_true", help="Read tracked jobs and local training records")
    parser.add_argument("--excel", action="store_true")
    parser.add_argument("--excel-output", type=Path)
    args = parser.parse_args(argv)
    if any((args.experiment, args.list_experiments, args.queue_dir, args.gpu_type, args.job_id,
            args.offline, args.excel, args.excel_output)):
        from results.queue_report import main as report_queue

        args.queue_dir = args.queue_dir or [queue_directory()]
        try:
            return report_queue(args)
        except (OSError, ValueError, sqlite3.Error) as error:
            parser.exit(1, f"Drama result report: {error}\n")

    import wandb

    args.output = args.output or "drama_wandb_runs.csv"

    api_key_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".wandb_api_key"))
    if os.path.isfile(api_key_path):
        with open(api_key_path, encoding="utf-8") as key_file:
            api_key = key_file.read().strip()
        if api_key:
            wandb.login(key=api_key)

    path = f"{args.entity}/{args.project}"
    print(f"Reading runs from {path} ...")
    runs = wandb.Api().runs(path)
    existing_rows = {}
    if os.path.exists(args.output):
        with open(args.output, newline="", encoding="utf-8") as input_file:
            for row in csv.DictReader(input_file):
                run_id = row.get("Run ID", "")
                if run_id:
                    existing_rows[run_id] = row

    rows_by_id = existing_rows.copy()
    added_count = 0
    updated_count = 0

    for run in runs:
        if run.config.get("DramaQueue"):
            rows_by_id.pop(run.id, None)
            continue
        previous_row = existing_rows.get(run.id)
        # Running runs must be refreshed, including after they finish.
        if (
            previous_row is not None
            and previous_row.get("State", "").strip().lower() != "running"
            and run.state != "running"
        ):
            continue
        parsed = parse_run_name(run.name)
        if parsed is None:
            print(f"Skipping unrecognized run name: {run.name}")
            continue
        if parsed["mode"] == "BOTH" and run.state != "running":
            rows_by_id.pop(run.id, None)
            continue
        if run.state == "killed":
            rows_by_id.pop(run.id, None)
            continue

        config = run.config
        summary = run.summary
        eval_return = as_text(summary.get("evaluate/score", "N/A"))
        normalized_return = as_text(summary.get("evaluate/normalised_score", "N/A"))
        if is_missing(eval_return) and run.name in MANUAL_EVAL_RETURNS:
            eval_return = MANUAL_EVAL_RETURNS[run.name]
        rows_by_id[run.id] = {
            "Run Name": run.name,
            "Run ID": run.id,
            "State": run.state,
            "Backbone": parsed["backbone"],
            "Policy": parsed["policy"],
            "Game": parsed["game"],
            "Seed": parsed["seed"],
            "Retrieval": parsed["mode"],
            "Eval Return": eval_return,
            "Eval Normalized Return": normalized_return,
            "Warmup Steps": as_text(get_config_value(config, "JointTrainAgent.Retrieval.warmup_steps")),
            "Batch Size Reduction": as_text(get_config_value(config, "JointTrainAgent.Retrieval.batch_size_reduction")),
            "Hash Bits": as_text(get_config_value(config, "JointTrainAgent.Retrieval.hash_bits")),
            "Retrieval Target": as_text(get_config_value(config, "JointTrainAgent.Retrieval.target")),
            "Anchor Weight": as_text(get_config_value(config, "JointTrainAgent.Retrieval.anchor_weight")),
            "Created At": run.created_at,
        }
        if previous_row is None:
            added_count += 1
        else:
            updated_count += 1

    rows = list(rows_by_id.values())
    fieldnames = list(rows[0]) if rows else [
        "Run Name", "Run ID", "State", "Backbone", "Policy", "Game", "Seed",
        "Retrieval", "Eval Return", "Eval Normalized Return", "Warmup Steps",
        "Batch Size Reduction", "Hash Bits", "Retrieval Target", "Anchor Weight", "Created At",
    ]
    with open(args.output, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Exported {len(rows)} O/X runs to {args.output} ({added_count} new, {updated_count} updated)")


if __name__ == "__main__":
    main()
