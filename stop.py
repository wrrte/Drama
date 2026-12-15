"""Let a Drama GPU finish its current training stage, then stop its queue worker."""

import argparse
from pathlib import Path
import re
import subprocess
import sys

from queue_train import WorkerControl, detect_device, queue_directory


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    argv = [arg[2:] if re.fullmatch(r"--[0-9]+", arg) else arg for arg in argv]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", metavar="GPU", help="physical GPU index, e.g. 3 or --3")
    parser.add_argument("--queue-dir", type=Path, default=queue_directory())
    args = parser.parse_args(argv)
    try:
        device = detect_device(args.gpu)
        WorkerControl(args.queue_dir.expanduser().resolve(), device).request_stop()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Stop request failed: {error}\n")
    print(f"GPU {args.gpu}: stop requested. The worker will exit after the current training stage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
