# Drama: Mamba-Enabled Model-Based Reinforcement Learning Is Sample and Parameter Efficient

This repository provides an implementation of [Drama](https://openreview.net/forum?id=7XIkRgYjK3&nesting=2&sort=date-desc): a Mamba/Mamba2 powered model based reinforcement learning agent.

If you find Drama useful, please reference in your paper:
```
@inproceedings{
    wang2025drama,
    title={Drama: Mamba-Enabled Model-Based Reinforcement Learning Is Sample and Parameter Efficient},
    author={Wenlong Wang and Ivana dusparic and Yucheng Shi and Ke Zhang and Vinny Cahill},
    booktitle={The Thirteenth International Conference on Learning Representations},
    year={2025},
    url={https://openreview.net/forum?id=7XIkRgYjK3}
}
```


## Training and Evaluating Instructions
### Requirements

- **Python**: 3.12
- **Operating System**: Ubuntu 22.04 recommended (for Windows, use Docker)

### Setup Instructions

1. Create and activate a Conda environment:
```
conda create --name drama python=3.12
conda activate drama
```
2. Note that because `mamba-ssm` in _requirements.txt_ requires `pytorch`, so one should install `pytorch` before _requirements.txt_.
```
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

3. Install `mamba-ssm` manually:
```
# Install build tools for mamba-ssm
pip install ninja packaging "setuptools>=70.0.0,<76.0.0"

# This is required BEFORE mamba-ssm
pip install causal-conv1d>=1.4.0 --no-build-isolation

# Use --no-build-isolation to avoid torch version conflicts
pip install mamba-ssm==2.2.6.post3 --no-build-isolation
```

4. Now install the rest of the requirements:
```
pip install -r requirements.txt
```
### Docker Instructions
---

1. Build the Docker image
```
docker build -f Dockerfile -t drama .
```
2. Run the container with GPU support
```
docker run --gpus all -it --rm drama
```
_Note: Running via Docker may result in slower performance. Please refer [here](https://forums.docker.com/t/docker-extremely-slow-on-linux-and-windows/129752), it is recommended to reproduce the result in ubuntu OS._

### Training Instructions
---
Train with the default hyperparameters (the configuration files can be found in `config_files/train.yaml`)
```
python train.py
```
If one wants to change the hyperparmeter there are two ways:

1. Edit the configuration file `config_files/train.yaml`.
2. Run the `train.py` with parameters that corresponding to `config_files/train.yaml`. e.g.,`python train.py --Models.WorldModel.Backbone Mamba`.

### Important parameters:
Drama supports three different dynamic models: _Transformer_, _Mamba_ and _Mamba-2_. It supports two type of behaviour models: _Actor-critic_ and _PPO_.

### GPU training queue

Activate the `drama` environment and run the commands from the Drama directory. GPU pools are
`3090`, `A6000`, and `TITAN_RTX` (`titan` also works). TITAN RTX jobs disable Drama's
BF16 autocast and use the configured model dtypes. The default dtypes are FP32.

```bash
python enqueue_train.py --gpu-type 3090 --experiment pong-retrieval --games Pong --new-seeds 3 --priority 10
python enqueue_train.py --gpu-type A6000 --experiment pong-retrieval --games Pong --new-seeds 3 --priority 10
python enqueue_train.py --gpu-type titan --experiment pong-retrieval --games Pong --new-seeds 3 --priority 10
bash queue_train.sh 0
python queue_status.py
python queue_status.py --all --gpu-type A6000
python results/classify_wandb_runs.py --experiment pong-retrieval --offline --excel
python check_shared_warmup_results.py --experiment pong-retrieval --gpu-type titan
```

- Start one worker per physical GPU. Existing `N_train.sh` wrappers start the worker for GPU N.
  `--once` runs at most one unfinished training branch and `--max-jobs N` bounds the number of jobs.
  On a host with a sibling STORM-1 checkout, its workers and Drama workers use the same per-GPU lock.
- Higher numeric priority starts first within each GPU pool. Equal priorities follow enqueue order.
  Use `python queue_train.py priority JOB_ID VALUE` to reorder a waiting job and
  `python queue_train.py retry JOB_ID` after a failure.
- `queue_status.py` shows running and pending jobs for the GPU models on the current host.
  Use `--all` to include completed and failed jobs, and repeat `--gpu-type` to select multiple pools.
- With no game or seed arguments, `enqueue_train.py` uses the enabled entries in
  `config_files/game_seeds/type_<GPU>.json`. Set `enabled: false` to exclude a pair from this
  default selection. You can still request it explicitly on its assigned GPU model.
- Use `--seeds`, `--game-seeds '{"Pong":[123,124]}'`, or `--new-seeds` to select seeds.
  Use `--set JointTrainAgent.Retrieval.target 32` for a training override and `--dry-run`
  to preview the effective config. A named experiment fixes the submitted job set for each pool.
- With the default `Both` setting, the worker collects or reuses a compatible warmup and
  runs Retrieval O then X. Use `--resume-from PATH` with a single game and seed for an existing
  compatible Drama warmup.
- From another terminal, run `python stop.py --3` to stop the GPU 3 worker after its current
  warmup, retrieval, or baseline stage finishes. An idle worker exits without claiming a job.
  Unfinished stages remain available to workers in the same GPU pool. For a custom queue, use the
  worker's `DRAMA_QUEUE_DIR` or `python stop.py --3 --queue-dir PATH`.
- `Ctrl-C` or `SIGTERM` gives the active trainer up to 120 seconds to reach an episode boundary
  and save its full training state. Set `DRAMA_QUEUE_STOP_GRACE` to change the timeout. The job
  returns to the GPU model's queue, where the next worker skips completed stages and loads the
  latest published checkpoint for the unfinished stage. With no such checkpoint, it uses the
  shared warmup when available or starts the stage from scratch. The Atari environment resets
  on resume.
- Queue reports are written to `results/experiments/NAME/`. The Excel file includes stage status,
  W&B run links, and per-seed O/X and HNS comparisons grouped by settings. The warmup checker uses
  completed stages recorded in SQLite-backed queues and their 50k warmup and 105k evaluation data.
  Use `--experiment NAME` to include that experiment and `NAME-followup` in seed selection.
  The checker recommends five seeds per game and GPU and reports a verdict using the best
  available scores from two to five distinct seeds. Use `--allocation PATH` for GPU assignments
  or `--saved-models PATH` to include legacy runs.
- For a legacy text queue, stop its old workers, then run
  `python queue_train.py migrate --gpu-type A6000 --dry-run` and rerun without `--dry-run`
  to import it. The importer accepts `python train.py` argument lists and leaves the source file in place.

This command previews a sweep with the saved A6000 game and seed pairs.

```bash
python enqueue_train.py --gpu-type A6000 --experiment retrieval-grid \
    --warmup-offset-pairs '[[40000,-2],[50000,-3]]' \
    --hash-target-pairs '[[9,4],[10,8],[12,16]]' --dry-run
```

Each game, seed, and warmup/offset pair shares one warmup checkpoint. Each hash/target pair
adds a retrieval job, and `Retrieval.enable=Both` adds one baseline job per shared warmup.
Retrieval jobs rebuild their own hash index from the shared checkpoint. An omitted or empty
pair list uses the corresponding scalar settings from the config. Use `-1` or `"dynamic_warmup"`
for dynamic warmup. Remove `--dry-run` to submit the jobs.

By default, SQLite and queued checkpoints live under `training_queue/` on each host.
Set `DRAMA_QUEUE_DIR` to use a different directory. To combine separate hosts in one report,
pass each accessible queue path with a separate `--queue-dir`. A shared queue directory
requires working SQLite and file locks on its filesystem and the same mount path on each host.


## Code references
We've referenced several other projects during the development of this code:
- [Mamba/Mamba-2](https://github.com/state-spaces/mamba)
- [STORM](https://github.com/weipu-zhang/STORM) 
- [DreamerV3](https://github.com/danijar/dreamerv3)
