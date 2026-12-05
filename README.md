# kaggle-pool

Multi-account Kaggle GPU (**T4 x2**, 32GB VRAM) / TPU (**v5e-8**) batch compute pool — sibling project to [`colab-pool`](https://github.com/junjiezhou1122/colab-pool).

Run local `.py` scripts, inline shell commands, or entire multi-file Python directories on Kaggle's free weekly GPU/TPU quotas without manually writing `kernel-metadata.json` or juggling accounts.

## Features

- **Zero-boilerplate submission**: Auto-generates `kernel-metadata.json`, supports single `.py`, `.ipynb`, `--sh "<cmd>"`, and **multi-file local project directories** (transparently bundles into a self-extracting `runner.py` via zip+base64).
- **Multi-account pool**: Isolates each Kaggle account via `KAGGLE_CONFIG_DIR` (`~/.config/kaggle-pool/accounts/<name>/`), automatically failing over to the next account when quota or concurrency limits hit.
- **End-to-end batch workflow**: `--wait` polls until completion, prints logs, and `-o ./out` automatically downloads `/kaggle/working` artifacts back to your machine.
- **Dataset mounting**: Attach any Kaggle dataset (`-d user/dataset-slug`, repeatable) for large datasets or weights.

## Install

Requires `kaggle` CLI 2.x (`uv tool install kaggle`).

```bash
uv tool install git+https://github.com/junjiezhou1122/kaggle-pool.git
```

## Quick Start

```bash
# 1. Import your existing ~/.kaggle/credentials.json (or kaggle.json)
kpool account import main
kpool doctor

# 2. Run a quick GPU check on dual T4 (32GB VRAM)
kpool run --sh "nvidia-smi" --gpu t4x2 --wait

# 3. Run a local script or whole project directory and auto-pull outputs
kpool run train.py --gpu t4x2 --wait -o ./results
kpool run ./my_project --entry train.py --gpu t4x2 -d user/my-dataset --wait -o ./results

# 4. Run on free TPU v5e-8
kpool run train_jax.py --accel tpuv5e8 --wait -o ./tpu-out

# 5. Monitor & retrieve outputs anytime
kpool ps
kpool status <job_id>
kpool logs <job_id>
kpool pull <job_id> -o ./out
```
