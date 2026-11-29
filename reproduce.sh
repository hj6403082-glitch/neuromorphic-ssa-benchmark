#!/usr/bin/env bash
set -euo pipefail

# 1. Generate synthetic v2 validation (30 passes, seed 101) and test (60 passes, seed 202) splits
python sim/gen_benchmark_mot_v2.py --out_dir data/benchmark_mot_v2_val30  --n_passes 30 --seed 101 --split val
python sim/gen_benchmark_mot_v2.py --out_dir data/benchmark_mot_v2_test60 --n_passes 60 --seed 202 --split test

# 2. Generate real-ATIS background-transplant dataset (seed 777)
python sim/gen_bg_transplant.py

# 3. Train synthetic SNN v2 and fine-tune background-transplant v2
python models/train_snn_mot.py \
  --manifest data/benchmark_mot/manifest.csv \
  --out_ckpt checkpoints/snn_mot_best.pt --epochs 25 --lr 2e-3 --beta 0.85

python models/train_snn_mot.py \
  --manifest data/benchmark_mot_bg_transplant/manifest.csv \
  --init_ckpt checkpoints/snn_mot_best.pt \
  --out_ckpt checkpoints/snn_mot_bg_transplant_v2.pt --epochs 20 --lr 5e-4 --beta 0.85

# 4. Run 1000-resample bootstrap evaluation on test60 + LODR error budget
python analysis/eval_v2_bootstrap.py
python analysis/lodr_error_budget.py
