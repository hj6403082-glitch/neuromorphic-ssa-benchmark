#!/usr/bin/env bash
set -euo pipefail

# 1. Generate synthetic MOT training set + v2 validation (30 passes) & test (60 passes) splits
python sim/gen_mot_dataset.py --out_root data/benchmark_mot          --num_train 48 --num_val 12 --num_test 0  --seed 42
python sim/gen_mot_dataset.py --out_root data/benchmark_mot_v2_val30 --num_train 0  --num_val 30 --num_test 0  --seed 101
python sim/gen_mot_dataset.py --out_root data/benchmark_mot_v2_test60 --num_train 0 --num_val 0  --num_test 60 --seed 202

# 2. Train synthetic SNN v2 into checkpoints/reproduced/ (preserves committed weights)
mkdir -p checkpoints/reproduced
python models/train_snn_mot.py \
  --manifest data/benchmark_mot/manifest.csv \
  --out_ckpt checkpoints/reproduced/snn_mot_best.pt --epochs 25 --lr 2e-3 --beta 0.85

# 3. Run 1000-resample bootstrap evaluation on test60 + LODR error budget
python analysis/eval_v2_bootstrap.py
python analysis/lodr_error_budget.py

# 3b. Generate & evaluate v3 realistic-statistics benchmark (keeps v2 untouched)
python sim/gen_mot_dataset_v3.py --out_root data/benchmark_mot_v3_test60 --num_test 60 --seed 303
python sim/gen_mot_dataset_v3.py --out_root data/benchmark_mot_v3_val30 --num_val 30 --num_test 0 --seed 302
python analysis/eval_v3_retune_and_ci.py

# 4. Real-sky EBSSA ATIS evaluation & background-transplant ablation (requires EBSSA H5)
if [ -f "data/ebssa/labelled_ebssa.h5" ]; then
  python sim/gen_bg_transplant.py
  python models/train_snn_mot.py \
    --manifest data/benchmark_mot_bg_transplant/manifest.csv \
    --init_ckpt checkpoints/snn_mot_best.pt \
    --out_ckpt checkpoints/reproduced/snn_mot_bg_transplant_v2.pt --epochs 20 --lr 5e-4 --beta 0.85
  python sim/gen_bg_transplant_loro.py
  python models/train_snn_mot.py \
    --manifest data/benchmark_mot_bg_tx_loro/manifest.csv \
    --init_ckpt checkpoints/snn_mot_best.pt \
    --out_ckpt checkpoints/reproduced/snn_mot_bg_tx_loro.pt --epochs 15 --lr 1e-4 --beta 0.85
  python eval/eval_real_sky.py
  python eval/eval_tbd_real_sky.py
  python analysis/plot_real_sky_froc.py
  python eval/eval_real_sky_blind.py
else
  echo "[SKIP] data/ebssa/labelled_ebssa.h5 not found."
  echo "       Download the Western Sydney University EBSSA dataset and place labelled_ebssa.h5 at data/ebssa/labelled_ebssa.h5 to run real-sky evaluation."
fi
