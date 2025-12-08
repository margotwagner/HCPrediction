#!/usr/bin/env bash
set -euo pipefail

# Figure 1 for circulant cfg_tanh_linear_fi0_fo0_11252025
# All circulant conditions initialized/trained in TrainCirculant_tanh_linear_fi0_fo0.sh

conditions=(
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/random_pytorch/cfg_tanh_linear_fi0_fo0"
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/identity/cfg_tanh_linear_fi0_fo0"
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/shift/alpha0p00/cfg_tanh_linear_fi0_fo0"
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/shift/alpha0p50/cfg_tanh_linear_fi0_fo0"
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/shift/alpha1p00/cfg_tanh_linear_fi0_fo0"
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/mexican_hat/dog2/k0/cfg_tanh_linear_fi0_fo0"
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/mexican_hat/dog2/k5/alpha0p00/cfg_tanh_linear_fi0_fo0"
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/mexican_hat/dog2/k5/alpha0p50/cfg_tanh_linear_fi0_fo0"
  "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/mexican_hat/dog2/k5/alpha1p00/cfg_tanh_linear_fi0_fo0"
)

# Custom labels for Fig 1 (must match number/order of conditions above)
# NO COMMAS
labels=(
  "Random (PyTorch)"
  "Identity"
  "Shift α₀=0.00"
  "Shift α₀=0.50"
  "Shift α₀=1.00"
  "Mexican hat (k=0)"
  "Mexican hat (k=5; α₀=0.00)"
  "Mexican hat (k=5; α₀=0.50)"
  "Mexican hat (k=5; α₀=1.00)"
)

# Join arrays with commas into single CLI arguments
IFS=, conds_csv="${conditions[*]}"; unset IFS
IFS=, labels_csv="${labels[*]}";   unset IFS

FIGDIR=./figs/fig1/cfg_tanh_linear_fi0_fo0_11252025
mkdir -p "$FIGDIR"

# Log-y version
python make_figures.py --just 1 \
  --conditions "$conds_csv" \
  --fig1_labels "$labels_csv" \
  --figdir "$FIGDIR" \
  --figtag logy_circulant_cfg_tanh_linear_fi0_fo0 \
  --fig1_logyA --fig1_logyB

# Raw-y version
python make_figures.py --just 1 \
  --conditions "$conds_csv" \
  --fig1_labels "$labels_csv" \
  --figdir "$FIGDIR" \
  --figtag raw_circulant_cfg_tanh_linear_fi0_fo0
