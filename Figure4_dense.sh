python make_figures.py --just 4 \
  --conditions "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/random_pytorch/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_random_pytorch --vmin -2 --vmax 2

python make_figures.py --just 4 \
  --conditions "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/identity/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_identity --vmin -2 --vmax 2

python make_figures.py --just 4 \
  --conditions   "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/shift/cyclic/alpha0p00/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_shift_alpha0p00 --vmin -2 --vmax 2

python make_figures.py --just 4 \
  --conditions   "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/shift/cyclic/alpha0p50/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_shift_alpha0p50 --vmin -2 --vmax 2

python make_figures.py --just 4 \
  --conditions   "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/shift/cyclic/alpha1p00/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_shift_alpha1p00 --vmin -2 --vmax 2

python make_figures.py --just 4 \
  --conditions   "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/mexican_hat/dog2/k0/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_mh_k0 --vmin -2 --vmax 2

python make_figures.py --just 4 \
  --conditions     "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/mexican_hat/dog2/k5/alpha0p00/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_mh_k5_alpha0p00 --vmin -2 --vmax 2

python make_figures.py --just 4 \
  --conditions     "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/mexican_hat/dog2/k5/alpha0p50/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_mh_k5_alpha0p50 --vmin -2 --vmax 2

python make_figures.py --just 4 \
  --conditions     "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/mexican_hat/dog2/k5/alpha1p00/cfg_tanh_linear_fi0_fo0" \
  --figdir ./figs/fig4/cfg_tanh_linear_fi0_fo0_11252025 --figtag dense_mh_k5_alpha1p00 --vmin -2 --vmax 2