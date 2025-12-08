python make_figures.py \
  --just 5 \
  --conditions "./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/dense/random_pytorch/cfg_tanh_linear_fi0_fo0" \
  --fig5_time all \
  --figdir ./figs/fig5/cfg_tanh_linear_fi0_fo0_11252025/dense --fontsize 12 \
  --figtag dense_random_pytorch

python make_figures.py \
  --just 5 \
  --conditions "./runs/ElmanRNN/circulant/centeredmh" \
  --fig5_time all \
  --figdir ./figs/fig5/circulant --fontsize 12

python make_figures.py \
  --just 5 \
  --conditions "./runs/ElmanRNN/circulant/shiftedmh/sym0p75/shiftedmh_circ_sym0p75" \
  --fig5_time all \
  --figdir ./figs/fig5/circulant --fontsize 12