# Random PyTorch circulant
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/random_pytorch/cfg_tanh_linear_fi0_fo0 0-2

# Identity circulant
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/identity/cfg_tanh_linear_fi0_fo0 0-2

# Shift (cyclic) alpha = 0.0
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/shift/alpha0p00/cfg_tanh_linear_fi0_fo0 0-2

# Shift (cyclic) alpha = 0.5
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/shift/alpha0p50/cfg_tanh_linear_fi0_fo0 0-2

# Shift (cyclic) alpha = 1.0
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/shift/alpha1p00/cfg_tanh_linear_fi0_fo0 0-2

# Mexican hat dog2 k0
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/mexican_hat/dog2/k0/cfg_tanh_linear_fi0_fo0 0-2

# Mexican hat dog2 k5 (alpha variants)
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/mexican_hat/dog2/k5/alpha0p00/cfg_tanh_linear_fi0_fo0 0-2
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/mexican_hat/dog2/k5/alpha0p50/cfg_tanh_linear_fi0_fo0 0-2
./Analyze.sh ./runs/ElmanRNN/cfg_tanh_linear_fi0_fo0_11252025/circulant/mexican_hat/dog2/k5/alpha1p00/cfg_tanh_linear_fi0_fo0 0-2
