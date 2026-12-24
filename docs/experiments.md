# Experiments

The public configurations reproduce the paper's matched settings. All RL
experiments use depth `D=8` by default, 200M environment frames, zero reward
baseline, and no per-neuron utility normalization. Temperatures track the
conditional variance `4p(1-p)` with epsilon `2e-4`.

## MinAtar

Train each of Asterix, Breakout, Freeway, Seaquest, and Space Invaders with the
five main method configurations. The standard rollout is 512 environments
by 125 steps, four PPO passes, width 2048, and two convolutional feature stages
followed by six dense residual stages. `--depth` changes the dense hidden depth.
Plain WM uses a fixed sigmoid temperature matched to the archived baseline's
noise variance.

## Raw-pixel Atari

The Atari configurations use 32 environments, 128-step rollouts, 16 minibatches,
and 4 PPO epochs. Frames are 84×84 grayscale stacks with frame skip four,
terminal-on-life-loss training, layerwise local-reward RMS normalization, and
ratio-capped dual-clip PPO. The fully binary target variance starts at 0.24 and
ends at 0.012 over the first 5–65 percent of training.

## Supervised learning

MNIST and Fashion-MNIST train for 100 epochs with width 64 and starting target
variances 0.24 and 0.50. CIFAR-10 trains for 180 epochs with width 384 and
starting target variance 0.38. All targets anneal to 0.06. The validation split
is held out before the final test evaluation. Residual and `--no-skip` runs use
identical optimizer and augmentation settings.

## Scaling and controls

Run CIFAR-10 at widths 48, 96, 192, and 384 with depth 8, then at depths 2, 4,
8, 16, and 32 with width 96. The three single-factor controls are `--unipolar`,
`--no-preact-norm`, and `--fixed-temp`.

## Chronological traces and delayed updates

Trace runs use 64 environments × 1000 steps, `grad_accum=40`, one chronological
pass, and bf16 trace storage on the accelerator. The paper uses
`--trace-lambda` values 0, 0.25, 0.5, 0.75, and 0.9. Pipelined backpropagation uses
`--delayed-bp` at depths 8 and 32 and updates each layer with current weights,
without retaining historical copies. The pipelined WM+ANC preset selects depth
32 and uses WM's standard forward-order layer visits.
