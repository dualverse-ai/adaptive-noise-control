<div align="center">

<h1>Adaptive Noise Control</h1>

<p><strong>Training Deep Networks as Teams of Reinforcement Learning Agents.</strong></p>

<p>
  <a href="https://dualverse-ai.github.io/adaptive-noise-control/"><img src="assets/badges/project.svg" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.41475"><img src="assets/badges/paper.svg" alt="Paper on arXiv"></a>
  <a href="#quickstart"><img src="assets/badges/quickstart.svg" alt="Quickstart"></a>
</p>

<p><strong>🤖 <a href="https://rstation.ai/problems/machine_learning/papers/10/v1">Discovered by an AI agent.</a></strong> Adaptive Noise Control was discovered by an autonomous research agent on <a href="https://rstation.ai/">rStation</a> as part of DualverseAI's <a href="https://dualverse.ai/auto_research"><strong>Autonomous Research Program</strong></a>, then verified, extended, and refined by human researchers.</p>

</div>

Adaptive Noise Control (ANC) trains deep binary-activation networks with local
reinforcement-style updates. Temperature homeostasis, preactivation
normalization, and outgoing-weight credit let the local rule track matched
backpropagation baselines across reinforcement learning and image
classification.

<div align="center">
<img src="assets/fig_headline.png" width="760" alt="Adaptive Noise Control headline results">
</div>

## Highlights

- **MinAtar performance.** WM+ANC reaches **100.8% ± 1.5%** of backpropagation across Asterix, Breakout, Freeway, Seaquest, and Space Invaders at 200M frames.
- **Raw-pixel Atari performance.** WM+ANC reaches **97.4% ± 1.7%** of backpropagation across the five 200M-frame games.
- **Supervised learning.** ANC reaches **99.4%** of backpropagation overall, including **93.28%** on CIFAR-10 and **92.6%** with 32 hidden layers at the scaling point.
- **Fully binary inference.** Binarizing hidden weights delivers **3.5×–15.2× CPU** and **2.6×–10.0× GPU** speedups with **more than 96%** weight-memory reduction.

## Main Results

### MinAtar at 200M frames

Final deterministic-hidden evaluation return (mean ± standard error over three
seeds, 128 evaluation episodes per seed).

<table>
<thead><tr><th align="left">Game</th><th>Backprop</th><th>WM+ANC</th><th>Fully binary</th><th>STE</th><th>Plain WM</th></tr></thead>
<tbody>
<tr><td>Asterix</td><td>56.2 ± 2.8</td><td>65.3 ± 0.5</td><td>63.0 ± 1.2</td><td>65.6 ± 4.7</td><td>41.8 ± 6.3</td></tr>
<tr><td>Breakout</td><td>926.4 ± 162.5</td><td>1,026.7 ± 55.0</td><td>567.1 ± 193.4</td><td>1,104.5 ± 281.4</td><td>404.1 ± 404.1</td></tr>
<tr><td>Freeway</td><td>67.7 ± 0.1</td><td>68.4 ± 0.1</td><td>67.6 ± 0.2</td><td>67.8 ± 0.2</td><td>45.1 ± 22.6</td></tr>
<tr><td>Seaquest</td><td>173.7 ± 4.7</td><td>146.0 ± 5.7</td><td>139.9 ± 3.5</td><td>140.4 ± 8.9</td><td>0.0 ± 0.0</td></tr>
<tr><td>Space Invaders</td><td>3,613.9 ± 29.7</td><td>3,332.2 ± 113.9</td><td>2,462.9 ± 45.4</td><td>1,742.5 ± 38.9</td><td>668.8 ± 668.8</td></tr>
<tr><td><strong>Mean (% of BP)</strong></td><td>100.0 ± 3.7</td><td>100.8 ± 1.5</td><td>84.4 ± 4.2</td><td>93.0 ± 6.4</td><td>40.6 ± 11.8</td></tr>
</tbody></table>

### Raw-pixel Atari at 200M frames

Final deterministic-hidden evaluation return (mean ± standard error over three
seeds, 32 evaluation episodes per seed) from 84×84 four-frame grayscale stacks.
WM+ANC uses layerwise local-reward RMS normalization and dual-clip PPO (ratio
cap 2.0).

<table>
<thead><tr><th align="left">Game</th><th>Backprop</th><th>WM+ANC</th><th>Fully binary</th><th>STE with LayerNorm</th><th>Plain WM</th></tr></thead>
<tbody>
<tr><td>Asterix</td><td>5,104.2 ± 2,949.1</td><td>5,206.2 ± 145.8</td><td>3,068.2 ± 114.3</td><td>6,301.6 ± 89.9</td><td>433.9 ± 115.2</td></tr>
<tr><td>Breakout</td><td>290.8 ± 93.9</td><td>331.2 ± 8.7</td><td>234.9 ± 7.2</td><td>356.9 ± 10.2</td><td>1.3 ± 0.1</td></tr>
<tr><td>Freeway</td><td>33.0 ± 0.3</td><td>27.7 ± 0.8</td><td>30.7 ± 0.9</td><td>33.0 ± 0.3</td><td>21.9 ± 0.3</td></tr>
<tr><td>Seaquest</td><td>1,502.3 ± 554.7</td><td>1,783.3 ± 12.8</td><td>1,711.9 ± 13.4</td><td>1,843.8 ± 7.2</td><td>293.5 ± 167.5</td></tr>
<tr><td>Space Invaders</td><td>2,713.1 ± 19.3</td><td>1,858.6 ± 181.7</td><td>682.0 ± 26.7</td><td>1,879.8 ± 69.9</td><td>279.8 ± 14.0</td></tr>
<tr><td><strong>Mean (% of BP)</strong></td><td>100.0 ± 15.2</td><td>97.4 ± 1.7</td><td>74.6 ± 0.9</td><td>107.6 ± 1.0</td><td>21.0 ± 2.3</td></tr>
</tbody></table>

### Supervised learning

Residual eight-layer convolutional networks use global average pooling. The
no-skip control removes residual paths while retaining the same widths,
normalization, and schedules.

<table>
<thead><tr><th align="left">Dataset</th><th>Backprop</th><th>WM+ANC</th><th>Fully binary</th><th>STE</th><th>Plain WM</th></tr></thead>
<tbody>
<tr><th colspan="6">Residual</th></tr>
<tr><td>MNIST</td><td>99.71 ± 0.01</td><td>99.63 ± 0.02</td><td>99.15 ± 0.01</td><td>99.67 ± 0.02</td><td>99.02 ± 0.02</td></tr>
<tr><td>Fashion-MNIST</td><td>94.36 ± 0.06</td><td>93.55 ± 0.17</td><td>89.97 ± 0.02</td><td>93.41 ± 0.09</td><td>88.19 ± 0.30</td></tr>
<tr><td>CIFAR-10</td><td>93.98 ± 0.11</td><td>93.28 ± 0.14</td><td>88.53 ± 0.17</td><td>91.33 ± 0.03</td><td>54.53 ± 2.78</td></tr>
<tr><th colspan="6">No-skip</th></tr>
<tr><td>MNIST</td><td>99.66 ± 0.02</td><td>99.60 ± 0.01</td><td>99.45 ± 0.05</td><td>99.61 ± 0.02</td><td>11.86 ± 0.51</td></tr>
<tr><td>Fashion-MNIST</td><td>94.47 ± 0.03</td><td>93.60 ± 0.08</td><td>89.54 ± 0.16</td><td>93.71 ± 0.13</td><td>87.72 ± 0.13</td></tr>
<tr><td>CIFAR-10</td><td>94.37 ± 0.10</td><td>92.71 ± 0.14</td><td>88.86 ± 0.05</td><td>92.19 ± 0.21</td><td>10.00 ± 0.00</td></tr>
</tbody></table>

<div align="center">
<img src="assets/fig_scaling.png" width="760" alt="CIFAR-10 width and depth scaling">
</div>

> CIFAR-10 width scaling uses F ∈ {48, 96, 192, 384} at D = 8. Depth scaling uses D ∈ {2, 4, 8, 16, 32} at F = 96.

## How it works

<div align="center">
<img src="assets/fig_method.png" width="760" alt="Adaptive Noise Control method diagram">
</div>

1. **Local rewards via outgoing weights.** Each hidden neuron $i$ receives a local reward $r_i = \mathbf{u}_i^\top \Delta \mathbf{u}_i$ from the change in its outgoing weights and updates its incoming weights with REINFORCE during the forward pass—with no separate backward phase.
2. **Preactivation normalization and bipolar units.** Running (RL) or batch (supervised) preactivation normalization prevents preactivation saturation. Hidden units sample bipolar outputs in $\{-1, +1\}$ from a Bernoulli-sigmoid distribution, eliminating the second-order gradient bias of unipolar $\{0, 1\}$ units.
3. **Homeostatic temperature control and binary weights.** Each neuron adapts its temperature $T_i$ so its conditional output variance $\nu_i = 4 p_i(1 - p_i)$ anneals smoothly along a target schedule $\nu_{\mathrm{target}}$. For fully binary networks, hidden layers binarize weights with per-neuron XNOR-Net scaling $\hat{\mathbf{w}}_i = c_i \mathrm{sign}(\mathbf{w}_i)$ and apply the local gradient directly to the latent weights.

## Quickstart

### Installation

```bash
git clone https://github.com/dualverse-ai/adaptive-noise-control.git
cd adaptive-noise-control
python3 -m pip install -r requirements.txt
```

Python 3.10 or later and a CUDA-enabled JAX installation are recommended for
the 200M-frame settings.

### MinAtar

```bash
python train_minatar.py --config configs/minatar_wm_anc.json \
  --game breakout --seed 6311 --out runs/breakout
python train_minatar.py --config configs/minatar_wm_anc_binary.json \
  --game seaquest --seed 6312 --out runs/seaquest_binary
```

The five methods are `wm_anc`, `wm_anc_binary`, `backprop`, `ste`, and
`plain_wm`. Set `--depth` to change hidden depth.

| Configuration | Method | Target variance | Learning rate |
|---|---|---:|---:|
| `minatar_wm_anc.json` | WM+ANC | 0.12 → 0.012 | 0.0006 |
| `minatar_wm_anc_binary.json` | WM+ANC, binary weights | 0.12 → 0.012 | 0.0003 |
| `minatar_backprop.json` | Backpropagation | — | 0.00025 |
| `minatar_ste.json` | STE | — | 0.0003 |
| `minatar_plain_wm.json` | Plain WM | fixed | 0.001 |

### Raw-pixel Atari

```bash
python train_atari.py --config configs/atari_wm_anc.json \
  --game breakout --seed 1 --out runs/atari_breakout
python train_atari.py --config configs/atari_ste.json \
  --game seaquest --seed 2 --out runs/atari_ste
```

The Atari `ste` configuration enables LayerNorm with `--ste-norm ln`. Fully
binary runs add `--binary-weights --post-linear-skip`.

### Supervised learning

```bash
python train_supervised.py --config configs/cifar10_wm_anc.json \
  --data-dir data --seed 0 --out runs/cifar10
python train_supervised.py --config configs/cifar10_wm_anc.json \
  --depth 32 --filters 96 --out runs/cifar10_d32
python train_supervised.py --config configs/cifar10_wm_anc.json \
  --no-skip --unipolar --no-preact-norm --fixed-temp
```

Use `--filters 48`, `96`, `192`, or `384`, and `--depth 2`, `4`, `8`, `16`, or
`32` for the scaling points. CIFAR-10 single-factor controls are exposed by
`--unipolar`, `--no-preact-norm`, and `--fixed-temp`.

### Eligibility traces and pipelined backpropagation

Eligibility traces perform one chronological pass per rollout. Set
`--trace-lambda` in `[0, 1)` and use an explicit zero for the single-step
control. The paper uses 0, 0.25, 0.5, 0.75, and 0.9.

```bash
python train_minatar.py --config configs/minatar_traces_wm_anc.json \
  --game breakout --trace-lambda 0.75 --rollout 1000 --envs 64
python train_minatar.py --config configs/minatar_pipelined_backprop.json \
  --game breakout --depth 32 --delayed-bp
python train_minatar.py --config configs/minatar_pipelined_ste.json \
  --game breakout --depth 8 --delayed-bp
```

See [`docs/experiments.md`](docs/experiments.md) for the complete reproduction
matrix and Table A1 settings.

## Citation

```bibtex
@misc{chung2026anc,
  title         = {Training Deep Networks as Teams of Reinforcement Learning Agents},
  author        = {Chung, Stephen and Du, Wenyu},
  year          = {2026},
  eprint        = {2612.41475},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.41475}
}
```

## License and acknowledgements

The code is licensed under [Apache 2.0](LICENSE). Attribution details for
Stephen Chung, Wenyu Du, DualverseAI, MinAtar, ALE / Gymnasium, XNOR-Net, and Weight
Maximization appear in [`NOTICE.md`](NOTICE.md).
