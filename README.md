# Throughput Optimization in UAV-Mounted RIS under Jittering and Imperfect CSI via DRL

Reference implementation, trained models, and measured results for the paper

> A. K. Saeed, M. M. Salim, A. A. Nasir, and A. H. Muqaibel, "Throughput
> Optimization in UAV-Mounted RIS under Jittering and Imperfect CSI via DRL,"
> IEEE. [[IEEE Xplore]](https://ieeexplore.ieee.org/abstract/document/11775621)
> [[arXiv]](https://arxiv.org/abs/2512.24773)

A ground multi-antenna base station serves multiple single-antenna users
through a UAV-mounted RIS, under 3-D UAV jitter, imperfect cascaded CSI,
per-user minimum-rate (QoS) targets, and a phase-dependent amplitude (PDA)
RIS response. A two-stage contextual-bandit framework (TD3 or DDPG, without
target networks) learns only the 2N RIS phases. A structured map then
computes regularized zero-forcing directions (textbook MMSE loading), QoS
floor powers, and safe surplus in closed form. An optional test-time
refiner improves each decision by sample-average planning over the declared
uncertainty (collapsed CSI error, physical jitter draws).

## Layout
- `my_env.py`: channel/jitter/CSI-error environment, PDA hardware model,
  structured action map, penalized QoS reward
- `TD3.py`, `ddpg.py`, `model_builder.py`: contextual-bandit learners
- `refine.py`, `collapsed_refine.py`: the test-time refiner
- `classical_optimizers.py`: AO-WMMSE baselines
- `train.py`, `evaluate.py`, `recipes.json`: training and evaluation entry
  points, plus per-cell recipes (steps, buffer, seeds)
- `config.yaml`: shared system and training parameters
- `models/`: trained checkpoints, `<family>_<cell>.zip`. These are
  **not stored in git**; download them from the release (see below).
- `results/UAV_RIS_Results.xlsx`: the full measured results workbook
- `results/section_v_figures/`: the paper's Section V figures (PDF) and
  tables (LaTeX)
- `results/section_v_data/`: the per-(cell, scenario) JSON records behind
  them (per-seed metrics, per-context arrays, baselines)

## Trained models
All 26 checkpoints (TD3 and DDPG for cells K2M4N64, K4M8N64, K6M8N64,
K8M8N64, K12M16N64, K16M24N64, N16, N36, N64, N100, N144, N196, N256) are
attached to the
[v1.0 release](https://github.com/AnKhSaid/UAV-Mounted-RIS-Contextual-Bandit/releases/tag/v1.0).
Put the `.zip` files into `models/` as they are; do not unzip them.

With the GitHub CLI:
```
gh release download v1.0 -R AnKhSaid/UAV-Mounted-RIS-Contextual-Bandit -D models
```

## Use
```
pip install -r requirements.txt
python evaluate.py --family td3 --cell N64 --scenario rho95
python train.py --family td3 --cell N64            # retrain base phase
python train.py --family td3 --cell N64 --finetune # + fine-tune
```

Scenarios (`--scenario`): `nominal`, `rho99`, `rho98`, `rho95`, `rho90`,
`jit1`, `jit3`, `jit5`, `jit10`, `rho98_jit3`, `rho95_jit3`, `rho95_jit5`,
`rho90_jit10`. Here `rho` is the CSI correlation coefficient and `jit` is
the jitter level in degrees.

The refinement tiers in `evaluate.py` and the workbook scale the planning
compute with the sample bank fixed at its statistical knee (S = 64). Only
the number of rounds changes: T = 5 (fast), 13 (default), 33 (deep).

## Earlier version
The code for the first arXiv version (jitter/CSI sweeps without QoS
constraints) is kept under the git tag
[`preprint-v1`](https://github.com/AnKhSaid/UAV-Mounted-RIS-Contextual-Bandit/tree/preprint-v1).
