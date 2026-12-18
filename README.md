# Throughput Optimization in UAV-Mounted RIS under Jittering and Imperfect CSI via DRL

Code, trained models, and measured results for the paper

> A. K. Saeed, M. M. Salim, A. A. Nasir, and A. H. Muqaibel, "Throughput
> Optimization in UAV-Mounted RIS under Jittering and Imperfect CSI via DRL,"
> *IEEE Internet of Things Journal*, 2026,
> doi: [10.1109/JIOT.2026.3750278](https://doi.org/10.1109/JIOT.2026.3750278).
> [[IEEE Xplore]](https://ieeexplore.ieee.org/document/11775621)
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
| Path | Contents |
|---|---|
| `my_env.py`, `env_registration.py` | channel / jitter / CSI-error environment, PDA hardware model, structured action map, penalized QoS reward |
| `TD3.py`, `ddpg.py`, `model_builder.py` | contextual-bandit learners |
| `refine.py`, `collapsed_refine.py` | the test-time refiner |
| `classical_optimizers.py` | AO-WMMSE baseline |
| `train.py`, `recipes.json`, `config.yaml` | training entry point, per-cell recipes (steps, buffer, seeds), shared settings |
| `evaluate.py` | quick check of one released model |
| `paper/paper_eval.py` | the evaluator that produced every number in Section V (all seeds, SAA and classical baselines, ablations) |
| `paper/saa_baseline.py` | the robust SAA optimizer baseline |
| `paper/warm_start_study.py` | policy vs. random initialization study (Fig. 6, Table V) |
| `paper/make_figures.py`, `paper/make_warm_start_figure.py`, `paper/make_subfigures.py` | Figs. 2–6 and Tables III–V from the JSON records |
| `results/section_v_data/` | the published per-(cell, scenario) JSON records (per-seed metrics, per-context arrays, baselines) |
| `results/section_v_figures/` | the published figures (PDF) and tables (LaTeX) |
| `results/UAV_RIS_Results.xlsx` | the full measured results workbook |

Cells are named by size: `N64` is K = M = 4 users/antennas with N = 64 RIS
elements, and `K2M8N64` is K = 2, M = 8, N = 64. The paper uses N16–N256
(Fig. 4) and K2M8N64–K8M8N64 (Fig. 5). The release also contains models for
three extra cells that are not in the paper (K2M4N64, K12M16N64, K16M24N64).

## Installation
Tested with Python 3.13.
```
pip install -r requirements.txt
```
This installs the default PyTorch build. For a GPU build (the paper used
`torch==2.9.1+cu130`), install PyTorch first from https://pytorch.org.

## Trained models
The models are attached to the
[v1.0 release](https://github.com/AnKhSaid/UAV-Mounted-RIS-Contextual-Bandit/releases/tag/v1.0),
not stored in git. Put the `.zip` files into `models/` as they are; do not
unzip them.

- `td3_<cell>.zip`, `ddpg_<cell>.zip`: one model per cell (about 0.7 GB in
  total). Enough for `evaluate.py`.
- `p_*.zip`: the additional independently trained seeds that the paper
  averages over (about 1.4 GB). Needed for `paper/paper_eval.py`.

With the GitHub CLI:
```
# one model per cell
gh release download v1.0 -R AnKhSaid/UAV-Mounted-RIS-Contextual-Bandit -D models -p "td3_*" -p "ddpg_*"
# everything (needed to reproduce the paper)
gh release download v1.0 -R AnKhSaid/UAV-Mounted-RIS-Contextual-Bandit -D models
```

## Quick check
```
python evaluate.py --family td3 --cell N64 --scenario rho95_jit5
```
This scores one released model in about half a minute. It uses its own
random seeds, so its numbers are close to the paper but not identical.
Scenarios: `nominal`, `rho99`, `rho98`, `rho95`, `rho90`, `jit1`, `jit3`,
`jit5`, `jit10`, `rho98_jit3`, `rho95_jit3`, `rho95_jit5`, `rho90_jit10`.
`rho` is the CSI correlation coefficient and `jit` the jitter standard
deviation in degrees.

## Reproducing the paper
All commands run from the repository root with every model downloaded.
`paper_eval.py` scores every method on the same contexts and random draws as
the paper, so its output matches the published records in
`results/section_v_data/` exactly, apart from wall-clock latency. The SAA
baseline runs on the GPU when one is available, as in the paper.

```
# one case (cell:scenario); output goes to results/reproduced/
python paper/paper_eval.py --case N64:rho95_jit5

# every case behind a figure (long: several hours per figure on one machine)
python paper/paper_eval.py --jobs fig2,fig3,fig4,fig5

# warm-start study (Fig. 6), with the curve known and unknown
python paper/warm_start_study.py
WS_CURVE_KNOWN=0 python paper/warm_start_study.py

# figures and tables (from the published records by default;
# add --data results/reproduced to plot your own run)
python paper/make_figures.py
python paper/make_warm_start_figure.py
```
Figures are written to `results/figures_rebuilt/`. Add `--no-baselines` to
`paper_eval.py` to skip the slow SAA and classical baselines.

The refinement tiers keep the planning bank at its statistical knee
(S = 64) and scale only the number of rounds: T = 5 (fast), 13 (default),
33 (deep).

## Training
```
python train.py --family td3 --cell N64              # base phase
python train.py --family td3 --cell N64 --finetune   # + fine-tune (fresh optimizers, actor lr 1e-5)
```
`recipes.json` holds the steps, buffer size, and seeds used for each
released model. The paper's models were trained on a GPU (`--device cuda`).

## Citation
```bibtex
@article{saeed2026throughput,
  author  = {Saeed, Anas K. and Salim, Mahmoud M. and Nasir, Ali Arshad and Muqaibel, Ali H.},
  title   = {Throughput Optimization in {UAV}-Mounted {RIS} under Jittering and Imperfect {CSI} via {DRL}},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  doi     = {10.1109/JIOT.2026.3750278}
}
```

## Earlier version
The code for the first arXiv version (jitter/CSI sweeps without QoS
constraints) is kept under the git tag
[`preprint-v1`](https://github.com/AnKhSaid/UAV-Mounted-RIS-Contextual-Bandit/tree/preprint-v1).

## License
MIT. See [LICENSE](LICENSE).
