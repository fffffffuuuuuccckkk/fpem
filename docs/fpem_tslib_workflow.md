# FPEM unified TSLib workflow

Entry point: `python tools/run_fpem.py --help`. Run from the repository root.
For the new sample-level Identity Tensor EIIL, entropy-weighted forward R3,
and shared environment-mixture Flow, see [Identity EIIL and two-level uncertainty](identity_entropy_fpem.md).
The formal default is `--point-protocol identity_entropy` (full-output EIIL v2).
See [shared environment artifacts](final_identity_eiil_environment.md); legacy training requires explicit historical opt-in.
The ordinary TSLib point test and the FPEM point test now use the same
`utils/fpem_evaluation.py::test_forecaster` implementation. Existing PMG/A1
diagnostic paths retain their extra diagnostics and use the same metric-space
preprocessing.

## Choose ablations

```bash
python tools/run_fpem.py --backbone PatchTST --dataset ETTh1 --pred-len 96 \
  --exog off --seed 2021 --run-id paper_native_v1 \
  --variants A0 F03 R3 R3+F03 R3trick shuffle --gpu 0
```

Select any subset with `--variants`. `F03+R3` and `R3(trick)` are aliases.
Dependencies are trained only when needed and shared within a run.

| Variant | Definition |
|---|---|
| A0 | Frozen original forecast, no downstream optimization |
| F03 | A0-initialized linear head, existing MSE/Soft-IRM search and safe parameter interpolation |
| R3 | Existing soft EIIL3 router and three gated linear residual experts, using A0 as input and anchor |
| R3+F03 | First select pure R3, freeze its weights/correction and train only the linear head on remaining error |
| R3trick | Existing negative control: fit residual target Y-F03, use A0 as inference anchor |
| shuffle | Same architecture, training budget and search as R3+F03, but event-shuffled TRAIN teacher assignments and a freshly trained student |

Backbone and other modules are detached during downstream training. The
default search uses VAL MSE. `--selection-split test` preserves the historical
exploratory search protocol when explicitly needed; those test scores are
not independent evidence. New runs use full TRAIN, VAL and TEST windows by
default; `--train-stride` and `--val-stride` optionally subsample fitting and
selection, never final TEST. F03/R3 searches have independent grids:
`--head-lrs`, `--lambda-values`, `--variation-lrs`, `--epochs`,
`--router-epochs`, `--router-lr`. All candidate scores are retained and each
stage retains its selected states, not every candidate checkpoint.

## Standard metrics and saved artifacts

- The ordinary `data_provider` determines data splits, training-data scaler,
  history/forecast length, and channel ordering. Archived FPEM cases use the
  multivariate `features=M` protocol. Periodic tokens only replace observed
  encoder calendar marks and are enabled only for the corresponding A0.
- The model's own per-window normalization remains inside its forecast
  function. New downstream objectives use dataset-scaled errors (the
  input mean is subtracted from both target and forecast during optimization).
  Final inference restores the model input mean before the common test loop.
- By default, point TEST uses the dataset-standardized scale, just as
  TSLib. `--inverse` requests the standard TSLib inverse transform. Neither
  uses the old per-window history-normalized evaluation scale.
- All TEST forecast origins are evaluated in chronological order at stride 1,
  including the final incomplete batch. The output is `metrics.npy` (MAE,
  MSE, RMSE, MAPE, MSPE in the usual order), `metrics.txt`, `pred.npy`,
  `true.npy` under each variant's `test/`. `--metrics-only` reduces disk use
  by leaving out prediction/target arrays. `--visuals` enables ordinary
  TSLib preview PDFs. Metric computation and prediction file writing are
  streamed by batch. There is no CRPS column in point-only results.

## Read and publish the server-local registry

Default registry: `results/artifact_registry/` on the machine executing the
experiment. Specify `--registry /path/to/artifact_registry` for another
local registry. The actual existing directory convention is retained:

```text
A0/<dataset>/pred_<H>/exog_on|exog_off/<backbone>/seed_<S>/<run>/checkpoint.pt
A0/<dataset>/pred_<H>/exog_on|exog_off/<backbone>/seed_<S>/preferred/checkpoint.pt
experiments/<dataset>/pred_<H>/exog_on|exog_off/<backbone>/seed_<S>/<run>/<variant>/checkpoint.pt
```

Variants on disk are `A0`, `F03`, `R3`, `F03+R3_reverse`,
`R3_trick`, `ablation_shuffled`. The run's `metadata/` contains configuration,
teacher q (bound to A0 SHA and sample IDs), feature provenance and
`summary.json`; search traces also live in `ablation_stages/`.
The new variant checkpoint is a small self-contained component bundle
with its precise A0 fingerprint. It is not a duplicate full model. Registry
records include SHA256 identities, dependencies and completion records.
An immutable new run ID is required for every execution; existing results,
including older experiments and checkpoint files, are never overwritten.

`--a0-run` or `--a0-sha256` pins an A0; otherwise the server's preferred
version is used. Exact historical q is reused only on a matching A0,
sampling stride, sample IDs and file digest. Temporary downstream feature
arrays are memory-mapped by default and discarded after selecting components;
use `--scratch-dir` on a volume with sufficient space, or
`--feature-storage memory` for small datasets.

If A0 is absent, opt in to training it with
`--train-missing-a0 --a0-config /path/to/base_run_config.json`. The A0 uses
the existing encoder, head and exogenous token setting, the ordinary
TSLib training loop, MSE, Adam, validation early stopping and learning-rate
adjustment. It is published as a new version. A corrupt or mismatched A0
will fail verification, not silently retrain. A model configuration is
required so that unknown architectural hyperparameters are never guessed.

## Recompute old metrics without retraining

```bash
python tools/run_fpem.py --backbone PatchTST --dataset ETTh1 --pred-len 96 \
  --exog off --seed 2021 --mode test --source-run paper_native_v1 \
  --run-id paper_native_v1_reeval --variants A0 F03 R3 R3+F03
```

Old separate F03/R3/reverse/trick checkpoints are supported when the recorded
dependencies and original `metadata/features.json` are present. For old
runs spanning two result directories, use `--source-variant-run F03=old_full
R3=old_full R3+F03=old_dual R3trick=old_dual`. The original history-only
scale floor is reconstructed from the exact TRAIN sampling setting, preserving
the old trained function, and only its decoded outputs are measured in the
standard TSLib space. Old numerical result files are not algebraically
converted. The old forward-architecture shuffle experiment is not treated
as the new reverse-architecture shuffle control. This replay requires the
original A0 SHA and unchanged dataset.

## Optional interval/CRPS experiments

```bash
python tools/run_fpem.py --backbone PatchTST --dataset Electricity --pred-len 48 \
  --exog off --mode flow --run-id paper_flow48 --flow-input-dir /path/to/oof_export \
  --flow-family complementary --flow-modes baseline complementary complementary_u \
  --flow-lrs 0.0001 0.0003 --flow-epochs 5 --flow-samples 100 --gpu 0
```

Only this mode evaluates empirical CRPS from predictive draws, using the
same decoded dataset-scaled targets and test metric convention. It also
retains the existing interval diagnostics. The existing soft-environment
and complementary residual Flow trainers are reused; all point components
are frozen. Flow requires the honest whole-system time-forward OOF exports
specified in [soft_environment_flow.md](soft_environment_flow.md), including
the exact A0 component hash. The unified entry also checks every TEST
target against the standard TSLib loader and requires stride-one complete
evaluation. Overlapping windows within the same evaluation split are
allowed, with chronological TRAIN/VAL/TEST boundaries and OOF folds still
purged. It does not fabricate OOF data from an in-sample point prediction.
Point-only runs do not train Flow. The Flow export generation/cross-fit is
an explicit prerequisite rather than an automatic full-A0 retraining step.

The probability checkpoint is registered under `Flow_<mode>`, with
its required frozen point-system export identity. These Flow weights alone
are not marked independently runnable.
