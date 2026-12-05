# Local optional residual prediction interval modules

The local code supplies two opt-in ways to use a frozen EIIL3/F03/R3 point
forecast with the existing residual Flow. The point prediction and upstream
models are never updated by either option. The code does **not** include a
trained model or a scientific result for these options.

## Soft-environment Flow

`SoftEnvironmentResidualFlow` reads a history-only student router `q`, the
F03 invariant forecast, the final point forecast, the R3 expert corrections,
and optional independent-event support and reliability. A zero-initialized
condition adapter passes those signals to the existing `FlowResidualHead`.
Its trainable weights belong to the Flow and adapter, not the point predictor.
The four same-budget modes are `baseline`, `environment`, `variation`, and
`full`. The old `ProbabilityHeadBank` defaults remain unchanged;
`residual_flow_softenv` is an explicit opt-in head.

For a saved real-data export, run from the repository root with a Python
environment containing PyTorch and NumPy:

```text
python tools/run_fpem_soft_environment_flow.py --input-dir PATH_TO_EXPORT --output-dir NEW_OUTPUT_DIR --device cpu --epochs 5 --lrs 0.0001 0.0003 --samples 100
```

For a local code-only check:

```text
python -m unittest discover -s tests -p test_soft_environment_flow.py -v
python tools/run_fpem_soft_environment_flow.py --smoke-test --output-dir NEW_SMOKE_DIR --epochs 1 --samples 4 --steps 2
```

The smoke fixture is synthetic and cannot establish predictive benefit.
The runner trains with TRAIN, chooses an epoch and learning rate by VAL CRPS,
then reports TEST once. It saves one checkpoint per mode and the metric trace.
`--checkpoint PATH_TO_BEST_PT` runs report-only inference against the same
source export in a new output directory. The reported lower/upper 95% values
are *predictive interval* quantiles of sampled futures, not confidence
intervals for a mean or guaranteed-coverage conformal intervals.

## Complementary residual modulation (CRM)

`ComplementaryResidualFlow` is a separate, optional wrapper around the **same**
`FlowResidualHead`. It introduces no trainable scale estimator and leaves the
frozen point prediction unchanged. With R3 expert corrections `delta_j`,
effective weights `w_j=q_j*reliability_j`, and visible correction
`Delta=sum_j w_j*delta_j`, it assigns the unused weight to a zero-correction
NULL expert. Its disagreement is

```text
U = sum_j w_j*(delta_j-Delta)^2 + (1-sum_j w_j)*Delta^2
C_vis = Delta^2 / (Delta^2 + U + eps_rel*history_scale^2)
s = sqrt(1 - modulation_lambda*C_vis)
```

Including NULL makes `sum_j w_j*delta_j^2 = Delta^2 + U` valid even when
reliability or NULL fallback makes the expert weights sum to less than one.
The wrapper rejects a mismatched point forecast: it must equal the invariant
forecast plus this very `Delta`. It trains the existing Flow on
`(truth-point)/(history_scale*s)` and decodes samples as
`point + history_scale*s*flow_sample`. `modulation_lambda` is fixed in
`[0,1)` and may be selected only with VAL. A value of zero reproduces the
baseline residual scale. This is a structural bias: a flexible Flow can
compensate for the scale, so narrower intervals are **not** guaranteed.

The same-budget ablations are `baseline`, `u_condition`, `complementary`,
`complementary_u`, and `shuffled_modulation`. The two U modes use the existing
zero-initialized `ResidualDifferenceCondition` to pass normalized expert
disagreement into the Flow; only these modes gain its existing adapter
parameters. CRM-only and its shuffled negative control add no parameters.
`ProbabilityHeadBank` exposes this as the explicitly requested
`residual_flow_complementary` head; its default head list is unchanged. For
the two U modes, pass `u_features` obtained from
`modulation_details(...)["normalized_disagreement"]` in the history-only
context, or use the runner, which does this automatically.
Shuffling uses a fixed seed and an earlier, non-overlapping donor within each
split. TRAIN donors use whole-point-system OOF predictions; VAL/TEST donors
use the same frozen point system. Donor choice and modulation never read
the current or future truth. The runner also reports the retrospective
relation between `C_vis` and absolute out-of-time point residuals. That is a
diagnostic, not proof that large visible corrections truly explained future
variation. The runner records causal donor indices and how many non-self
donors were actually available. A real VAL/TEST split with no valid donor
cannot support the shuffled control; the synthetic smoke check may contain
such rows because it validates plumbing only.

Run the local implementation checks with:

```text
python -m unittest discover -s tests -p test_complementary_residual_modulation.py -v
```

For a real-data comparison use the runner with `--family complementary`,
the same strict export contract below, and a **new** output directory. With
no legal whole-point-system TRAIN OOF export, only a synthetic smoke check
is possible; synthetic metrics are never evidence for a forecasting gain.

```text
python tools/run_fpem_soft_environment_flow.py --family complementary --input-dir PATH_TO_EXPORT --output-dir NEW_CRM_DIR --modulation-lambda 0.75 --epochs 5 --lrs 0.0001 0.0003 --samples 100
python tools/run_fpem_soft_environment_flow.py --family complementary --smoke-test --output-dir NEW_CRM_SMOKE_DIR --epochs 1 --samples 4 --steps 2
```

The output has one `best.pt` and `metrics.json` per mode, plus
`clarity_diagnostic.json` and hashed `shuffle_donors_*.npy`. The latter files
are only donor **indices**, not historical raw data or predictions. The
diagnostic bins are fixed before looking at targets, and no TEST value is
used to select an epoch, learning rate, or modulation strength.

## Real-data export contract

The runner reads `manifest.json`, a SHA256-bound point-system `schema.json`,
and `train/`, `val/`, `test/` subdirectories. Each split has a `manifest.json`
and one numeric `.npy` file per required array. A split manifest contains:

- `split`, `model_id`, `schema_sha256`, `prediction_units`, `q_source`;
- `bounds: {start, end}` as absolute time offsets, end exclusive;
- `file_sha256` for each declared array;
- `folds`, each with an integer `id`, `system_sha256` and `components`.

The top-level manifest must specify:

```json
{
  "format_version": 1,
  "prediction_units": "dataset_standardized",
  "training_protocol": "whole_point_system_forward_oof",
  "q_source": "history_router",
  "condition_source": "history_only",
  "scale_source": "history_only",
  "oof_scope": ["A0", "router", "F03", "R3", "preprocessing"],
  "optional_arrays": [],
  "point_system": {
    "model_id": "EIIL3_F03_R3",
    "schema_path": "schema.json",
    "schema_sha256": "LOWERCASE_SHA256_OF_SCHEMA",
    "frozen_system_sha256": "SHA256_OF_VAL_TEST_COMPONENT_HASHES"
  }
}
```

`schema.json` supplies `model_id`, `prediction_units`,
`expert_semantics: "additive_correction_in_prediction_units"`,
`scale_semantics: "positive_history_scale_in_prediction_units"`, and
`dimensions` with positive integer `pred_len`, `channels`, `dim`,
`environments`, and `patch_len`. A component record contains a local
`artifact`, its lowercase `sha256`, `fit_end`, `selection_end`, and
`selection_data: "train_prefix"`. `system_sha256` is the SHA256 of the
canonical JSON dictionary mapping component name to artifact SHA256. The
runner verifies declared file hashes, monotone time indices, source cutoffs,
whole-system forward fitting for TRAIN OOF, and no overlapping folds or data
splits. The legacy default retains non-overlapping evaluation windows;
`--require-full-test` (used by the unified TSLib entry) requires every
stride-one TEST forecast origin and permits overlap within VAL/TEST.
It cannot independently prove how an external checkpoint was fitted;
the exporter must state the actual time provenance honestly.

Array shapes for N forecast origins, T future steps, C channels, K=3 soft
environments, D condition width, and M=ceil(T/patch_len):

| File | Shape | Meaning |
| --- | --- | --- |
| `condition.npy` | `[N,C,M,D]` | history-derived frozen base Flow condition |
| `point.npy`, `invariant.npy`, `truth.npy` | `[N,T,C]` | final point, F03 point, observed target |
| `scale.npy` | `[N,1,C]` | positive history-derived scale in prediction units |
| `q.npy` | `[N,C,K]` | student router, sum ≤ 1; missing mass is NULL |
| `experts.npy` | `[N,C,K,T]` | R3 corrections in prediction units |
| `sample_start.npy`, `sample_end.npy` | `[N]` | absolute future time start/end, end exclusive |
| `source_training_end.npy`, `fold_id.npy` | `[N]` | upstream cutoff, OOF fold identity |
| `support.npy` (optional) | `[N,K]` or `[N,C,K]` | prefix independent-event support |
| `reliability.npy` (optional) | `[N,K,T]` or `[N,C,K,T]` | pre-fitted reliability in `[0,1]` |

For `support` and/or `reliability`, list them in top-level `optional_arrays`
and `oof_scope`; provide their fitted-prefix artifact identities in each fold.
`prediction_units` may be `dataset_standardized` (the usual TSL scale) or
`physical`. Every point, target, invariant, expert and scale value must use
the **same** declared units. The existing EIIL3 `flat_record` files use
per-window historical normalization and omit the absolute history scale;
they **cannot** be passed off as TSL-scale arrays. Export fresh TEST outputs
and legal point-system TRAIN OOF in the intended units. A0 or F03/R3 chosen
on TEST cannot be presented as independent TEST evaluation by this runner.

The runner stores metrics in decoded prediction units, with no further
per-window metric division. It does not perform interval calibration.

## Limitations

The history-only router probabilities describe applicability, not known
future environments. Expert disagreement and correction strength are context
signals; the learned Flow may compensate for them. Point forecast parity is
guaranteed by frozen inputs and checked by local gradient/unit tests, but
forecast accuracy and interval calibration need real out-of-time data.
