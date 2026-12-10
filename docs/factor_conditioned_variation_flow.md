# Factor-conditioned shared variation and Flow option

This is an opt-in probability path. It does not change the default FPEM
point/Flow pipeline.

## Selection

Use the existing strict forward-holdout probability mode with:

```bash
python tools/run_fpem.py \
  --mode probability \
  --point-protocol identity_entropy \
  --flow-family factor_conditioned \
  --flow-anchor F03 \
  --backbone PatchTST \
  --dataset ETTh1 \
  --pred-len 96 \
  --exog off \
  --seed 2021 \
  --run-id fpem_factor_conditioned_etth1_96 \
  --a0-config <path-to-the-original-a0-config.json>
```

The run uses the normal strict probability prerequisites: a fresh run ID,
an A0 config, dataset-standardized coordinates, VAL selection, and TEST
report-only. TEST sampling is fixed at 100 trajectories. The new options are:

- `--factor-dim 8`: number of gradient factors (reduced automatically if the
  TRAIN prefix has fewer independent sample/output dimensions).
- `--factor-epochs 100 --factor-lr 0.001 --factor-hidden 128`: history-to-factor
  regressor.
- `--factor-ridge-alphas 0,0.01,0.1,1`: selection grid for the single shared
  correction matrix.
- `--factor-flow-dim 64 --factor-flow-hidden 64 --factor-flow-sigma0 0.1`:
  conditional velocity network and isotropic prior floor.
- Existing `--flow-epochs`, `--flow-lrs`, `--flow-batch-size`,
  `--flow-val-samples`, `--flow-steps`, `--flow-chunk-size`, and
  `--flow-patch-len` configure the one Flow. `--flow-samples` must be 100.
- `--save-flow-samples` writes TEST samples to
  `factor_conditioned/test_samples.npy`.

## Data flow

1. **Factor discovery on the early point-fit TRAIN prefix.** The existing
   full-output Identity Tensor EIIL implementation supplies the TRAIN soft
   assignments \(q_i\). The frozen A0 per-window output gradients are projected
   onto the leading directions of the environment-balanced gradient covariance.
   A streamed randomized SVD is used; the implementation does not materialize
   a full \((T C)\times(T C)\) covariance matrix.
2. **History-to-factor mapping.** The input vector concatenates pooled frozen-A0
   hidden representations, per-channel history mean/std/last/slope, and the
   corresponding history-mark statistics when exogenous/calendar tokens are
   enabled. A small MLP predicts the signed PCA coefficients. It is selected
   on the purged inner TRAIN selection block.
3. **Invariant predictor.** Full-model F03 is trained from the same early
   point-fit TRAIN block, using its EIIL teacher \(q\) directly. No
   SampleHistoryRouter is instantiated.
4. **One shared variation correction.** On the later purged TRAIN block, the
   frozen invariant forecast is subtracted from the target. A second TRAIN-only
   EIIL soft assignment is used solely to construct the environment-balanced
   sample weights. One ridge matrix \(D\) is selected on VAL and gives
   \(\Delta(H)=D a(H)\). There are no environment experts.
5. **One factor-conditioned Flow.** The remaining residual is used to train
   one Conditional Flow Matching velocity field. Its base noise is
   \[
   z_0=\sigma_0\xi_0+
   W_\epsilon\operatorname{diag}(a(H))\xi_f,
   \]
   with covariance
   \[
   \Sigma(a)=\sigma_0^2I+
   W_\epsilon\operatorname{diag}(a^2)W_\epsilon^\top.
   \]
   The same signed factors also enter the velocity condition. For numerical
   stability, the velocity condition uses TRAIN-standardized factor values,
   while the prior covariance uses the raw signed PCA scores and initializes
   each noise direction with the inverse TRAIN factor RMS amplitude. The shared-D ridge
   is scaled relative to its factor Gram matrix. VAL CRPS selects the Flow
   checkpoint; TEST is evaluated only after selection.

The point-fit and later flow-fit TRAIN blocks are deliberately separated by
the existing purged forward-holdout protocol. Therefore the EIIL teacher used
for gradient PCA and the EIIL teacher used to weight the shared correction
are fitted on their respective TRAIN blocks; neither is used at inference.

## Artifacts

The run writes:

- `factor_conditioned/metrics.json`: invariant, factor, correction and
  probabilistic metrics plus selection traces.
- `factor_conditioned/factorized_checkpoint.pt`: F03 state, gradient center
  and basis, factor predictor and normalizer, shared correction matrix, and
  the single Flow state/config.
- `factor_conditioned/test_samples.npy`: optional `[N,100,T,C]` TEST draws.
- `factorized_summary.json` and the top-level `complete` marker.

For inference, `models.predictive_env.factorized_mapping.FactorizedVariationPredictor`
loads the saved factor/variation/Flow components. Its `predict_distribution`
method takes the same raw `factor_z` features plus the frozen invariant F03
forecast and returns the corrected point forecast and sampled trajectories;
it does not take or predict environment assignments.

The existing `environment_gaussian_prior`, `environment_mixture`, and
point-ablation paths remain unchanged. This option has not been run as part
of the code insertion.
