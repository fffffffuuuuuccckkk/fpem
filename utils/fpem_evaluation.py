"""TSLib-compatible evaluation for frozen FPEM forecasts.

Point forecasts and targets use ``[batch, horizon, channels]``. Optional
ensemble draws use ``[draws, batch, horizon, channels]``. This module does not
load a model or retain predictions; callers can save ``pred.npy`` and
``true.npy`` separately when the standard TSLib artifacts are required.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from utils.metrics import metric, save_readable_metrics


def _point_arrays(prediction, target):
    pred = np.asarray(prediction)
    true = np.asarray(target)
    if pred.ndim != 3 or true.ndim != 3:
        raise ValueError("point forecasts and targets must have shape [B,T,C]")
    if pred.shape[:2] != true.shape[:2]:
        raise ValueError("point forecast and target batch/time dimensions differ")
    if not pred.size:
        raise ValueError("empty point forecast")
    return pred, true


def _sample_array(samples, true):
    draws = np.asarray(samples)
    if draws.ndim != 4 or draws.shape[0] < 1 or draws.shape[1:3] != true.shape[:2]:
        raise ValueError("samples must have shape [S,B,T,C], with S >= 1")
    if draws.shape[-1] != true.shape[-1]:
        raise ValueError("sample and target channel counts differ")
    return draws


def _expand_channels(array, channels):
    """Match Exp_Long_Term_Forecast.test's inverse-scaling channel tiling."""
    if array.shape[-1] == channels:
        return array
    if channels % array.shape[-1]:
        raise ValueError("forecast channels cannot be tiled to target channels")
    factors = [1] * array.ndim
    factors[-1] = channels // array.shape[-1]
    return np.tile(array, factors)


def prepare_forecast_batch(
    prediction, target, dataset, *, pred_len, features, inverse, samples=None
):
    """Apply the exact TSLib test order to one forecast batch.

    Crop the final ``pred_len`` steps, inverse-transform all channels when
    requested and available, then select the last channel for ``features='MS'``.
    ``samples`` is optional; no probabilistic score is inferred from a point
    prediction. Returns ``(prediction, target, samples_or_None)`` as NumPy
    arrays in the metric space used by TSLib.
    """
    if pred_len < 1:
        raise ValueError("pred_len must be positive")
    pred = np.asarray(prediction)
    true = np.asarray(target)
    if pred.ndim != 3 or true.ndim != 3:
        raise ValueError("point forecasts and targets must have shape [B,T,C]")
    if pred.shape[0] != true.shape[0] or min(pred.shape[1], true.shape[1]) < pred_len:
        raise ValueError("forecast and target must contain the requested horizon")
    pred = pred[:, -pred_len:, :]
    true = true[:, -pred_len:, :]
    draws = None
    if samples is not None:
        draws = np.asarray(samples)
        if draws.ndim != 4 or draws.shape[0] < 1 or draws.shape[1] != true.shape[0]:
            raise ValueError("samples must have shape [S,B,T,C], with S >= 1")
        if draws.shape[2] < pred_len:
            raise ValueError("samples do not contain the requested horizon")
        draws = draws[:, :, -pred_len:, :]

    if bool(getattr(dataset, "scale", False)) and inverse:
        shape = true.shape
        pred = _expand_channels(pred, shape[-1])
        pred = dataset.inverse_transform(pred.reshape(shape[0] * shape[1], -1)).reshape(shape)
        true = dataset.inverse_transform(true.reshape(shape[0] * shape[1], -1)).reshape(shape)
        if draws is not None:
            draws = _expand_channels(draws, shape[-1])
            draws = dataset.inverse_transform(
                draws.reshape(draws.shape[0] * shape[0] * shape[1], -1)
            ).reshape((draws.shape[0],) + shape)

    feature_start = -1 if features == "MS" else 0
    pred = pred[:, :, feature_start:]
    true = true[:, :, feature_start:]
    if draws is not None:
        draws = draws[:, :, :, feature_start:]
        _sample_array(draws, true)
    _point_arrays(pred, true)
    return pred, true, draws


def _crps_sum(samples, true):
    """Sum empirical CRPS without forming an S-by-S pairwise tensor."""
    draws = _sample_array(samples, true)
    count = draws.shape[0]
    flattened = draws.reshape(count, -1)
    observations = true.reshape(-1)
    weights = 2.0 * np.arange(1, count + 1, dtype=np.float64) - count - 1
    total = 0.0
    chunk_size = max(1, min(16384, 1_000_000 // count))
    for start in range(0, observations.size, chunk_size):
        stop = min(start + chunk_size, observations.size)
        part = flattened[:, start:stop].astype(np.float64, copy=False)
        obs = observations[start:stop].astype(np.float64, copy=False)
        first = np.abs(part - obs[None, :]).mean(axis=0)
        sorted_part = np.sort(part, axis=0)
        pairwise = (weights[:, None] * sorted_part).sum(axis=0) / (count * count)
        total += float(np.sum(first - pairwise, dtype=np.float64))
    return total


def empirical_crps(samples, true):
    """Mean empirical CRPS over all horizons and channels.

    The supplied draws define the empirical predictive distribution. One draw
    yields absolute error; point forecasts without draws have no CRPS.
    """
    truth = np.asarray(true)
    draws = _sample_array(samples, truth)
    return _crps_sum(draws, truth) / truth.size


def evaluate_forecasts(prediction, target, samples=None):
    """Return the standard TSLib point metrics and optional empirical CRPS."""
    pred, true = _point_arrays(prediction, target)
    names = ("mae", "mse", "rmse", "mape", "mspe")
    values = metric(pred, true)
    # Keep NumPy scalar types: Exp.test also saves these into metrics.npy.
    result = dict(zip(names, values))
    if samples is not None:
        result["crps"] = empirical_crps(samples, true)
    return result


class ForecastMetricAccumulator:
    """Stream metrics for aligned batches without keeping forecast arrays."""

    def __init__(self):
        self.count = 0
        self.absolute_sum = 0.0
        self.square_sum = 0.0
        self.ape_sum = 0.0
        self.spe_sum = 0.0
        self.crps_sum = 0.0
        self._has_samples = None

    def update(self, prediction, target, samples=None):
        pred, true = _point_arrays(prediction, target)
        supplied = samples is not None
        if self._has_samples is None:
            self._has_samples = supplied
        elif supplied != self._has_samples:
            raise ValueError("samples must be supplied for every batch or none")
        error = true - pred
        with np.errstate(divide="ignore", invalid="ignore"):
            ape = np.abs(error / true)
            spe = np.square(error / true)
        self.absolute_sum += float(np.sum(np.abs(error), dtype=np.float64))
        self.square_sum += float(np.sum(np.square(error), dtype=np.float64))
        self.ape_sum += float(np.sum(ape, dtype=np.float64))
        self.spe_sum += float(np.sum(spe, dtype=np.float64))
        if supplied:
            self.crps_sum += _crps_sum(samples, true)
        self.count += true.size

    def result(self):
        if not self.count:
            raise ValueError("no forecast batches were evaluated")
        mse = self.square_sum / self.count
        result = {
            "mae": self.absolute_sum / self.count,
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mape": self.ape_sum / self.count,
            "mspe": self.spe_sum / self.count,
        }
        if self._has_samples:
            result["crps"] = self.crps_sum / self.count
        return result


def test_forecaster(
    model, dataloader, dataset, args, device, *, output_dir, visual_dir=None,
    setting=None, save_predictions=True,
):
    """Run the standard TSLib TEST loop on a frozen four-argument forecaster.

    The wrapper's forward contract is
    ``model(batch_x, batch_x_mark, dec_inp, batch_y_mark) -> [B,T,C]``.
    Inputs come from the ordinary TSLib test dataloader. This runs model
    inference, applies the same output scaling/channel selection as
    ``Exp_Long_Term_Forecast.test``, and writes its standard point artifacts.
    ``visual_dir`` optionally enables the usual every-20-batches PDF plots.
    With ``save_predictions=True``, ``pred.npy`` and ``true.npy`` are written
    batch by batch as memory-mapped arrays. With ``False``, only metrics are
    saved and no forecast arrays are retained.
    """
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if visual_dir is not None:
        from utils.tools import visual
        visual_dir = Path(visual_dir)
        visual_dir.mkdir(parents=True, exist_ok=True)

    expected_rows = None
    if save_predictions:
        try:
            expected_rows = len(dataloader.sampler)
            if getattr(dataloader, "drop_last", False):
                expected_rows = (expected_rows // dataloader.batch_size) * dataloader.batch_size
        except (AttributeError, TypeError):
            raise ValueError("save_predictions requires a sized dataloader sampler")
        if expected_rows < 1:
            raise ValueError("test dataloader contained no rows")
    evaluator = ForecastMetricAccumulator()
    pred_map = true_map = None
    metric_dtype = None
    rows = 0
    distances = []
    if getattr(args, "use_dtw", False):
        from utils.dtw_metric import accelerated_dtw

        manhattan_distance = lambda x, y: np.abs(x - y)
    model.eval()
    with torch.no_grad():
        for index, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(dataloader):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat(
                [batch_y[:, :args.label_len, :], dec_inp], dim=1
            ).float().to(device)
            if getattr(args, "use_amp", False):
                with torch.cuda.amp.autocast():
                    output = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            else:
                output = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            pred, true, _ = prepare_forecast_batch(
                output.detach().cpu().numpy(),
                batch_y.detach().cpu().numpy(), dataset,
                pred_len=args.pred_len, features=args.features,
                inverse=getattr(args, "inverse", False),
            )
            if metric_dtype is None:
                metric_dtype = np.result_type(pred.dtype, true.dtype)
            evaluator.update(pred, true)
            n = len(pred)
            if save_predictions:
                if pred_map is None:
                    pred_map = np.lib.format.open_memmap(
                        output_dir / "pred.npy", mode="w+", dtype=pred.dtype,
                        shape=(expected_rows,) + pred.shape[1:],
                    )
                    true_map = np.lib.format.open_memmap(
                        output_dir / "true.npy", mode="w+", dtype=true.dtype,
                        shape=(expected_rows,) + true.shape[1:],
                    )
                if rows + n > expected_rows:
                    raise ValueError("test loader emitted more rows than its sampler declares")
                pred_map[rows:rows + n] = pred
                true_map[rows:rows + n] = true
            rows += n
            if getattr(args, "use_dtw", False):
                for point, target in zip(pred, true):
                    distance, _, _, _ = accelerated_dtw(
                        point.reshape(-1, 1), target.reshape(-1, 1),
                        dist=manhattan_distance,
                    )
                    distances.append(distance)
            if visual_dir is not None and index % 20 == 0:
                history = batch_x.detach().cpu().numpy()
                if dataset.scale and getattr(args, "inverse", False):
                    shape = history.shape
                    history = dataset.inverse_transform(
                        history.reshape(shape[0] * shape[1], -1)
                    ).reshape(shape)
                ground = np.concatenate((history[0, :, -1], true[0, :, -1]))
                forecast = np.concatenate((history[0, :, -1], pred[0, :, -1]))
                visual(ground, forecast, str(visual_dir / f"{index}.pdf"))

    if not rows:
        raise ValueError("test dataloader contained no batches")
    if save_predictions:
        if rows != expected_rows:
            raise ValueError("test loader emitted fewer rows than its sampler declares")
        pred_map.flush()
        true_map.flush()
    scores = evaluator.result()
    dtw = np.array(distances).mean() if distances else "Not calculated"

    values = np.array([scores[name] for name in
                       ("mae", "mse", "rmse", "mape", "mspe")], dtype=metric_dtype)
    np.save(output_dir / "metrics.npy", values)
    save_readable_metrics(
        str(output_dir), setting or output_dir.name, values, dtw=dtw
    )
    return {**{name: float(value) for name, value in zip(
                ("mae", "mse", "rmse", "mape", "mspe"), values)},
            "dtw": dtw, "rows": rows,
            "metrics_path": str(output_dir / "metrics.npy"),
            "pred_path": str(output_dir / "pred.npy") if save_predictions else None,
            "true_path": str(output_dir / "true.npy") if save_predictions else None}
