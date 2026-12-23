"""Load raw data and forecast origins from the public K2VAE short benchmark."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


_NIPS = {
    "exchangerate": ("exchange_rate_nips", 8, 6071, 30, 5, "B", 2),
    "electricity": ("electricity_nips", 370, 5833, 24, 7, "h", 168),
    "traffic": ("traffic_nips", 963, 4001, 24, 7, "h", 168),
    "solar": ("solar_nips", 137, 7009, 24, 7, "h", 168),
}
_ETT = {name.lower(): name for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")}
_SOURCE = "https://raw.githubusercontent.com/mbohlkeschneider/gluon-ts/mv_release/datasets/"
_API = "https://api.github.com/repos/mbohlkeschneider/gluon-ts/contents/datasets/"


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive(cache_root, dataset_id):
    name = f"{dataset_id}.tar.gz"
    cache_root.mkdir(parents=True, exist_ok=True)
    target = cache_root / name
    if target.is_file():
        return target
    failures = []
    for url in (_SOURCE + name, _API + name + "?ref=mv_release"):
        request = Request(url, headers={"Accept": "application/vnd.github.raw+json",
                                        "User-Agent": "FPEM-short-benchmark"})
        with tempfile.NamedTemporaryFile(dir=cache_root, prefix=f".{name}.", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                with urlopen(request, timeout=90) as response:
                    prefix = response.read(2)
                    if prefix == b"\x1f\x8b":
                        stream.write(prefix)
                        shutil.copyfileobj(response, stream, length=2 ** 20)
                    else:
                        payload = json.loads(prefix + response.read())
                        stream.write(base64.b64decode(payload["content"], validate=False))
                stream.close()
                with tarfile.open(temporary, "r:gz") as archive:
                    _archive_splits(archive)
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    pass
                return target
            except (OSError, ValueError, KeyError, tarfile.TarError, EOFError) as exc:
                failures.append(f"{type(exc).__name__}: {exc}")
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
    raise OSError(f"Unable to obtain {dataset_id} from the public GluonTS archive: {failures}")


def _archive_splits(archive):
    members = {"train": [], "test": []}
    for member in archive:
        parts = Path(member.name).parts
        if (member.isfile() and len(parts) > 1 and parts[-2] in members
                and not parts[-1].startswith((".", "_"))):
            members[parts[-2]].append(member)
    if any(len(group) != 1 for group in members.values()):
        raise ValueError("Expected one data file in each GluonTS TRAIN/TEST archive directory")
    return members["train"][0], members["test"][0]


def _archive_rows(archive, member):
    with archive.extractfile(member) as stream:
        if member.name.endswith(".gz"):
            with gzip.GzipFile(fileobj=stream) as decoded:
                yield from map(json.loads, decoded)
        else:
            yield from map(json.loads, stream)


def _step_offset(start, timestamp, freq):
    if freq == "B":
        return int(np.busday_count(np.datetime64(start.date()), np.datetime64(timestamp.date())))
    return int((timestamp - start) / pd.Timedelta(hours=1))


def _nips_data(name, cache_root):
    dataset_id, channels, raw_train_end, horizon, folds, freq, longest_lag = _NIPS[name]
    path = _archive(cache_root, dataset_id)
    values = np.empty((raw_train_end + folds * horizon, channels), dtype=np.float32)
    with tarfile.open(path, "r:gz") as archive:
        train_member, test_member = _archive_splits(archive)
        train_rows = [(pd.Timestamp(row["start"]), np.asarray(row["target"], dtype=np.float32))
                      for row in _archive_rows(archive, train_member)]
        if len(train_rows) != channels:
            raise ValueError(f"{dataset_id} TRAIN archive does not match its published channel count")
        first = min(period for period, _ in train_rows)
        train_starts, train_ends = [], []
        for channel, (timestamp, target) in enumerate(train_rows):
            begin = _step_offset(first, timestamp, freq)
            end = begin + len(target)
            if end > raw_train_end or target.ndim != 1 or not len(target):
                raise ValueError(f"{dataset_id} TRAIN series do not match the published dimensions")
            # GluonTS MultivariateGrouper uses each series' mean for the
            # TRAIN padding needed by channels with later starts.
            values[:raw_train_end, channel] = target.mean()
            values[begin:end, channel] = target
            train_starts.append(begin)
            train_ends.append(end)
        if max(train_ends) != raw_train_end:
            raise ValueError(f"{dataset_id} TRAIN archive ends before its benchmark boundary")
        count = 0
        for count, row in enumerate(_archive_rows(archive, test_member), start=1):
            fold, channel = divmod(count - 1, channels)
            origin = raw_train_end + fold * horizon
            end = origin + horizon
            target = np.asarray(row["target"], dtype=np.float32)
            begin = _step_offset(first, pd.Timestamp(row["start"]), freq)
            if fold >= folds or begin > origin - horizon or target.shape != (end - begin,):
                raise ValueError(f"{dataset_id} TEST entry does not match its declared forecast origin")
            # Archived TEST prefixes can start later than TRAIN, so compare
            # only the actual observed overlap, excluding the synthetic pad.
            overlap_start = max(0, begin, train_starts[channel])
            original_end = min(origin, train_ends[channel])
            train_matches = np.array_equal(values[overlap_start:original_end, channel],
                                           target[overlap_start-begin:original_end-begin])
            tail_matches = np.array_equal(values[raw_train_end:origin, channel],
                                          target[raw_train_end-begin:origin-begin])
            if not train_matches or not tail_matches or train_ends[channel] != raw_train_end:
                raise ValueError(f"{dataset_id} TEST history disagrees with an earlier archived prefix")
            values[origin:end, channel] = target[origin-begin:]
        if count != folds * channels:
            raise ValueError(f"{dataset_id} TEST archive is missing rolling entries")
    train_end = raw_train_end - folds * horizon
    dates = pd.date_range(first, periods=len(values), freq=freq).to_numpy(dtype="datetime64[ns]")
    return _pack(values, dates, train_end, raw_train_end, raw_train_end, horizon, horizon, freq,
                 longest_lag, path, dataset_id, "gluonts_nips_archive_v1")


def _ett_data(name, repo_root):
    dataset_id = _ETT[name]
    relative = Path(f"{dataset_id}.csv")
    roots = (repo_root / "dataset" / "ETT-small", repo_root / "dataset" / "all_datasets" / "ETT-small",
             repo_root / "ETT-small", repo_root)
    path = next((folder / relative for folder in roots if (folder / relative).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"{relative} missing from the ProbTS ETT-small data folders under {repo_root}")
    interval = 1 if name.startswith("etth") else 4
    month = 30 * 24 * interval
    frame = pd.read_csv(path, nrows=20 * month)
    expected = ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    if list(frame) != expected or len(frame) != 20 * month:
        raise ValueError(f"{dataset_id} lacks its complete 12/4/4 month benchmark range")
    values = frame[expected[1:]].to_numpy(dtype=np.float32)
    dates = pd.to_datetime(frame["date"]).to_numpy(dtype="datetime64[ns]")
    # ProbTS get_dataset_info passes "min" for ETTm. Its get_lags uppercases
    # this and consequently uses the one-step fallback for "MIN".
    freq, longest_lag = ("h", 168) if interval == 1 else ("15min", 1)
    return _pack(values, dates, 12 * month, 16 * month, 12 * month, 24, 96, freq,
                 longest_lag, path, dataset_id, "probts_ett_csv_v1")


def _pack(values, dates, train_end, test_start, scaler_end, horizon, stride, freq, lag, path, dataset_id, protocol):
    if (not np.isfinite(values).all() or np.isnat(dates).any() or len(dates) != len(values)
            or not (dates[1:] > dates[:-1]).all()):
        raise ValueError(f"{dataset_id} contains non-finite targets or invalid timestamps")
    # get_rolling_test uses ceil((split_length-H)/stride) and the final H
    # points of each archived prefix. ETT origins therefore have a 96-step gap.
    val = np.arange(train_end, test_start - horizon, stride, dtype=np.int64)
    test = np.arange(test_start, len(values) - horizon, stride, dtype=np.int64)
    if protocol == "gluonts_nips_archive_v1":
        # The archive includes the endpoint that get_rolling_test excludes.
        val = np.arange(train_end, test_start, horizon, dtype=np.int64)
        test = np.arange(test_start, len(values), horizon, dtype=np.int64)
    metadata = {
        "protocol": protocol, "dataset_id": dataset_id, "source_path": str(path.resolve()),
        "source_sha256": _file_digest(path), "first_timestamp": str(dates[0]), "channels": values.shape[1],
        "value_space": "raw", "train_end": train_end, "scaler_end": scaler_end,
        "test_start": test_start, "val_origins": val.tolist(), "test_origins": test.tolist(),
        "seq_len": horizon, "pred_len": horizon, "freq": freq, "rolling_stride": stride,
        "train_origin_start": horizon + lag, "train_origin_last": train_end - horizon,
        "scaler_ddof": 1, "scaler_epsilon": 1e-9,
    }
    return {"values": values, "dates": dates, "train_end": train_end, "scaler_end": scaler_end,
            "val_origins": val, "test_origins": test, "seq_len": horizon, "pred_len": horizon,
            "freq": freq, "train_origin_start": horizon + lag, "metadata": metadata}


def prepare_data(dataset, repo_root: Path, cache_root: Path):
    """Return raw [time, channels] values and zero-based, first-target indices."""
    name = "".join(c for c in dataset.lower() if c.isalnum())
    for suffix in ("nips", "s"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    if name == "exchange":
        name = "exchangerate"
    if name in _ETT:
        return _ett_data(name, Path(repo_root))
    if name in _NIPS:
        return _nips_data(name, Path(cache_root))
    raise ValueError(f"No public K2VAE short-term configuration for {dataset!r}")

