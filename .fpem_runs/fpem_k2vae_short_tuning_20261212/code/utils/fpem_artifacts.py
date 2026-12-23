"""Paths and immutable publication for the FPEM artifact registry.

The existing on-disk layout is intentionally preserved::

    A0/<dataset>/pred_<horizon>/<exog>/<backbone>/seed_<seed>/<run>/checkpoint.pt
    experiments/<dataset>/pred_<horizon>/<exog>/<backbone>/seed_<seed>/<run>/<variant>/checkpoint.pt

``writer`` callbacks create *new* checkpoints at the supplied temporary path.
This module never scans or moves an old result tree. Declared dependencies may
be linked or copied into a newly published variant. It can also read old index
entries whose absolute paths refer to the server's Linux registry root.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable, Iterator, Mapping
from uuid import uuid4


CheckpointWriter = Callable[[Path], None]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")
_DATASETS = {
    "etth1": "ETTh1", "etth2": "ETTh2", "ettm1": "ETTm1", "ettm2": "ETTm2",
    "electricity": "Electricity", "exchangerate": "ExchangeRate",
    "exchange_rate": "ExchangeRate", "solar": "Solar", "traffic": "Traffic",
    "weather": "Weather", "ili": "ILI", "illness": "ILI",
}
_BACKBONES = {"itransformer": "itransformer", "moderntcn": "moderntcn", "patchtst": "patchtst", "dlinear":"dlinear"}
_VARIANTS = {
    "f03": "F03", "r3": "R3", "f03+r3_forward": "F03+R3_forward",
    "f03+r3_reverse": "F03+R3_reverse", "r3_trick": "R3_trick",
}
_RESERVED = {
    "kind", "backbone", "dataset", "horizon", "seed", "exog", "run",
    "checkpoint", "source", "sha256", "A0_sha256", "dependencies",
    "dependency_sha256", "dependency_copies", "inference_ready",
    "missing_dependencies", "origin", "metadata",
}


def _component(value: str, label: str) -> str:
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _validate_sha(value: str, label: str = "SHA256") -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value.lower()):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value.lower()


def _is_within(path: Path, root: Path) -> bool:
    """Path containment without Path.is_relative_to (Python 3.8 compatible)."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        _write_json(temporary, value)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """A small cross-platform lock for index.jsonl/by_sha256.json updates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class ArtifactKey:
    backbone: str
    dataset: str
    horizon: int
    exog: bool | str
    seed: int = 2021

    def __post_init__(self) -> None:
        if not isinstance(self.backbone, str) or self.backbone.lower() not in _BACKBONES:
            raise ValueError(f"Unknown backbone: {self.backbone!r}")
        object.__setattr__(self, "backbone", _BACKBONES[self.backbone.lower()])
        if not isinstance(self.dataset, str) or self.dataset.lower() not in _DATASETS:
            raise ValueError(f"Unknown dataset: {self.dataset!r}")
        object.__setattr__(self, "dataset", _DATASETS[self.dataset.lower()])
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or self.horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        exog = self.exog
        if isinstance(exog, bool):
            exog = "exog_on" if exog else "exog_off"
        elif isinstance(exog, str):
            exog = {"on": "exog_on", "off": "exog_off"}.get(exog.lower(), exog.lower())
        if exog not in {"exog_on", "exog_off"}:
            raise ValueError(f"Invalid exog setting: {self.exog!r}")
        object.__setattr__(self, "exog", exog)


@dataclass(frozen=True)
class ResolvedArtifact:
    checkpoint: Path
    sha256: str
    provenance: Mapping[str, Any]


class ArtifactRegistry:
    """Resolve old artifacts and publish new immutable artifacts in one registry."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()

    @staticmethod
    def default_root(project_root: str | Path) -> Path:
        return Path(project_root).expanduser().resolve() / "results" / "artifact_registry"

    @staticmethod
    def canonical_variant(variant: str) -> str:
        variant = _component(variant, "variant")
        if variant.lower() in {"metadata", "_assets", "dependencies", "preferred"}:
            raise ValueError(f"Reserved variant name: {variant}")
        return _VARIANTS.get(variant.lower(), variant)

    def _key_dir(self, key: ArtifactKey, kind: str) -> Path:
        return (
            self.root / kind / key.dataset / f"pred_{key.horizon}" / key.exog
            / key.backbone / f"seed_{key.seed}"
        )

    def a0_dir(self, key: ArtifactKey, run_id: str) -> Path:
        return self._key_dir(key, "A0") / _component(run_id, "run_id")

    def experiment_dir(self, key: ArtifactKey, run_id: str) -> Path:
        return self._key_dir(key, "experiments") / _component(run_id, "run_id")

    def variant_dir(self, key: ArtifactKey, run_id: str, variant: str) -> Path:
        return self.experiment_dir(key, run_id) / self.canonical_variant(variant)

    def preferred_a0_path(self, key: ArtifactKey) -> Path:
        return self.a0_dir(key, "preferred") / "checkpoint.pt"

    def _localize(self, recorded_path: str | Path) -> Path:
        """Translate a legacy server-absolute registry path to this root."""
        recorded = str(recorded_path).replace("\\", "/")
        direct = Path(recorded)
        if direct.is_file():
            return direct
        marker = "/artifact_registry/"
        if marker not in recorded:
            raise FileNotFoundError(f"Path is outside the registry: {recorded_path}")
        suffix = recorded.rsplit(marker, 1)[1]
        parts = Path(suffix).parts
        if not parts or any(part in {".", ".."} for part in parts):
            raise ValueError(f"Unsafe indexed path: {recorded_path}")
        candidate = self.root.joinpath(*parts)
        if not _is_within(candidate.resolve(), self.root):
            raise ValueError(f"Indexed path escapes registry: {recorded_path}")
        return candidate

    def localize(self, recorded_path: str | Path) -> Path:
        """Map a legacy Linux registry path to this registry's local root."""
        return self._localize(recorded_path)

    def _record(self, checkpoint: Path, expected_sha256: str | None = None) -> ResolvedArtifact:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        actual = _digest(checkpoint)
        if expected_sha256 is not None and actual != _validate_sha(expected_sha256):
            raise ValueError(f"SHA256 mismatch: {checkpoint}")
        provenance_path = checkpoint.parent / "provenance.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}
        if provenance.get("sha256") and actual != _validate_sha(provenance["sha256"]):
            raise ValueError(f"Provenance SHA256 mismatch: {checkpoint}")
        return ResolvedArtifact(checkpoint, actual, provenance)

    def _index_rows(self) -> Iterator[dict[str, Any]]:
        path = self.root / "index.jsonl"
        if path.is_file():
            with path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if line.strip():
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"Malformed index line {line_number}: {path}") from exc

    @staticmethod
    def _same_key(row: Mapping[str, Any], key: ArtifactKey) -> bool:
        try:
            return ArtifactKey(row["backbone"], row["dataset"], int(row["horizon"]), row["exog"], int(row["seed"])) == key
        except (KeyError, TypeError, ValueError):
            return False

    def resolve_a0(
        self, key: ArtifactKey, *, run_id: str | None = None,
        sha256: str | None = None,
    ) -> ResolvedArtifact:
        """Resolve preferred, an exact run, or an exact SHA; never choose by TEST score."""
        expected = _validate_sha(sha256) if sha256 else None
        if run_id is not None:
            return self._record(self.a0_dir(key, run_id) / "checkpoint.pt", expected)
        if expected is None:
            return self._record(self.preferred_a0_path(key))
        candidates: list[Path] = []
        for row in self._index_rows():
            if row.get("kind") == "A0" and row.get("sha256") == expected and self._same_key(row, key):
                try:
                    candidates.append(self._localize(row["checkpoint"]))
                except (FileNotFoundError, KeyError):
                    pass
        branch = self._key_dir(key, "A0")
        if branch.is_dir():
            candidates.extend(sorted(branch.glob("*/checkpoint.pt")))
        for candidate in dict.fromkeys(candidates):
            if candidate.is_file() and _digest(candidate) == expected:
                return self._record(candidate, expected)
        raise FileNotFoundError(f"A0 SHA256 {expected} not found for {key}")

    def resolve_variant(
        self, key: ArtifactKey, run_id: str, variant: str, *,
        sha256: str | None = None, a0_sha256: str | None = None,
        require_ready: bool = False,
    ) -> ResolvedArtifact:
        result = self._record(self.variant_dir(key, run_id, variant) / "checkpoint.pt", sha256)
        if a0_sha256 is not None:
            if result.provenance.get("A0_sha256") != _validate_sha(a0_sha256, "A0 SHA256"):
                raise ValueError("Variant's A0 SHA256 does not match the requested A0")
        if require_ready and not result.provenance.get("inference_ready", False):
            raise ValueError(f"Variant is not marked inference-ready: {result.checkpoint}")
        if require_ready:
            for name, recorded_path in (result.provenance.get("dependencies") or {}).items():
                expected = (result.provenance.get("dependency_sha256") or {}).get(name)
                if name == "A0" and expected is None:
                    expected = result.provenance.get("A0_sha256")
                candidates = []
                local_copy = (result.provenance.get("dependency_copies") or {}).get(name)
                for path in (local_copy, recorded_path):
                    if path:
                        try:
                            candidates.append(self._localize(path))
                        except FileNotFoundError:
                            pass
                candidates.append(result.checkpoint.parent / "dependencies" / f"{name}.pt")
                valid = False
                for dependency in dict.fromkeys(candidates):
                    if dependency.is_file() and (
                        expected is None or _digest(dependency) == _validate_sha(expected, f"{name} SHA256")
                    ):
                        valid = True
                        break
                if not valid:
                    raise ValueError(f"Missing or SHA256-mismatched dependency {name}: {recorded_path}")
        return result

    def find_by_sha256(self, sha256: str) -> ResolvedArtifact:
        expected = _validate_sha(sha256)
        mapping_path = self.root / "by_sha256.json"
        if mapping_path.is_file():
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
            if expected in mapping:
                try:
                    return self._record(self._localize(mapping[expected]), expected)
                except FileNotFoundError:
                    pass
        for row in self._index_rows():
            if row.get("sha256") == expected:
                try:
                    return self._record(self._localize(row["checkpoint"]), expected)
                except FileNotFoundError:
                    pass
        raise FileNotFoundError(f"SHA256 not indexed or file missing: {expected}")

    def _publish_index(self, record: Mapping[str, Any]) -> None:
        index = self.root / "index.jsonl"
        by_sha = self.root / "by_sha256.json"
        with _file_lock(self.root / ".index.lock"):
            old = json.loads(by_sha.read_text(encoding="utf-8")) if by_sha.is_file() else {}
            old.setdefault(record["sha256"], record["checkpoint"])
            previous = next(
                (row for row in self._index_rows() if row.get("checkpoint") == record["checkpoint"]),
                None,
            )
            if previous is not None and previous.get("sha256") != record["sha256"]:
                raise ValueError(f"Indexed checkpoint was changed: {record['checkpoint']}")
            if previous is None:
                with index.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            _atomic_json(by_sha, old)

    def reindex_existing(self, checkpoint: str | Path) -> ResolvedArtifact:
        """Repair a publication interrupted after its directory was committed."""
        path = Path(checkpoint).resolve()
        if not _is_within(path, self.root) or path.name != "checkpoint.pt":
            raise ValueError("Only a checkpoint inside this registry can be reindexed")
        result = self._record(path)
        if not result.provenance:
            raise ValueError(f"Missing provenance.json: {path}")
        record = dict(result.provenance)
        record["checkpoint"] = str(path)
        record["sha256"] = result.sha256
        self._publish_index(record)
        return result

    @staticmethod
    def _extra(record: dict[str, Any], extra: Mapping[str, Any] | None) -> None:
        if extra:
            overlap = _RESERVED.intersection(extra)
            if overlap:
                raise ValueError(f"Cannot override registry fields: {sorted(overlap)}")
            record.update(extra)

    def _create_checkpoint(
        self, destination: Path, writer: CheckpointWriter,
        make_record: Callable[[Path, str], dict[str, Any]],
        populate_temporary: Callable[[Path], None] | None = None,
    ) -> ResolvedArtifact:
        if destination.exists():
            raise FileExistsError(f"Artifact run already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
        published = False
        try:
            checkpoint = temporary / "checkpoint.pt"
            writer(checkpoint)
            if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                raise ValueError("Checkpoint writer did not create a nonempty checkpoint.pt")
            digest = _digest(checkpoint)
            if populate_temporary is not None:
                populate_temporary(temporary)
            final_checkpoint = destination / "checkpoint.pt"
            record = make_record(final_checkpoint, digest)
            _write_json(temporary / "provenance.json", record)
            _write_json(temporary / "complete.json", {
                "checkpoint_sha256": digest,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            if destination.exists():
                raise FileExistsError(f"Artifact run already exists: {destination}")
            os.rename(temporary, destination)
            published = True
            self._publish_index(record)
            return ResolvedArtifact(final_checkpoint, digest, record)
        finally:
            if not published:
                shutil.rmtree(temporary, ignore_errors=True)

    def publish_a0(
        self, key: ArtifactKey, run_id: str, writer: CheckpointWriter, *,
        origin: str = "new_run", metadata: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None, make_preferred: bool = False,
    ) -> ResolvedArtifact:
        """Publish a new A0 run; existing run directories are never overwritten."""
        run_id = _component(run_id, "run_id")
        if run_id == "preferred":
            raise ValueError("preferred is reserved; publish a versioned run first")

        def record(path: Path, digest: str) -> dict[str, Any]:
            result: dict[str, Any] = {
                "kind": "A0", "backbone": key.backbone, "dataset": key.dataset,
                "horizon": key.horizon, "seed": key.seed, "exog": key.exog,
                "run": run_id, "source": str(path), "checkpoint": str(path),
                "sha256": digest, "origin": origin, "metadata": dict(metadata or {}),
            }
            self._extra(result, extra)
            return result

        result = self._create_checkpoint(self.a0_dir(key, run_id), writer, record)
        if make_preferred:
            self.set_preferred_a0(key, run_id, sha256=result.sha256)
        return result

    def publish_variant(
        self, key: ArtifactKey, run_id: str, variant: str,
        writer: CheckpointWriter, *, a0_checkpoint: str | Path,
        a0_sha256: str, dependencies: Mapping[str, str | Path] | None = None,
        inference_ready: bool = False, extra: Mapping[str, Any] | None = None,
        materialize_dependencies: bool = True,
    ) -> ResolvedArtifact:
        """Publish a variant after validating exact A0 and dependency hashes."""
        run_id = _component(run_id, "run_id")
        variant = self.canonical_variant(variant)
        expected_a0 = _validate_sha(a0_sha256, "A0 SHA256")
        a0_path = Path(a0_checkpoint)
        if not a0_path.is_file() or _digest(a0_path) != expected_a0:
            raise ValueError(f"A0 checkpoint missing or SHA256 mismatch: {a0_path}")
        dep_paths: dict[str, Path] = {"A0": a0_path}
        for name, path in (dependencies or {}).items():
            name = _component(name, "dependency name")
            if name == "A0":
                raise ValueError("A0 dependency is supplied through a0_checkpoint")
            dep_paths[name] = Path(path)
        dep_hashes: dict[str, str] = {}
        for name, path in dep_paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing dependency {name}: {path}")
            dep_hashes[name] = _digest(path)
        dep_names = {name: f"{name}{path.suffix or '.pt'}" for name, path in dep_paths.items()}

        def populate(temporary: Path) -> None:
            if not materialize_dependencies:
                return
            target = temporary / "dependencies"
            target.mkdir()
            for name, source in dep_paths.items():
                copy = target / dep_names[name]
                try:
                    os.link(source, copy)
                except OSError:
                    shutil.copyfile(source, copy)
                if _digest(copy) != dep_hashes[name]:
                    raise ValueError(f"Dependency copy failed SHA256 verification: {name}")

        def record(path: Path, digest: str) -> dict[str, Any]:
            result: dict[str, Any] = {
                "kind": variant, "backbone": key.backbone, "dataset": key.dataset,
                "horizon": key.horizon, "seed": key.seed, "exog": key.exog,
                "run": run_id, "source": str(path), "checkpoint": str(path),
                "sha256": digest, "A0_sha256": expected_a0,
                "dependencies": {name: str(dep) for name, dep in dep_paths.items()},
                "dependency_sha256": dep_hashes,
                "dependency_copies": {
                    name: str(path.parent / "dependencies" / dep_names[name])
                    for name in dep_paths
                } if materialize_dependencies else {},
                "missing_dependencies": [], "inference_ready": bool(inference_ready),
            }
            self._extra(result, extra)
            return result

        return self._create_checkpoint(
            self.variant_dir(key, run_id, variant), writer, record, populate,
        )

    def set_preferred_a0(
        self, key: ArtifactKey, run_id: str, *, sha256: str | None = None,
    ) -> ResolvedArtifact:
        """Update the mutable preferred entry from a verified immutable A0 run."""
        source = self.resolve_a0(key, run_id=run_id, sha256=sha256)
        destination = self.a0_dir(key, "preferred")
        with _file_lock(self.root / ".preferred.lock"):
            destination.mkdir(parents=True, exist_ok=True)
            temporary_checkpoint = destination / f".checkpoint.{uuid4().hex}.tmp"
            try:
                shutil.copyfile(source.checkpoint, temporary_checkpoint)
                if _digest(temporary_checkpoint) != source.sha256:
                    raise ValueError("Preferred A0 copy failed SHA256 verification")
                os.replace(temporary_checkpoint, destination / "checkpoint.pt")
            finally:
                temporary_checkpoint.unlink(missing_ok=True)
            preferred_record = dict(source.provenance)
            preferred_record["checkpoint"] = str(destination / "checkpoint.pt")
            _atomic_json(destination / "provenance.json", preferred_record)
        return self._record(destination / "checkpoint.pt", source.sha256)


__all__ = ["ArtifactKey", "ArtifactRegistry", "ResolvedArtifact", "CheckpointWriter"]
