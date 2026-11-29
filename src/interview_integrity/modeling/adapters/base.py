"""Shared adapter contract.

An adapter bundles a *feature-extractor schema* together with *preprocessing*
and a *classifier*; the three are versioned and loaded as a unit. The reported
audio LR and SVM differ in classifier AND feature extraction, so their bundles
are separate adapter types and must never be mixed.

Bundles are expected to live on disk as a two-file pair next to each other:

    <bundle_dir>/metadata.json   # plain JSON; validated BEFORE any pickle load
    <bundle_dir>/model.pkl       # trusted, locally produced pickle

Metadata is validated against the expected bundle name, schema version, and
feature-name tuple before the pickle is opened.

TRUST MODEL -- read this before adding a loader.

``metadata.json`` and a matching SHA-256 establish *integrity* (the bytes are the
bytes we recorded) and nothing more. Anyone who can write ``model.pkl`` can write
``metadata.json`` and recompute the digest, so neither proves *provenance*.
``pickle.load`` executes arbitrary code, so provenance is the only thing that
matters for safety.

Therefore a bundle is loadable only when it sits under a root the operator has
explicitly declared trusted -- see ``trusted_roots`` / ``TRUSTED_ROOTS_ENV``.
There is no default trusted root: an unconfigured install can load nothing, which
is the safe failure. Never add a fallback that trusts the current directory, a
download cache, or a path that arrives over the API.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence


class AdapterError(Exception):
    """Base class for adapter errors."""


class ArtifactMissingError(AdapterError):
    """Raised when a required artifact file or directory is not present."""


class AdapterSchemaError(AdapterError):
    """Raised when a bundle's declared schema does not match the adapter."""


class UntrustedArtifactError(AdapterError):
    """Raised when a bundle is not under an explicitly trusted root, or lacks metadata."""


@dataclass(frozen=True)
class BundleMetadata:
    """Plain, JSON-serialisable description of a trained artifact."""

    bundle_name: str
    schema_version: int
    feature_names: tuple[str, ...]
    label_mapping: dict[str, int]
    classifier: str
    score_type: str
    trained_at: str
    sklearn_version: str
    numpy_version: str
    training_dataset: str
    training_rows: int
    training_participants: int | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "bundle_name": self.bundle_name,
            "schema_version": self.schema_version,
            "feature_names": list(self.feature_names),
            "label_mapping": dict(self.label_mapping),
            "classifier": self.classifier,
            "score_type": self.score_type,
            "trained_at": self.trained_at,
            "sklearn_version": self.sklearn_version,
            "numpy_version": self.numpy_version,
            "training_dataset": self.training_dataset,
            "training_rows": self.training_rows,
            "training_participants": self.training_participants,
            "notes": self.notes,
            "extra": dict(self.extra),
        }
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BundleMetadata":
        required = {
            "bundle_name", "schema_version", "feature_names", "label_mapping",
            "classifier", "score_type", "trained_at", "sklearn_version",
            "numpy_version", "training_dataset", "training_rows",
        }
        missing = required - data.keys()
        if missing:
            raise AdapterSchemaError(f"metadata missing required fields: {sorted(missing)}")
        return cls(
            bundle_name=str(data["bundle_name"]),
            schema_version=int(data["schema_version"]),
            feature_names=tuple(data["feature_names"]),
            label_mapping=dict(data["label_mapping"]),
            classifier=str(data["classifier"]),
            score_type=str(data["score_type"]),
            trained_at=str(data["trained_at"]),
            sklearn_version=str(data["sklearn_version"]),
            numpy_version=str(data["numpy_version"]),
            training_dataset=str(data["training_dataset"]),
            training_rows=int(data["training_rows"]),
            training_participants=data.get("training_participants"),
            notes=str(data.get("notes", "")),
            extra=dict(data.get("extra", {})),
        )


@dataclass(frozen=True)
class Prediction:
    """A single scored input.

    `status` is `"scored"` when the model produced output, otherwise an adapter
    specific abstention code (e.g. `"too_short"`, `"over_token_limit"`,
    `"insufficient_speech"`). When `status != "scored"` the score is `None`.
    """

    status: str
    score: float | None
    label: str | None
    extras: dict[str, Any] = field(default_factory=dict)


class Adapter(Protocol):
    """Shared load/score surface for every adapter type."""

    bundle_name: str

    def load(self, bundle_dir: Path) -> None:  # pragma: no cover - protocol
        ...

    def is_ready(self) -> bool:  # pragma: no cover - protocol
        ...


TRUSTED_ROOTS_ENV = "INTERVIEW_INTEGRITY_TRUSTED_MODEL_ROOTS"


def configured_trusted_roots(env: "Mapping[str, str] | None" = None) -> tuple[Path, ...]:
    """Trusted artifact roots from the environment (os.pathsep separated).

    Empty by default. An install that has not declared a root can load no pickles.
    """
    import os

    raw = (os.environ if env is None else env).get(TRUSTED_ROOTS_ENV, "")
    roots = []
    for part in raw.split(os.pathsep):
        part = part.strip()
        if part:
            roots.append(Path(part).expanduser().resolve())
    return tuple(roots)


def assert_trusted(bundle_dir: Path, trusted_roots: "Sequence[Path] | None") -> Path:
    """Resolve ``bundle_dir`` and require it to live under a declared trusted root.

    Resolution happens first so symlinks and ``..`` cannot escape a trusted root.
    """
    resolved = Path(bundle_dir).expanduser().resolve()
    roots = tuple(trusted_roots) if trusted_roots is not None else configured_trusted_roots()
    if not roots:
        raise UntrustedArtifactError(
            f"no trusted model roots configured; refusing to deserialize {resolved}. "
            f"Set {TRUSTED_ROOTS_ENV} or pass trusted_roots= explicitly."
        )
    for root in roots:
        root = Path(root).expanduser().resolve()
        if resolved == root or root in resolved.parents:
            return resolved
    raise UntrustedArtifactError(
        f"{resolved} is not under a trusted model root ({[str(r) for r in roots]}); "
        "refusing to deserialize it"
    )


def read_metadata(bundle_dir: Path, *, expected_bundle_name: str,
                  expected_schema_version: int,
                  trusted_roots: "Sequence[Path] | None" = None) -> BundleMetadata:
    """Read `metadata.json` and validate the trust gate.

    This is intentionally performed before any pickle is opened. If the file
    is absent, malformed, or declares a different bundle, we refuse to touch
    the pickle at all.
    """
    # Provenance gate FIRST: never touch a path we are not allowed to deserialize.
    bundle_dir = assert_trusted(bundle_dir, trusted_roots)
    if not bundle_dir.exists() or not bundle_dir.is_dir():
        raise ArtifactMissingError(f"bundle directory not found: {bundle_dir}")
    meta_path = bundle_dir / "metadata.json"
    model_path = bundle_dir / "model.pkl"
    if not meta_path.exists():
        raise UntrustedArtifactError(
            f"metadata.json missing in {bundle_dir}; refusing to load untrusted pickle"
        )
    if not model_path.exists():
        raise ArtifactMissingError(f"model.pkl missing in {bundle_dir}")
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UntrustedArtifactError(f"metadata.json is unreadable: {exc}") from exc
    metadata = BundleMetadata.from_dict(payload)
    if metadata.bundle_name != expected_bundle_name:
        raise AdapterSchemaError(
            f"bundle_name mismatch: expected {expected_bundle_name!r}, "
            f"found {metadata.bundle_name!r}"
        )
    if metadata.schema_version != expected_schema_version:
        raise AdapterSchemaError(
            f"schema_version mismatch for {expected_bundle_name}: expected "
            f"{expected_schema_version}, found {metadata.schema_version}"
        )
    return metadata


def pickle_sha256(path: Path) -> str:
    """SHA-256 of a bundle file, for integrity records and logs.

    This detects accidental corruption or a swapped file between runs. It does NOT
    establish that the artifact came from a trusted source -- see the module
    docstring -- so never gate a pickle load on a digest alone.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
