from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent


def resolve_path(path: str | Path | None, *, default: Path | None = None) -> Path:
    if path is None:
        if default is None:
            raise ValueError("path is required when no default is provided")
        return default

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()

    packaged = PACKAGE_ROOT / candidate
    if packaged.exists():
        return packaged

    nested = PACKAGE_ROOT / "configs" / candidate.name
    if nested.exists():
        return nested

    repo = REPO_ROOT / candidate
    if repo.exists():
        return repo

    return (default if default is not None else (REPO_ROOT / candidate)).resolve()


def default_tracking_config() -> Path:
    return PACKAGE_ROOT / "configs" / "tracking.yaml"


def default_line_config() -> Path:
    return PACKAGE_ROOT / "configs" / "line_config.yaml"


def default_freshguard_config() -> Path:
    return PACKAGE_ROOT / "configs" / "freshguard.yaml"


def default_quality_mapping_config() -> Path:
    return PACKAGE_ROOT / "configs" / "quality_mapping.yaml"


def default_classifier_checkpoint() -> Path:
    return REPO_ROOT / "orange_classification" / "models" / "best_model.pth"
