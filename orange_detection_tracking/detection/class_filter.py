from __future__ import annotations

from typing import Any, Iterable, Mapping


def iter_class_names(names: Mapping[Any, Any] | Iterable[Any]) -> Iterable[tuple[int, str]]:
    if isinstance(names, Mapping):
        for index, name in names.items():
            yield int(index), str(name)
        return
    for index, name in enumerate(names):
        yield index, str(name)


def resolve_target_class_index(names: Mapping[Any, Any] | Iterable[Any], target: str = "orange") -> int:
    expected = target.strip().lower()
    matches = [index for index, name in iter_class_names(names) if name.strip().lower() == expected]
    if not matches:
        available = [name for _, name in iter_class_names(names)]
        raise RuntimeError(f"Class {target!r} was not found in model.names={available}")
    return matches[0]


def keep_class(class_id: int | None, allowed: Iterable[int] | None) -> bool:
    if allowed is None:
        return True
    if class_id is None:
        return False
    return int(class_id) in {int(value) for value in allowed}
