"""Dataset registry: ``get_dataset(name, **kwargs)``."""

from __future__ import annotations

from .base import Dataset
from .beaver import BeaverDataset
from .bird import BirdDataset
from .spider2_lite import Spider2LiteDataset

_REGISTRY = {
    "beaver": BeaverDataset,
    "bird": BirdDataset,
    "spider2_lite": Spider2LiteDataset,
}


def get_dataset(name: str, **kwargs) -> Dataset:
    """Return an instance of the registered dataset ``name``; raise ValueError if unknown."""
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown dataset '{name}'; known: {sorted(_REGISTRY)}")
    return cls(**kwargs)


__all__ = ["Dataset", "BeaverDataset", "BirdDataset", "Spider2LiteDataset", "get_dataset"]
