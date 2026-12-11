from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class ChoiceDimension:
    """One dimension of a ParameterSpace: a fixed, ordered set of allowed
    values.

    This single mechanism covers integers, discrete numeric choices, and
    categorical choices -- all three are "pick one of N options"
    underneath, so there is no need for three separate dimension types.
    """

    name: str
    choices: Sequence[Any]

    def __post_init__(self):
        if len(self.choices) == 0:
            raise ValueError(f"dimension {self.name!r} must have at least one choice")

    def decode(self, raw_value: float) -> Any:
        """Map a raw numeric value in [0, 1) to one of `choices`."""
        n = len(self.choices)
        index = int(raw_value * n)
        index = min(max(index, 0), n - 1)
        return self.choices[index]

    def encode(self, value: Any) -> float:
        """Inverse of decode: return a representative raw value (the
        midpoint of that choice's bucket) for a given choice."""
        index = list(self.choices).index(value)
        return (index + 0.5) / len(self.choices)


@dataclass(frozen=True)
class ContinuousDimension:
    """One dimension of a ParameterSpace with a genuinely continuous,
    real-valued domain: `decode` rescales linearly onto [low, high), with
    no bucketing/snapping -- unlike ChoiceDimension, no two distinct raw
    values in [0, 1) ever decode to the same output.

    No benchmark in this repo uses this yet (every existing ParameterSpace
    is built entirely from ChoiceDimension); this exists so a surrogate
    that wants to model dimension types natively (see
    src/surrogates/tpe.py) can be told a column is continuous explicitly
    rather than only inferring it from the absence of any type info.
    """

    name: str
    low: float
    high: float

    def __post_init__(self):
        if not self.low < self.high:
            raise ValueError(
                f"dimension {self.name!r}: low ({self.low}) must be < high ({self.high})"
            )

    def decode(self, raw_value: float) -> float:
        """Map a raw numeric value in [0, 1) linearly onto [low, high)."""
        return self.low + raw_value * (self.high - self.low)

    def encode(self, value: float) -> float:
        """Inverse of decode."""
        return (value - self.low) / (self.high - self.low)


@dataclass(frozen=True)
class IntegerDimension:
    """One dimension of a ParameterSpace: a bounded, contiguous range of
    integers [low, high] (inclusive).

    Encoded/decoded with the exact same floor-bucket mechanism
    ChoiceDimension uses over its `choices` list -- an integer range is
    just a ChoiceDimension over `range(low, high + 1)` with evenly spaced,
    already-ordered values, so bucketing raw [0, 1) space into
    `cardinality` equal-width buckets reproduces the same semantics
    without materializing the full choice list.
    """

    name: str
    low: int
    high: int

    def __post_init__(self):
        if not isinstance(self.low, int) or not isinstance(self.high, int):
            raise TypeError(
                f"dimension {self.name!r}: low/high must be int, got "
                f"{type(self.low).__name__}/{type(self.high).__name__}"
            )
        if not self.low <= self.high:
            raise ValueError(
                f"dimension {self.name!r}: low ({self.low}) must be <= high ({self.high})"
            )

    @property
    def cardinality(self) -> int:
        return self.high - self.low + 1

    def decode(self, raw_value: float) -> int:
        """Map a raw numeric value in [0, 1) to one integer in [low, high]."""
        n = self.cardinality
        index = int(raw_value * n)
        index = min(max(index, 0), n - 1)
        return self.low + index

    def encode(self, value: int) -> float:
        """Inverse of decode: the midpoint of that integer's bucket."""
        if not (self.low <= value <= self.high):
            raise ValueError(
                f"dimension {self.name!r}: value {value} outside [{self.low}, {self.high}]"
            )
        index = value - self.low
        return (index + 0.5) / self.cardinality


class ParameterSpace:
    """Canonical encoding/decoding between a raw numeric vector (what
    SearchSpace/surrogates see) and a decoded parameter dict (what
    objectives see).

    `bounds` is always the unit interval per dimension, since every
    ChoiceDimension's raw encoding lives in [0, 1) -- this is exactly what
    gets handed to the existing, unmodified SearchSpace.
    """

    def __init__(self, dimensions: list[ChoiceDimension]):
        if len(dimensions) == 0:
            raise ValueError("ParameterSpace needs at least one dimension")
        names = [d.name for d in dimensions]
        if len(set(names)) != len(names):
            raise ValueError(f"dimension names must be unique, got {names}")
        self.dimensions = dimensions

    @property
    def dim(self) -> int:
        return len(self.dimensions)

    @property
    def bounds(self) -> list[tuple[float, float]]:
        return [(0.0, 1.0)] * self.dim

    @property
    def total_configurations(self) -> int:
        """Size of the entire finite decoded configuration space -- the
        product of each dimension's choice count. Every ChoiceDimension
        has a finite, fixed choice list, so this is always a finite int.
        """
        total = 1
        for d in self.dimensions:
            total *= len(d.choices)
        return total

    def decode(self, x: np.ndarray) -> dict[str, Any]:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.dim:
            raise ValueError(f"expected a vector of length {self.dim}, got {x.shape[0]}")
        return {d.name: d.decode(v) for d, v in zip(self.dimensions, x)}

    def encode(self, params: dict[str, Any]) -> np.ndarray:
        missing = [d.name for d in self.dimensions if d.name not in params]
        if missing:
            raise ValueError(f"missing parameter(s) for encoding: {missing}")
        return np.array([d.encode(params[d.name]) for d in self.dimensions], dtype=float)
