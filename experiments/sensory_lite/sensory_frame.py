from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass
class SensoryFrame:
    modality: str
    timestamp_s: float
    frame: str
    data: Any
    units: str | None = None
    source: str = "isaac-radeon"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.modality = str(self.modality).strip()
        self.frame = str(self.frame).strip()
        self.source = str(self.source).strip()
        self.timestamp_s = float(self.timestamp_s)
        if not self.modality:
            raise ValueError("modality must be non-empty")
        if not self.frame:
            raise ValueError("frame must be non-empty")
        if not self.source:
            raise ValueError("source must be non-empty")
        if not math.isfinite(self.timestamp_s) or self.timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and >= 0")
        if self.units is not None:
            self.units = str(self.units)
        self.metadata = dict(self.metadata)

    def to_dict(self):
        return {
            "modality": self.modality,
            "timestamp_s": self.timestamp_s,
            "frame": self.frame,
            "data": self.data,
            "units": self.units,
            "source": self.source,
            "metadata": dict(self.metadata),
        }
