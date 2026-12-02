"""Sycophancy Dial: Inference-time activation steering via middle-band linear probes."""

from sycophancy_dial.config import DialConfig, resolve_device, resolve_dtype
from sycophancy_dial.engine import SycophancyDialEngine
from sycophancy_dial.steering import (
    BandArtifact,
    MultiLayerSteeringContext,
    ProbeTelemetryContext,
    load_band_artifact,
    make_band_spec,
)

__version__ = "0.1.0"

__all__ = [
    "BandArtifact",
    "DialConfig",
    "MultiLayerSteeringContext",
    "ProbeTelemetryContext",
    "SycophancyDialEngine",
    "__version__",
    "load_band_artifact",
    "make_band_spec",
    "resolve_device",
    "resolve_dtype",
]
