"""Dependency-free integration contracts; no DW05/Robometer model is loaded here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ActionPrefix:
    """A proposed command sequence, not an already-executed simulation trace.

    The adapter is responsible for validating action_space_id and step_seconds
    against the world model's training semantics. context_id should identify the
    exact shared initial observation/state and preprocessing configuration.
    """

    task: str
    seed: int
    program_sha256: str
    context_id: str
    observation_paths: tuple[Path, ...]
    initial_state: tuple[float, ...]
    actions: tuple[tuple[float, ...], ...]
    action_space_id: str
    step_seconds: float
    required_event: str


@dataclass(frozen=True)
class VideoPrediction:
    """Future-video artifact bound to the candidate and initial context.

    video_path points to a saved local video. A real adapter must explicitly
    convert the generator output to the scorer's RGB/range/frame requirements.
    No particular tensor format is silently assumed by this interface.
    """

    task: str
    seed: int
    program_sha256: str
    context_id: str
    video_path: Path
    duration_seconds: float
    model_revision: str


class WorldPredictor(Protocol):
    def predict(self, prefix: ActionPrefix) -> VideoPrediction:
        """Predict observations conditional on the supplied fixed action prefix."""
        ...


class VideoScorer(Protocol):
    def score(self, prediction: VideoPrediction, instruction: str) -> float:
        """Return a ranking signal, never a final environment-success verdict."""
        ...


class PredictionUnavailable(RuntimeError):
    """The optional backend cannot provide a trustworthy prediction/score."""


class DisabledPredictor:
    """Default backend. Failing explicitly prevents fabricated prediction scores."""

    def predict(self, prefix: ActionPrefix) -> VideoPrediction:
        raise PredictionUnavailable("DW05 is not connected or qualified; use ordinary environment validation.")


class DisabledScorer:
    def score(self, prediction: VideoPrediction, instruction: str) -> float:
        raise PredictionUnavailable("Robometer is not connected; no prediction score is available.")
