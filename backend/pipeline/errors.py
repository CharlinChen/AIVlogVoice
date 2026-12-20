"""Errors shared across pipeline stages."""
from __future__ import annotations


class PipelineError(RuntimeError):
    """Failure in one named pipeline stage."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage
        self.message = message
