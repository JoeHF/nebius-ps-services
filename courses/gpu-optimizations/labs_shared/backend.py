"""Device-backend interface used by the shared lab cores."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable


class Backend(ABC):
    """The accelerator-specific operations needed by a shared lab core."""

    name: str
    device: str
    event_field: str
    profile_range_field: str
    profiler_table_field: str
    external_profiler_message: str
    compile_backend: str

    @abstractmethod
    def load_torch(self) -> Any:
        """Import and return the torch package, including the backend plugin."""

    @abstractmethod
    def require_environment(self, torch: Any) -> dict[str, Any]:
        """Validate the allocated accelerator and return its environment metadata."""

    @abstractmethod
    def seed_everything(self, torch: Any, seed: int) -> None:
        """Seed CPU and accelerator random number generators."""

    @abstractmethod
    def synchronize(self, torch: Any) -> None:
        """Wait for all work on the current accelerator device."""

    @abstractmethod
    def times_ms(
        self,
        torch: Any,
        operation: Callable[[], Any],
        *,
        warmup: int,
        iterations: int,
    ) -> list[float]:
        """Return per-iteration accelerator event times in milliseconds."""

    @abstractmethod
    def write_result(
        self,
        args: Any,
        *,
        lab_id: str,
        environment: dict[str, Any],
        measurements: dict[str, Any],
        correctness: dict[str, Any],
    ) -> Path:
        """Write the result JSON with the platform's provenance rules."""

    @abstractmethod
    def profile_range(self, torch: Any, name: str) -> Any:
        """Return a labeled range context manager."""

    @abstractmethod
    def profile_context(
        self,
        torch: Any,
        *,
        record_shapes: bool,
        profile_memory: bool,
    ) -> Any:
        """Return a profiler context manager for this accelerator."""

    @abstractmethod
    def profiler_step(self, profiler: Any) -> None:
        """Advance a profiler cycle when the backend supports stepping."""

    @abstractmethod
    def profiler_summary(self, profiler: Any) -> str:
        """Return a short profile summary for the result record."""

    @abstractmethod
    def compile_function(
        self, torch: Any, function: Callable[[], Any]
    ) -> Callable[[], Any]:
        """Return an accelerator-appropriate compiled callable."""
