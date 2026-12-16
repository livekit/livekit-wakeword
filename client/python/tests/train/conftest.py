"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from livekit.wakeword_train.config import WakeWordConfig


@pytest.fixture
def sample_config(tmp_path: Path) -> WakeWordConfig:
    """A config whose files all live under tmp_path."""
    return WakeWordConfig(
        wakeword="hey test",
        output_dir=tmp_path / "output",
        data_dir=tmp_path / "data",
    )


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch: pytest.MonkeyPatch) -> list[WakeWordConfig]:
    """setup's background downloads (noise, rooms, encoders: gigabytes): none in tests."""
    calls: list[WakeWordConfig] = []
    monkeypatch.setattr("livekit.wakeword_train.pipeline.prepare", calls.append)
    return calls
