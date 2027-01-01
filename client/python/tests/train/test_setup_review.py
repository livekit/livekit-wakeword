"""setup's samples and menu: listen before the full run, fix what sounds wrong (no network)."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from livekit.wakeword_train import cli, pipeline
from livekit.wakeword_train.config import WakeWordConfig, load_config
from livekit.wakeword_train.ui import UI


@pytest.fixture
def setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """setup without TTS: records the samples made and the configs generated with."""
    from livekit_wakeword_bench import PreviewClip

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("livekit.wakeword_train.config.CACHE", tmp_path / "cache")
    monkeypatch.setattr(pipeline, "check_environment", lambda cfg: [])
    seen: dict[str, list[Any]] = {"samples": [], "setup": []}

    def preview_speech(cfg: WakeWordConfig) -> list[PreviewClip]:
        seen["samples"].append(cfg)
        return [
            PreviewClip(tmp_path / "01.wav", "cartesia/sonic-3", "Katie", cfg.wakeword),
            PreviewClip(None, "rime/mistv3", "Astra", cfg.wakeword),  # failed
        ]

    monkeypatch.setattr(pipeline, "preview_speech", preview_speech)
    monkeypatch.setattr(
        pipeline,
        "run_setup",
        lambda cfg, eval=False, progress=None: seen["setup"].append(cfg) or [],
    )
    return seen


def answers(monkeypatch: pytest.MonkeyPatch, *script: Any) -> Iterator[Any]:
    """A person at the terminal giving `script` to the menus and text questions, in order."""
    it = iter(script)
    monkeypatch.setattr(
        cli, "_ui", lambda *a, **k: UI(Console(file=io.StringIO(), width=120), interactive=True)
    )
    monkeypatch.setattr(UI, "select", lambda self, q, choices, default: next(it))
    monkeypatch.setattr(UI, "ask", lambda self, q, default="", validate=None: next(it))
    return it


def test_without_a_terminal_setup_shows_samples_and_goes_on(
    setup_env: dict[str, list[Any]],
) -> None:
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey livekit"])
    assert r.exit_code == 0, r.output
    assert len(setup_env["samples"]) == 1 and len(setup_env["setup"]) == 1  # never blocks
    out = " ".join(r.output.split())
    assert "1 samples ready" in out and "file://" in out and "1 failed: Astra" in out
    assert "livekit" in out and "guessed: live + kit" in out  # the guess to check
    assert "Datasets ready" in out


def test_yes_skips_the_samples(setup_env: dict[str, list[Any]]) -> None:
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey livekit", "--yes"])
    assert r.exit_code == 0, r.output
    assert setup_env["samples"] == [] and len(setup_env["setup"]) == 1


def test_preview_only_generates_nothing(setup_env: dict[str, list[Any]]) -> None:
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey livekit", "--preview"])
    assert r.exit_code == 0, r.output
    assert len(setup_env["samples"]) == 1 and setup_env["setup"] == []
    assert "Samples ready" in r.output


def test_no_samples_when_the_speech_is_up_to_date(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "pending_sets", lambda cfg: {})
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey livekit"])
    assert r.exit_code == 0, r.output
    assert setup_env["samples"] == [] and len(setup_env["setup"]) == 1


def test_fixing_a_pronunciation_makes_new_samples(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(monkeypatch, "fix", "livekit", "L IH1 V | K IH2 T", "go")
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey livekit"])
    assert r.exit_code == 0, r.output
    saved = load_config("hey_livekit.yaml")
    assert saved.pronunciations == {"livekit": "L IH1 V | K IH2 T"}  # saved as soon as chosen
    first, second = setup_env["samples"]
    assert first.pronunciations == {} and second.pronunciations == saved.pronunciations
    assert setup_env["setup"] == [saved]  # generated with the fix


def test_typed_arpabet(setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    answers(monkeypatch, "fix", "livekit", "", "l ay1 v k ih0 t", "go")
    assert CliRunner().invoke(cli.app, ["setup", "-w", "hey livekit"]).exit_code == 0
    assert load_config("hey_livekit.yaml").pronunciations == {"livekit": "L AY1 V K IH0 T"}


def test_spelt_the_way_it_sounds(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(monkeypatch, "fix", "santa", "spell", "SAN-uh", "go")
    assert CliRunner().invoke(cli.app, ["setup", "-w", "hey santa"]).exit_code == 0
    assert load_config("hey_santa.yaml").pronunciations == {"santa": "S AE1 N AH0"}


def test_cancel_generates_nothing(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(monkeypatch, "cancel")
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey livekit"])
    assert r.exit_code == 0 and setup_env["setup"] == []


def test_other_languages_respell_and_name_lookalikes(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(monkeypatch, "fix", "你好小悦", "go", "你好小勒", "")
    r = CliRunner().invoke(cli.app, ["setup", "-w", "你好小乐", "-l", "zh"])
    assert r.exit_code == 0, r.output
    saved = load_config("你好小乐.yaml")
    assert saved.say == "你好小悦" and saved.hard_negatives == ["你好小勒"]
    assert [c.say for c in setup_env["samples"]] == [None, "你好小悦"]  # new samples
    assert setup_env["setup"] == [saved]


def test_another_reading_leaves_out_plain_text_voices(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(monkeypatch, "fix", "santa", "S AE1 N AH0", "go")  # no look-alike question in English
    assert CliRunner().invoke(cli.app, ["setup", "-w", "hey santa"]).exit_code == 0
    saved = load_config("hey_santa.yaml")
    assert saved.pronunciations == {"santa": "S AE1 N AH0"}
    assert list(pipeline._wanted(WakeWordConfig(wakeword="hey santa"))) == ["steered", "natural"]
    assert pipeline._wanted(saved) == {"steered": (1000, 500, 150)}  # they would say it their way


def test_say_is_not_for_english(setup_env: dict[str, list[Any]]) -> None:
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey robot", "--say", "hey row bot"])
    assert r.exit_code == 1 and "say is for languages other than English" in r.output


def test_samples_are_made_like_the_sets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The samples use exactly the settings generation will (same knobs per set)."""
    import livekit_wakeword_bench

    calls: list[tuple[Path, dict[str, Any]]] = []
    monkeypatch.setattr(pipeline, "_check_tts_access", lambda config: None)
    monkeypatch.setattr(
        livekit_wakeword_bench, "preview", lambda phrase, out, **kw: calls.append((out, kw)) or []
    )
    cfg = WakeWordConfig(wakeword="hey test", data_dir=tmp_path)
    pipeline.preview_speech(cfg)
    assert [out.name for out, _ in calls] == ["steered", "natural"]
    for out, kw in calls:
        n, plan = kw.pop("n"), kw.pop("plan")
        assert n == 4 and plan == cfg.plan and out.parent == pipeline.preview_dir(cfg)
        assert kw == pipeline._knobs(cfg, out.name, confusables=False)


def test_progress_without_a_terminal_logs_lines() -> None:
    out = io.StringIO()
    ui = UI(Console(file=out, width=100), interactive=False)
    with ui.progress(str.upper) as progress:
        for i in range(101):
            progress("steered tts", i, 100)
        progress("calibrate", 0, 0)
    lines = [x for x in out.getvalue().splitlines() if x.strip("│ ")]
    assert lines == [
        "│  STEERED TTS  0/100",
        "│  STEERED TTS  25/100",
        "│  STEERED TTS  50/100",
        "│  STEERED TTS  75/100",
        "│  STEERED TTS  100/100",
        "│  CALIBRATE",
    ]
    assert ui.select("?", [("a", 1)], default=1) == 1 and ui.ask("?") is None  # never asks


@pytest.mark.parametrize("where", ["menu", "generation"])
def test_ctrl_c_stops_everywhere(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    def interrupt(*a: object, **k: object) -> None:
        raise KeyboardInterrupt

    answers(monkeypatch, "fix")  # then Ctrl+C at "Which word sounds wrong?"
    if where == "menu":
        monkeypatch.setattr(UI, "select", lambda self, q, c, default: interrupt() or "fix")
    else:
        monkeypatch.setattr(UI, "select", lambda self, q, c, default: "go")
        monkeypatch.setattr(pipeline, "run_setup", interrupt)
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey santa"])
    assert r.exit_code == 130 and setup_env["setup"] == []


def test_downloads_start_before_the_samples_and_finish_before_generating(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from livekit.wakeword_train import pipeline

    order: list[str] = []
    started, release = threading.Event(), threading.Event()

    def prepare(cfg: Any, progress: Any = None) -> None:
        started.set()
        release.wait(5)
        order.append("downloaded")

    def samples(cfg: Any, n: int = 8) -> list[Any]:
        assert started.wait(5)  # already downloading while the samples are made
        order.append("samples")
        release.set()
        return []

    monkeypatch.setattr(pipeline, "prepare", prepare)
    monkeypatch.setattr(pipeline, "preview_speech", samples)
    run_setup = pipeline.run_setup
    monkeypatch.setattr(
        pipeline,
        "run_setup",
        lambda *a, **k: order.append("generate") or run_setup(*a, **k),
    )
    answers(monkeypatch, "go")
    assert CliRunner().invoke(cli.app, ["setup", "-w", "hey santa"]).exit_code == 0
    assert order == ["samples", "downloaded", "generate"]


def test_failed_downloads_are_left_to_generation(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.wakeword_train import pipeline

    def prepare(cfg: Any, progress: Any = None) -> None:
        raise OSError("network down")

    monkeypatch.setattr(pipeline, "prepare", prepare)
    result = CliRunner().invoke(cli.app, ["setup", "-w", "hey santa", "--yes"])
    assert result.exit_code == 0 and "network down" not in result.output


def test_spell_and_arpabet_prompts_go_back_when_empty(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(monkeypatch, "fix", "santa", "spell", "", "fix", "santa", "", "", "go")
    assert CliRunner().invoke(cli.app, ["setup", "-w", "hey santa"]).exit_code == 0
    assert load_config("hey_santa.yaml").pronunciations == {}  # nothing changed
    assert len(setup_env["samples"]) == 1


def test_a_fix_replaces_a_word_whatever_its_case(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    Path("hey_santa.yaml").write_text(
        "wakeword: hey santa\npronunciations:\n  Santa: S AE1 N T AH0\n"
    )
    answers(monkeypatch, "fix", "santa", "spell", "SAN-uh", "go")
    assert CliRunner().invoke(cli.app, ["setup", "-w", "hey santa"]).exit_code == 0
    assert load_config("hey_santa.yaml").pronunciations == {"santa": "S AE1 N AH0"}


def test_hints_keep_the_config_file(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    args = ["setup", "-w", "hey santa", "-c", "mine.yaml", "--yes"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0 and "train -c mine.yaml" in result.output
    assert load_config("mine.yaml").wakeword == "hey santa"
    missing = CliRunner().invoke(cli.app, ["train", "-c", "nope.yaml"])
    assert missing.exit_code == 1 and "no config at nope.yaml" in missing.output
    Path("bad.yaml").write_text("wakeword: [")
    bad = CliRunner().invoke(cli.app, ["train", "-c", "bad.yaml"])
    assert bad.exit_code == 1 and "not valid YAML" in bad.output


def test_setup_warns_without_the_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """--yes and the Python API skip the samples, not the advice."""
    monkeypatch.setattr("livekit.wakeword_train.config.CACHE", tmp_path)
    monkeypatch.setattr(pipeline, "check_environment", lambda cfg: [])
    monkeypatch.setattr("livekit.wakeword_train.encoders.encoder_dir", lambda tier: tmp_path)
    monkeypatch.setattr(pipeline, "_generate", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "train_datasets", lambda cfg: [])
    cfg = WakeWordConfig(wakeword="hola santa", language="es", data_dir=tmp_path)
    pipeline.run_setup(cfg)
    assert "close-sounding" in caplog.text


def test_an_unexpected_error_is_one_line_not_a_traceback(
    setup_env: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(cfg: Any, eval: bool = False, progress: Any = None) -> None:
        raise KeyError("boom")

    monkeypatch.setattr(pipeline, "run_setup", broken)
    result = CliRunner().invoke(cli.app, ["setup", "-w", "hey santa", "--yes"])
    assert result.exit_code == 1 and "Unexpected error: KeyError: 'boom'" in result.output
    assert "Traceback" not in result.output and "-v" in result.output
