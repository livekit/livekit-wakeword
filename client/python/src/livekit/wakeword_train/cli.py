"""`livekit-wakeword` CLI: setup, train, eval, listen."""

from __future__ import annotations

import json
import logging
import os
import shlex
import threading
import traceback
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from rich.console import Console
from rich.markup import escape

from .ui import UI

if TYPE_CHECKING:
    from livekit_wakeword_bench import PreviewClip

    from .config import WakeWordConfig

app = typer.Typer(
    name="livekit-wakeword",
    help="Type a wake word, get a streaming model.",
    no_args_is_help=True,
)
logger = logging.getLogger("livekit.wakeword_train")


class Kind(StrEnum):
    standard = "standard"
    micro = "micro"


class Plan(StrEnum):
    build = "build"
    ship = "ship"
    scale = "scale"


def _version(value: bool) -> None:
    if value:
        from importlib.metadata import version

        Console().print(f"livekit-wakeword {version('livekit-wakeword')}")
        raise typer.Exit()


_VERBOSE = False


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version and exit."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Also show progress logs."),
) -> None:
    """Type a wake word, get a streaming model."""
    global _VERBOSE
    _VERBOSE = verbose
    if not verbose:  # other libraries' bars (downloads, tqdm) would draw over the UI's
        os.environ.setdefault("TQDM_DISABLE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _ui(console: Console | None = None, interactive: bool | None = None) -> UI:
    """The command's UI, with logs (warnings, or everything with --verbose) printed through its
    console so they do not tear progress bars."""
    ui = UI(console, interactive)
    ui.verbose = _VERBOSE
    logging.basicConfig(
        level=logging.INFO if _VERBOSE else logging.WARNING,
        format="%(message)s",
        handlers=[_ToUI(ui)],
        force=True,
    )
    for handler in logging.getLogger().handlers:  # background work must not tear a menu
        handler.addFilter(lambda r: _VERBOSE or r.threadName != _BACKGROUND)
    # other libraries' notices ("unauthenticated requests to the HF Hub") only with --verbose;
    # Python warnings go through logging so they cannot tear the loading line either
    logging.captureWarnings(True)
    quiet = logging.INFO if _VERBOSE else logging.ERROR
    for noisy in ("py.warnings", "httpx", "httpx2", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(quiet)
    logging.getLogger("livekit.agents").setLevel(logging.WARNING if _VERBOSE else logging.ERROR)
    if not _VERBOSE:  # huggingface_hub sets its own level on import, and prints server notices
        from huggingface_hub.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # type: ignore[no-untyped-call]
    return ui


class _ToUI(logging.Handler):
    """Log records as UI lines: warnings as ▲ steps, the rest (--verbose) as dim lines."""

    def __init__(self, ui: UI) -> None:
        super().__init__()
        self.ui = ui

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = record.getMessage()
            if record.exc_info and _VERBOSE:
                text += "\n" + "".join(traceback.format_exception(*record.exc_info))
            if record.levelno >= logging.WARNING:
                self.ui.warn(text)
            else:
                self.ui.note(text)
        except Exception:
            self.handleError(record)


_BACKGROUND = "lkw-background"


def _in_background(fn: Callable[..., object], *args: object) -> threading.Thread:
    """Start `fn(*args)` in a daemon thread whose logs stay hidden (unless --verbose). Its errors
    are dropped: the foreground step that needs the work does it again and reports them."""

    def run() -> None:
        try:
            fn(*args)
        except Exception:
            logging.getLogger(__name__).debug("background %s failed", fn.__name__, exc_info=True)

    thread = threading.Thread(target=run, name=_BACKGROUND, daemon=True)
    thread.start()
    return thread


def _fail(ui: UI, message: str) -> typer.Exit:
    ui.fail(message)
    return typer.Exit(1)


WAKEWORD = typer.Option(None, "--wakeword", "-w", help='The wake phrase, e.g. "hey livekit"')
CONFIG = typer.Option(
    None, "--config", "-c", hidden=True, help="Config YAML (default: <name>.yaml)"
)


def _config(
    ui: UI, wakeword: str | None, config_path: Path | None, **overrides: object
) -> WakeWordConfig:
    """--config, else <name>.yaml if present, else the defaults; plus CLI overrides (validated
    like the YAML, so e.g. `--steps 0` is refused here rather than failing mid-training)."""
    from pydantic import ValidationError

    from .config import WakeWordConfig, default_config_path, load_config

    if config_path is None and wakeword and default_config_path(wakeword).exists():
        config_path = default_config_path(wakeword)
    import yaml

    if config_path is not None and not Path(config_path).exists():
        if not wakeword:
            raise _fail(ui, f"no config at {config_path}")
        config_path = None  # a new config: setup writes it there
    try:
        if config_path is not None:
            cfg = load_config(config_path)
            if wakeword and wakeword != cfg.wakeword:
                raise typer.BadParameter(f"{config_path} is for {cfg.wakeword!r}, not {wakeword!r}")
        elif wakeword:
            cfg = WakeWordConfig(wakeword=wakeword)
        else:
            raise typer.BadParameter("give --wakeword (or --config)")
        changes = {k: v for k, v in overrides.items() if v is not None}
        return with_changes(cfg, **changes) if changes else cfg
    except ValidationError as e:
        where = f" in {config_path}" if config_path is not None else ""
        raise _fail(ui, f"invalid settings{where}: {_problems(e)}") from None
    except yaml.YAMLError as e:
        raise _fail(ui, f"{config_path} is not valid YAML: {e}") from None


def _problems(e: Any) -> str:
    return "; ".join(
        f"{'.'.join(map(str, err['loc'])) or 'config'}: "
        + str(err["msg"]).removeprefix("Value error, ")
        for err in e.errors()
    )


def with_changes(cfg: WakeWordConfig, **changes: object) -> WakeWordConfig:
    """`cfg` with `changes`, validated (`model_copy(update=...)` would skip validation)."""
    return type(cfg).model_validate({**cfg.model_dump(), **changes})


# --------------------------------------------------------------------------------------- setup

_SETS = {"steered": "training speech", "natural": "plain-text speech", "test": "test set"}


def _generation_label(stage: str) -> str:
    """ "steered tts" -> "Synthesizing training speech"."""
    if stage == "download":
        return "Downloading noise and rooms (first run only, about 3 GB)"
    kind, _, what = stage.partition(" ")
    verb = "Synthesizing" if what == "tts" else "Mixing"
    return f"{verb} {_SETS.get(kind, kind)}"


@app.command()
def setup(
    wakeword: str | None = WAKEWORD,
    config_path: Path | None = CONFIG,
    language: str | None = typer.Option(None, "--language", "-l", help="Language of the phrase"),
    plan: Plan | None = typer.Option(
        None,
        "--plan",
        help="LiveKit plan, sets TTS concurrency: build (5) / ship (20) / scale (50)",
    ),
    concurrency: int | None = typer.Option(
        None, "--concurrency", help="Concurrent TTS requests (overrides --plan, e.g. enterprise)"
    ),
    clips: float | None = typer.Option(
        None,
        "--clips",
        min=0.1,
        help="Generate N times the default clips (more speech, better calibration)",
    ),
    eval: bool = typer.Option(False, "--eval", help="Also generate the test set for `eval`"),
    pronounce: list[str] | None = typer.Option(
        None,
        "--pronounce",
        help='ARPAbet for an English word, e.g. "zork=Z AO1 R K" (repeatable)',
    ),
    say: str | None = typer.Option(
        None,
        "--say",
        help="Languages other than English: what the voices say, spelt the way it sounds "
        '(e.g. "hola laivkit"); the phrase stays. "" clears it',
    ),
    hard_negative: list[str] | None = typer.Option(
        None,
        "--hard-negative",
        help='A close-sounding phrase the model must not fire on, e.g. "hey rabbit" or "喂小机" '
        "(repeatable; added to the config; English also gets its own)",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Generate without asking"),
    preview_only: bool = typer.Option(
        False, "--preview", help="Only make the samples to listen to, then stop"
    ),
) -> None:
    """Write the config (<name>.yaml), let you listen to samples, then generate the datasets."""
    from pydantic import ValidationError

    from .config import WakeWordConfig, default_config_path
    from .pipeline import SetupError, check_environment, pending_sets, prepare, run_setup

    ui = _ui()
    counts: dict[str, int] = {}
    if clips is not None:  # a multiple of the default clip counts
        fields = WakeWordConfig.model_fields
        counts = {
            k: max(1, round(int(fields[k].default) * clips))
            for k in ("n_positive", "n_confusable", "n_sentence")
        }
    words: dict[str, str] = {}
    for item in pronounce or []:
        word, sep, arpabet = item.partition("=")
        if not sep or not word.strip() or not arpabet.strip():
            raise typer.BadParameter('--pronounce takes WORD=ARPABET, e.g. "zork=Z AO1 R K"')
        words[word.strip().lower()] = arpabet.strip()
    cfg = _config(
        ui,
        wakeword,
        config_path,
        language=language,
        plan=plan.value if plan else None,
        concurrency=concurrency,
        **counts,
    )
    try:
        if words:
            cfg = with_changes(cfg, pronunciations={**cfg.pronunciations, **words})
        if say is not None:
            cfg = with_changes(cfg, say=say.strip() or None)
        if hard_negative:
            cfg = with_changes(cfg, hard_negatives=[*cfg.hard_negatives, *hard_negative])
    except ValidationError as e:
        raise _fail(ui, _problems(e)) from None
    with ui.session("livekit-wakeword setup"):
        problems = check_environment(cfg)  # before writing anything
        if problems:
            raise _fail(ui, "cannot set up:\n  - " + "\n  - ".join(problems))
        path = Path(config_path or default_config_path(cfg.wakeword))
        changed = words or hard_negative or say is not None
        if (
            not path.exists()
            or changed
            or any(v is not None for v in (language, plan, concurrency, clips))
        ):
            cfg.save(path)
        ui.step(
            "Wake word",
            f"[bold]{escape(cfg.wakeword)}[/] · {escape(cfg.language)}",
            f"[dim]settings in {escape(str(path))}[/]",
        )
        # downloads while the samples are made and listened to
        ready, downloaded = None, dict[str, tuple[str, int, int]]()
        if not preview_only and (eval or pending_sets(cfg)):
            ready = _in_background(prepare, cfg, lambda *n: downloaded.update(now=n))
        try:
            if preview_only or (pending_sets(cfg) and not yes):
                cfg = _review(ui, cfg, path, preview_only)
            with ui.progress(_generation_label) as progress:
                while ready is not None and ready.is_alive():  # the background download's count
                    if "now" in downloaded:
                        progress(*downloaded["now"])
                    ready.join(0.2)
                if "now" in downloaded:
                    progress(*downloaded["now"])
                run_setup(cfg, eval=eval, progress=progress)
        except SetupError as e:
            raise _fail(ui, str(e)) from None
        ui.done(
            "Datasets ready",
            f"Next: [bold]livekit-wakeword train {escape(_args(cfg, path))}[/]",
        )


def _args(cfg: WakeWordConfig, path: Path) -> str:
    """The arguments that name this config again: -w, or -c for a config file elsewhere."""
    from .config import default_config_path

    if Path(path).resolve() == Path(default_config_path(cfg.wakeword)).resolve():
        return f"-w {shlex.quote(cfg.wakeword)}"
    return f"-c {shlex.quote(str(path))}"


def _review(ui: UI, cfg: WakeWordConfig, path: Path, preview_only: bool) -> WakeWordConfig:
    """Samples to listen to, then (at a terminal) fix how the phrase is said until it sounds
    right; every change is saved to `path`. Returns the config to generate with; exits when
    cancelled or with `preview_only`."""
    from .pipeline import pending_clips, phoneme_steered, preview_speech

    stale = True
    while True:
        if stale:
            with ui.status("Making samples to listen to"):
                clips = preview_speech(cfg)
            _show_samples(ui, cfg, clips)
            stale = False
        if preview_only:
            ui.done(
                "Samples ready",
                "Generate when they sound right: "
                f"[bold]livekit-wakeword setup {escape(_args(cfg, path))}[/]",
            )
            raise typer.Exit()
        choice = ui.select(
            "How do the samples sound?",
            [
                (
                    f"Right, generate the full dataset ({pending:,} clips)"
                    if (pending := pending_clips(cfg))
                    else "Right, use the dataset already made",
                    "go",
                ),
                ("Wrong, fix how it's said", "fix"),
                ("Cancel", "cancel"),
            ],
            default="go",
        )
        if choice == "go":
            return _ask_lookalikes(ui, cfg, path)
        if choice == "cancel":
            ui.done(
                "Nothing generated",
                f"Your settings are in {escape(str(path))}; run setup again when ready.",
            )
            raise typer.Exit()
        new = _fix_pronunciation(ui, cfg) if phoneme_steered(cfg) else _respell(ui, cfg)
        if new is not None and new != cfg:
            cfg = new
            cfg.save(path)
            stale = True
            ui.step(f"Saved to {escape(str(path))}")


def _show_samples(ui: UI, cfg: WakeWordConfig, clips: list[PreviewClip]) -> None:
    from livekit_wakeword_bench.phonemes import read_phrase

    from .pipeline import phoneme_steered, preview_dir

    if phoneme_steered(cfg):
        rows = []
        for r in read_phrase(cfg.wakeword, cfg.pronunciations):
            if r.source == "compound":
                note = f"[yellow]▲ guessed: {' + '.join(r.parts)}, please check[/]"
            elif r.source == "given":
                note = "[dim]yours[/]"
            else:
                note = (
                    "[dim]dictionary" + (", has other readings" if r.alternatives else "") + "[/]"
                )
            arpabet = " ".join((r.arpabet or "?").replace("|", " ").split())
            rows.append((r.word, f"/{r.ipa or '?'}/", arpabet, note))
        widths = [max(len(row[k]) for row in rows) for k in range(3)]
        lines = [
            f"{w:<{widths[0]}}  {ipa:<{widths[1]}}  [dim]{a:<{widths[2]}}[/]  {note}"
            for w, ipa, a, note in rows
        ]
        ui.step("Pronunciation", *lines)
    else:
        said = escape(cfg.say or cfg.wakeword)
        ui.step(
            "The voices read" + (" your spelling" if cfg.say else ""),
            f'[bold]"{said}"[/] as written: listen for stress, ambiguous spellings and names',
        )
    made = [c for c in clips if c.path is not None]
    models = sorted({c.model.split("/")[0] for c in clips})
    lines = [preview_dir(cfg).resolve().as_uri(), f"[dim]{', '.join(models)}[/]"]
    failed = [c for c in clips if c.path is None]
    if failed:
        lines.append(f"[yellow]{len(failed)} failed: {', '.join(c.voice for c in failed)}[/]")
    ui.step(f"{len(made)} samples ready, have a listen", *lines)
    if len(models) == 1:
        ui.warn(
            f"Only {models[0]} speaks {cfg.language!r}: the model hears little voice variety, so "
            "test it with real speakers"
        )


def _fix_pronunciation(ui: UI, cfg: WakeWordConfig) -> WakeWordConfig | None:
    """English: pick how a word sounds (another reading, a respelling, or ARPAbet)."""
    from livekit_wakeword_bench.phonemes import read_phrase, respell, to_ipa, validate_arpabet

    readings = read_phrase(cfg.wakeword, cfg.pronunciations)
    r = readings[0]
    if len(readings) > 1:
        unsure = next((x for x in readings if x.source != "dictionary" or x.alternatives), r)
        word = ui.select(
            "Which word sounds wrong?",
            [(f"{x.word}  /{x.ipa or '?'}/", x.word) for x in readings],
            default=unsure.word,
        )
        r = next(x for x in readings if x.word == word)
    choices: list[tuple[str, str]] = []
    if r.arpabet:
        choices.append((f"/{r.ipa}/  {r.arpabet}  (now)", r.arpabet))
    for alt in r.alternatives:
        choices.append((f"/{to_ipa(alt.replace('|', ' ').split())}/  {alt}", alt))
    choices.append(("Spell it the way it sounds…", "spell"))
    choices.append(("Type it in ARPAbet…", ""))
    picked = ui.select(f'How should "{r.word}" sound?', choices, default=r.arpabet or "")
    if picked == "spell":
        spelt = ui.ask(
            f'Spell "{r.word}" the way it sounds: one vowel sound per syllable, the stressed one '
            "in CAPS, e.g. SAN-tuh (Enter to go back)",
            validate=lambda t: (
                None
                if not t.strip() or respell(t)
                else 'one vowel sound per syllable, "-" between them, e.g. SAN-tuh'
            ),
        )
        if not spelt:
            return None
        picked = respell(spelt)
    if not picked:
        picked = ui.ask(
            f'ARPAbet for "{r.word}" (1 marks the stressed vowel, e.g. L AY1 V K IH2 T; empty to '
            "go back)",
            default=r.arpabet or "",
            validate=lambda t: validate_arpabet(t.upper()) if t.strip() else None,
        )
        if not picked or not picked.strip():
            return None
    if picked == r.arpabet:
        return None
    others = {w: a for w, a in cfg.pronunciations.items() if w.lower() != r.word.lower()}
    return with_changes(cfg, pronunciations={**others, r.word.lower(): picked.upper()})


def _respell(ui: UI, cfg: WakeWordConfig) -> WakeWordConfig | None:
    """Other languages: spell the phrase the way it should sound (`say`)."""
    text = ui.ask(
        "Spell it the way it should sound (stress marks, another character, a respelling); "
        "your wake phrase stays",
        default=cfg.say or cfg.wakeword,
    )
    if text is None:
        return None
    text = text.strip()
    return with_changes(cfg, say=text if text and text != cfg.wakeword else None)


def _ask_lookalikes(ui: UI, cfg: WakeWordConfig, path: Path) -> WakeWordConfig:
    """Other languages get no automatic close-sounding phrases (hard negatives): ask for a few,
    once, before generating."""
    from .config import is_english, says_phrase

    if is_english(cfg.language) or cfg.hard_negatives or not cfg.n_confusable:
        return cfg
    added: list[str] = []
    while True:
        text = ui.ask(
            f'A phrase that sounds like "{cfg.wakeword}" but must not wake it '
            + ("(Enter to skip)" if not added else "(Enter when done)"),
            validate=lambda t: "it says the wake word" if says_phrase(t, cfg.wakeword) else None,
        )
        if not text or not text.strip():
            break
        added.append(text.strip())
    if not added:
        return cfg
    cfg = with_changes(cfg, hard_negatives=added)
    cfg.save(path)
    ui.step(f"Saved {len(added)} to {escape(str(path))}")
    return cfg


# --------------------------------------------------------------------------------------- train

_TRAIN_STAGES = {
    "train standard": "Training the standard model",
    "train micro": "Training the micro model",
    "calibrate": "Calibrating",
    "export": "Exporting",
}


@app.command()
def train(
    wakeword: str | None = WAKEWORD,
    type: Kind = typer.Option(
        Kind.standard, "--type", "-t", help="standard (ONNX) or micro (ESP32 TFLite)"
    ),
    config_path: Path | None = CONFIG,
    steps: int | None = typer.Option(
        None, "--steps", help="Fine-tuning steps (default from config)"
    ),
    out: Path | None = typer.Option(None, "--out", "-o", help="Directory to write the model to"),
) -> None:
    """Train, calibrate and export a model (on the speech `setup` generated)."""
    from .pipeline import SetupError, run_train

    ui = _ui()
    key = "steps" if type == Kind.standard else "micro_steps"
    cfg = _config(ui, wakeword, config_path, **{key: steps, "output_dir": out})
    with ui.session(f"livekit-wakeword train · {type.value}"):
        try:
            with ui.progress(lambda s: _TRAIN_STAGES.get(s, s)) as progress:
                path = run_train(cfg, type=type.value, progress=progress)
        except SetupError as e:
            raise _fail(ui, str(e)) from None
        hint = (
            [f"Try it: [bold]livekit-wakeword listen {escape(str(path))}[/]"]
            if type == Kind.standard
            else []
        )
        ui.done(f"Model ready: {escape(str(path))}", *hint)


# ---------------------------------------------------------------------------------------- eval

_EVAL_STAGES = {"test": "Scoring the test set", "media": "Scoring TV, music and podcasts"}


@app.command("eval")
def eval_cmd(
    wakeword: str | None = WAKEWORD,
    type: Kind = typer.Option(Kind.standard, "--type", "-t", help="standard or micro"),
    model: Path | None = typer.Option(
        None, "--model", "-m", help="Model file (default: from config)"
    ),
    config_path: Path | None = CONFIG,
    media: Path | None = typer.Option(
        None,
        "--media",
        help="Long-form media negatives (`lkwb media`; needs a Hugging Face login): "
        "false alarms per hour",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the full summary as JSON"),
) -> None:
    """Score a model on the phrase's held-out test set (livekit-wakeword-bench)."""
    from .pipeline import SetupError, run_eval

    # with --json, everything but the summary goes to stderr so stdout stays machine-readable
    ui = _ui(Console(stderr=True, highlight=False), interactive=False) if as_json else _ui()
    cfg = _config(ui, wakeword, config_path)
    path = model or cfg.model_path(type.value)
    if model is None and not path.exists() and path.with_suffix(".onnx").exists():
        path = path.with_suffix(".onnx")  # micro without the tflite extra: <name>_micro.onnx
    with ui.session(f"livekit-wakeword eval · {path.name}"):  # to stderr with --json

        def label(stage: str) -> str:
            return _EVAL_STAGES.get(stage) or _generation_label(stage)

        try:
            with ui.progress(label) as progress:
                s = run_eval(cfg, path, media=media, progress=progress)
        except SetupError as e:
            raise _fail(ui, str(e)) from None
        if as_json:
            print(json.dumps(s, indent=2))
            return
        a = s["at_threshold"]
        lines = [
            f"score  [bold]{s['score']:.3f}[/]  [dim]recall at 0.5 false alarms / h[/]",
            f"at threshold {a['threshold']:.2f}: recall {a['recall']:.3f}, "
            f"{a['fpph']:.2f} false alarms / h, confusables accepted "
            f"{a['adversarial_false_accept_rate']:.1%}",
        ]
        if s.get("media"):
            m = s["media"]
            lines.append(
                f"media ({m['hours']} h of TV, music, podcasts): "
                f"{m['at_threshold']:.2f} false alarms / h"
            )
        ui.step(f"{s['n_positive']:,} wake words, {s['fpph_hours']} h of negatives", *lines)
        ui.done("Done", f"[dim]details: {escape(str(cfg.runs_dir / f'eval_{path.stem}'))}[/]")


@app.command()
def listen(
    models: list[Path] = typer.Argument(..., help="Wake word .onnx model(s)"),
    threshold: float = typer.Option(0.5, "--threshold", help="Detection threshold"),
) -> None:
    """Listen on the microphone and print detections."""
    from livekit.wakeword._listen import run

    run(models, threshold)
