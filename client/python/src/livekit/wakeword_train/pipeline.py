"""The pipeline behind the CLI: `run_setup` (generate speech with livekit-wakeword-bench),
`run_train` (fine-tune the pretrained encoders, calibrate, export) and `run_eval`."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import ModelType, WakeWordConfig, is_english

if TYPE_CHECKING:
    from livekit_wakeword_bench import PreviewClip
    from livekit_wakeword_bench.voices import Voice

logger = logging.getLogger(__name__)
# progress(stage, done, total): a set being generated or a model being trained; total 0 while
# the stage has no count (calibration, export)
Progress = Callable[[str, int, int], None]
# An empty model list would let bench select from its entire voice catalog.
_TTS_MODELS = ["cartesia/sonic-3", "rime/mistv3"]
# share of training clips with overlapping talkers (party scenes); calibration keeps the plain mix
STANDARD_P_PARTY = 0.3
MICRO_P_PARTY = 0.6


QUOTA_DOCS = (
    "https://github.com/livekit/livekit-wakeword/blob/main/client/python/TRAINING.md"
    "#livekit-usage-and-quota"
)


class SetupError(RuntimeError):
    """The environment cannot run the pipeline; the message says what to fix."""


def _tts_voices(language: str) -> list[Voice]:
    from livekit_wakeword_bench.voices import load_voices, voices_for_language

    voices: list[Voice] = voices_for_language(load_voices(models=_TTS_MODELS), language)
    if not voices:
        raise SetupError(f"No TTS voice speaks {language!r} in {', '.join(_TTS_MODELS)}")
    return voices


def check_environment(config: WakeWordConfig, require_gpu: bool = False) -> list[str]:
    """Problems that would stop setup or training; empty when everything is in place."""
    problems = []
    if sys.version_info < (3, 12):
        problems.append("Python 3.12+ is required for dataset generation (livekit-wakeword-bench)")
    else:
        try:
            _tts_voices(config.language)
        except ImportError:
            problems.append("livekit-wakeword-bench is missing: `uv sync --extra train`")
        except SetupError as e:
            problems.append(str(e))
    missing = [
        k for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET") if not os.getenv(k)
    ]
    if missing:
        problems.append(
            f"set {', '.join(missing)} (LiveKit Inference TTS): `lk cloud auth`, then "
            "`lk app env -w` writes them to .env.local"
        )
    if config.concurrency is None and config.plan not in ("build", "ship", "scale"):
        problems.append(
            f"unknown plan {config.plan!r}: use build / ship / scale, or set concurrency"
        )
    try:
        import torch

        if require_gpu and not (torch.cuda.is_available() or torch.backends.mps.is_available()):
            problems.append("no CUDA GPU or Apple silicon GPU found (training on CPU is very slow)")
    except ImportError:
        problems.append("torch is missing: `uv sync --extra train`")
    free = shutil.disk_usage(Path.home()).free / 2**30
    if free < 10:
        problems.append(f"only {free:.0f} GB free in your home directory (about 10 GB is needed)")
    return problems + phrase_problems(config)


CMUDICT = "http://www.speech.cs.cmu.edu/cgi-bin/cmudict"


def unknown_words(config: WakeWordConfig) -> list[str]:
    """Words of the phrase with no ARPAbet pronunciation: not in the CMU dictionary, not made of
    words in it ("livekit" = live + kit) and not in `config.pronunciations`."""
    try:
        from livekit_wakeword_bench.scaffold import guess_pronunciations
    except ImportError:
        return []
    given = {w.lower() for w in config.pronunciations}
    return [w for w in guess_pronunciations(config.wakeword)[1] if w not in given]


def phoneme_steered(config: WakeWordConfig) -> bool:
    """Whether TTS is steered with phonemes: English phrases whose words all have an ARPAbet
    pronunciation (`phrase_problems` asks for missing ones). ARPAbet is English, so phrases in
    other languages use plain-text TTS only."""
    return is_english(config.language) and not unknown_words(config)


def phrase_problems(config: WakeWordConfig) -> list[str]:
    """Pronunciations the phrase is missing, or that are not valid ARPAbet."""
    problems = []
    try:
        from livekit_wakeword_bench.phonemes import validate_arpabet
    except ImportError:
        return []
    for word, arpabet in config.pronunciations.items():
        if err := validate_arpabet(arpabet):
            problems.append(f"pronunciation for {word!r} is not ARPAbet ({err}), e.g. Z AO1 R K")
    missing = unknown_words(config)
    if missing and is_english(config.language):
        flags = " ".join(f'--pronounce "{w}=<ARPAbet>"' for w in missing)
        problems.append(
            f"no pronunciation for {', '.join(map(repr, missing))} (not in the CMU dictionary): "
            f'run setup again with {flags} (e.g. "zork=Z AO1 R K"), or add them under '
            f"`pronunciations:` in {config.name}.yaml; {CMUDICT} spells similar words"
        )
    hard = [w for w in unknown_hard_negative_words(config) if w not in missing]
    if hard and phoneme_steered(config):  # bench drops phoneme-steered phrases it cannot spell
        flags = " ".join(f'--pronounce "{w}=<ARPAbet>"' for w in hard)
        problems.append(
            f"no pronunciation for {', '.join(map(repr, hard))} in hard_negatives (not in the CMU "
            f"dictionary): run setup again with {flags}, or add them under `pronunciations:`"
        )
    return problems


def unknown_hard_negative_words(config: WakeWordConfig) -> list[str]:
    """Words of English hard negatives with no ARPAbet pronunciation (see `unknown_words`)."""
    if not is_english(config.language) or not config.hard_negatives:
        return []
    try:
        from livekit_wakeword_bench.scaffold import guess_pronunciations
    except ImportError:
        return []
    given = {w.lower() for w in config.pronunciations}
    words = (w for p in config.hard_negatives for w in guess_pronunciations(p)[1])
    return [w for w in dict.fromkeys(words) if w not in given]


def natural_positives_help(phrase: str, language: str = "en") -> bool:
    """Whether plain-text TTS positives help: only when TTS reads the words as users say them
    (dictionary words; brand names like "livekit" get varied readings)."""
    if not is_english(language):
        return True
    import pronouncing

    words = re.findall(r"[a-z']+", phrase.lower())
    return bool(words) and all(pronouncing.phones_for_word(w) for w in words)


def _positive_texts(config: WakeWordConfig, steered: bool) -> list[str]:
    """What TTS is asked to say for the wake word: plain-text voices say `config.say` if set."""
    from livekit_wakeword_bench.scaffold import positive_texts

    texts: list[str] = positive_texts(config.wakeword if steered or not config.say else config.say)
    return texts


def _steered(config: WakeWordConfig, kind: str) -> bool:
    """Whether the set `kind` (steered, natural, test) is made with phonemes."""
    return phoneme_steered(config) and kind != "natural"


def _pinned(config: WakeWordConfig) -> bool:
    """Whether `pronunciations` change how the phrase is said: then plain-text voices, which
    cannot follow them, are left out."""
    from livekit_wakeword_bench.phonemes import arpabet_string

    given = {k.lower(): v for k, v in config.pronunciations.items()}
    return bool(arpabet_string(config.wakeword) != arpabet_string(config.wakeword, given))


def _knobs(config: WakeWordConfig, kind: str, confusables: bool = True) -> dict[str, Any]:
    """Bench settings for the set `kind`: the preview and generation both use these, so the
    preview says the phrase exactly as the set will. `confusables`: send the hard negatives
    (sets without confusables leave them out, so changing them does not regenerate those)."""
    from .config import BENCH_CACHE

    steered = _steered(config, kind)
    knobs: dict[str, Any] = {  # JSON-quoted: bench parses knobs as YAML ("no" would be False)
        "language": json.dumps(config.language),
        "cache_dir": json.dumps(str(BENCH_CACHE)),
        "tts__models": json.dumps(_TTS_MODELS),
    }
    if config.concurrency:
        knobs["tts__concurrency"] = config.concurrency
    for word, arpabet in config.pronunciations.items():  # JSON-quoted: bench parses knobs as YAML
        knobs[f"pronunciations__{word.lower()}"] = json.dumps(arpabet)
    if confusables and config.hard_negatives:
        knobs["hard_negatives"] = json.dumps(config.hard_negatives, ensure_ascii=False)
    if not steered:
        knobs["tts__phonemes"] = False
        # bench still wants an entry per word, unused without phonemes
        for word in unknown_words(config):
            knobs.setdefault(f"pronunciations__{word}", json.dumps("AH0"))
        knobs["positive_texts"] = json.dumps(_positive_texts(config, False), ensure_ascii=False)
    return knobs


def _generate(
    config: WakeWordConfig,
    out: Path,
    kind: str,
    split: str,
    overwrite: bool = False,
    progress: Progress | None = None,
    **counts: int,
) -> None:
    """Generate `split` of the set `kind` into `out` with bench. Raises SetupError when any TTS
    request failed (see `_check_speech`)."""
    from livekit_wakeword_bench import generate

    knobs = _knobs(config, kind, confusables=counts.get(f"splits__{split}__n_adversarial", 1) > 0)
    _check_tts_access(config)
    stats = generate(
        config.wakeword,
        out,
        size="small",
        plan=config.plan,
        splits=[split],
        overwrite=overwrite,
        progress=progress and (lambda stage, done, total: progress(f"{kind} {stage}", done, total)),
        **knobs,
        **counts,
    )
    _check_speech(config, out, split, (stats or {}).get(split) or {})


_TTS_OK: set[str] = set()  # languages whose test request worked in this process


def _check_tts_access(config: WakeWordConfig) -> None:
    """One TTS request before generating, so a wrong key or an exhausted quota stops setup in
    seconds: bench retries every clip, which takes about an hour to fail a whole set. Two voices
    are tried, so a single provider's hiccup does not stop setup."""
    if config.language in _TTS_OK:
        return
    import asyncio

    voices = _tts_voices(config.language)[:2]

    async def probe(model: str, voice: str) -> str | None:
        import aiohttp

        from livekit.agents import APIConnectOptions, inference

        async with aiohttp.ClientSession() as http:
            tts = inference.TTS(
                model=model,
                voice=voice,
                language=config.language,
                http_session=http,
                conn_options=APIConnectOptions(max_retry=0, timeout=20.0),
            )
            try:
                async for _ in tts.synthesize(config.wakeword):
                    return None
                return "no audio"
            except Exception as e:  # noqa: BLE001
                return str(e) or type(e).__name__
            finally:
                await tts.aclose()

    errors = []
    for v in voices:
        error = asyncio.run(probe(v.model, v.id))
        if error is None:
            _TTS_OK.add(config.language)
            return
        errors.append(f"{v.model}: {error}")
    raise SetupError(
        "LiveKit Inference TTS refused a test request ("
        + "; ".join(errors)
        + "). A 401 means LIVEKIT_API_KEY / LIVEKIT_API_SECRET are wrong, expired or for another "
        "project; otherwise check your LiveKit plan's TTS quota and the network. "
        "`lk app env -w` writes the credentials to .env.local; then run "
        f'`livekit-wakeword setup --wakeword "{config.wakeword}"` again (see {QUOTA_DOCS})'
    )


def _check_speech(config: WakeWordConfig, out: Path, split: str, stats: dict[str, Any]) -> None:
    """Fail loudly when TTS let us down. Bench retries each request, then skips the clip and
    carries on, so a wrong or expired key, an exhausted quota or a dropped connection would
    otherwise leave no speech (train then asks for setup again, forever) or a set short of clips
    (train goes ahead on less speech). An incomplete set is removed so `train` cannot use it;
    running setup again requests only the missing clips (the rest are cached in
    ~/.cache/livekit-wakeword/lkwb/)."""
    failed = int(stats.get("tts_failures", 0))
    rows = int(stats.get("rows", 0))
    fix = (
        "Check LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET (`lk app env -w` writes them "
        "to .env.local), your LiveKit plan's TTS quota and the network, then run "
        f'`livekit-wakeword setup --wakeword "{config.wakeword}"` again (see {QUOTA_DOCS})'
    )
    if not _done(out, split):
        raise SetupError(
            f"TTS produced no speech for {config.wakeword!r} ({out.name} {split} set: "
            f"{failed} clips failed, none made). {fix}"
        )
    if failed:
        for part in (out / "data").glob(f"{split}-*.parquet"):
            part.unlink()  # incomplete: `train` must not use it
        raise SetupError(
            f"{failed} of {failed + rows} clips failed TTS for {config.wakeword!r} ({out.name} "
            f"{split} set), so it was not kept. {fix}; clips already made are cached and not "
            "requested again"
        )


def _done(d: Path, split: str) -> bool:
    return any((d / "data").glob(f"{split}-*.parquet"))


def _bench_config(d: Path) -> dict[str, Any] | None:
    """The bench config a generated dataset was made with."""
    import yaml

    try:
        cfg = yaml.safe_load((d / "bench_config.yaml").read_text())
    except (OSError, yaml.YAMLError):
        return None
    return cfg if isinstance(cfg, dict) else None


def _train_counts(d: Path) -> tuple[int, int, int] | None:
    """(positive, confusable, sentence) clip counts a generated training set was made with."""
    try:
        split = (_bench_config(d) or {})["splits"]["train"]
        return int(split["n_positive"]), int(split["n_adversarial"]), int(split["n_speech"])
    except (KeyError, TypeError):
        return None


def _config_change(d: Path, config: WakeWordConfig, confusables: bool = True) -> str | None:
    """What the dataset in `d` was generated for that the config no longer says: the phrase,
    language, how the phrase is pronounced (phoneme-steered sets) or what plain-text voices say
    (`say`), or the hard negatives (sets with `confusables` only); None when it matches.
    Datasets without a bench config match."""
    from livekit_wakeword_bench.phonemes import arpabet_string

    bench = _bench_config(d)
    if bench is None:
        return None
    if str(bench.get("wake_word", config.wakeword)) != config.wakeword:
        return "wakeword changed"
    if str(bench.get("language", config.language)) != config.language:
        return "language changed"
    steered = bool((bench.get("tts") or {}).get("phonemes", True))
    if steered:  # the readings the clips were made with, against the config's (guesses included)
        phrases = " ".join([config.wakeword, *(config.hard_negatives if confusables else [])])
        made = {str(k).lower(): str(v) for k, v in (bench.get("pronunciations") or {}).items()}
        now = {k.lower(): v for k, v in config.pronunciations.items()}
        if arpabet_string(phrases, made) != arpabet_string(phrases, now):
            return "pronunciations changed"
    elif (bench.get("positive_texts") or _positive_texts(config, False)) != _positive_texts(
        config, False
    ):
        return "what the voices say changed"
    if confusables and sorted(bench.get("hard_negatives") or []) != sorted(config.hard_negatives):
        return "hard_negatives changed"
    return None


def _wanted(config: WakeWordConfig) -> dict[str, tuple[int, int, int]]:
    """The training sets for the phrase: (positive, confusable, sentence) clips per set."""
    n_pos, n_conf, n_sent = config.n_positive, config.n_confusable, config.n_sentence
    if not phoneme_steered(config):  # plain text only: one set with everything
        return {"natural": (2 * n_pos, n_conf, n_sent)}
    if not natural_positives_help(config.wakeword, config.language) or _pinned(config):
        # steered clips make up the whole positive share when there are no plain-text ones
        return {"steered": (2 * n_pos, n_conf, n_sent)}
    return {"steered": (n_pos, n_conf, n_sent), "natural": (n_pos, 0, 0)}


def _stale(out: Path, config: WakeWordConfig, counts: tuple[int, int, int]) -> str | None:
    """Why the training set in `out` does not match the config (missing, clip counts, phrase,
    language, pronunciations or hard negatives); None when it is up to date."""
    if not _done(out, "train"):
        return "missing"
    if _train_counts(out) != counts:
        return "clip counts changed"
    return _config_change(out, config, confusables=counts[1] > 0)


def train_datasets(config: WakeWordConfig) -> list[str]:
    """The phrase's training sets (generated by `run_setup`)."""
    d = config.dataset_dir
    return [str(d / k) for k in _wanted(config) if _done(d / k, "train")]


def pending_sets(config: WakeWordConfig) -> dict[str, str]:
    """The training sets `run_setup` would generate, each with why: missing, or what changed."""
    d = config.dataset_dir
    out = {}
    for kind, counts in _wanted(config).items():
        reason = _stale(d / kind, config, counts)
        if reason is not None:
            out[kind] = reason
    return out


def setup_warnings(config: WakeWordConfig) -> list[str]:
    """What setup cannot do for this phrase that the user can help with."""
    warnings = []
    if not is_english(config.language) and config.n_confusable and not config.hard_negatives:
        warnings.append(
            "no close-sounding negatives: they are generated for English only, so give a few "
            "phrases the model must not fire on (`--hard-negative`, or `hard_negatives:` in "
            f"{config.name}.yaml)"
        )
    return warnings


def pending_clips(config: WakeWordConfig) -> int:
    """How many clips `run_setup` would generate."""
    wanted = _wanted(config)
    return sum(sum(wanted[k]) for k in pending_sets(config))


def preview_dir(config: WakeWordConfig) -> Path:
    return config.dataset_dir / "preview"


def preview_speech(config: WakeWordConfig, n: int = 8) -> list[PreviewClip]:
    """Up to `n` clean clips of the phrase, with up to two voices per provider per training set.
    Clips replace the previous preview in `preview_dir(config)/<set>/`. A failed request has no
    clip path."""
    from livekit_wakeword_bench import preview

    _check_tts_access(config)
    kinds = list(_wanted(config))
    if preview_dir(config).is_dir():  # a set no longer made (natural, after a pinned reading)
        for old in preview_dir(config).iterdir():
            if old.is_dir() and old.name not in kinds:
                shutil.rmtree(old)
    clips = []
    for kind in kinds:
        try:
            clips += preview(
                config.wakeword,
                preview_dir(config) / kind,
                plan=config.plan,
                n=max(1, n // len(kinds)),
                **_knobs(config, kind, confusables=False),
            )
        except (ValueError, RuntimeError) as e:
            raise SetupError(f"cannot make samples of {config.wakeword!r}: {e}") from None
    return clips


def prepare(config: WakeWordConfig, progress: Progress | None = None) -> None:
    """The one-time downloads generation needs: the pretrained encoders, then the noise and room
    recordings (about 3 GB from Hugging Face, `progress("download", sources done, sources)`).
    `setup` starts this in the background while the samples are reviewed; `run_setup` runs it
    again (a no-op once done), so its errors are reported there as SetupError."""
    from livekit_wakeword_bench.config import make_config
    from livekit_wakeword_bench.sources import SOURCES, prepare_source, source_dir

    from .encoders import encoder_dir

    try:
        encoder_dir("standard")
    except RuntimeError as e:
        raise SetupError(str(e)) from None
    kind = next(iter(_wanted(config)))
    knobs = {k.replace("__", "."): v for k, v in _knobs(config, kind).items()}
    cfg = make_config(config.wakeword, None, "small", config.plan, knobs)  # as generation does
    names = [n for n in SOURCES if not cfg.sources or n in cfg.sources]
    missing = [n for n in names if not (source_dir(cfg.cache_path, n) / "manifest.jsonl").exists()]
    for i, name in enumerate(missing):
        if progress:
            progress("download", i, len(missing))
        try:
            prepare_source(name, cfg.cache_path)
        except Exception as e:  # network, Hugging Face, disk
            kept = f" (the {i} finished downloads are kept)" if i else ""
            raise SetupError(
                f"cannot download the {name!r} noise/room recordings from Hugging Face ({e}). "
                "Check the network and disk space (a Hugging Face token, HF_TOKEN, helps with "
                f"rate limits), then run setup again{kept}"
            ) from None
    if missing and progress:
        progress("download", len(missing), len(missing))


def run_setup(
    config: WakeWordConfig, eval: bool = False, progress: Progress | None = None
) -> list[str]:
    """Check the environment and generate the training speech (cached). With `eval`, also the
    held-out test set `run_eval` scores on. `progress(set, done, total)` follows generation."""
    problems = check_environment(config)
    if problems:
        raise SetupError("cannot set up:\n  - " + "\n  - ".join(problems))
    prepare(config, progress)  # encoders now (once), so `train` never stops for them
    d = config.dataset_dir
    wanted = _wanted(config)
    pending = pending_sets(config)
    if pending:
        for warning in setup_warnings(config):
            logger.warning(warning)
    for kind, reason in pending.items():
        n_pos, n_conf, n_sent = wanted[kind]
        out = d / kind
        if reason != "missing":  # the old checkpoint learned from other speech
            logger.info("%s: regenerating %s", reason, out)
            (config.runs_dir / "standard.pt").unlink(missing_ok=True)
        logger.info("generating %s training speech for %r", kind, config.wakeword)
        _generate(
            config,
            out,
            kind,
            "train",
            overwrite=reason != "missing",
            progress=progress,
            splits__train__n_positive=n_pos,
            splits__train__n_adversarial=n_conf,
            splits__train__n_speech=n_sent,
        )
    if eval:
        test_dataset(config, progress=progress)
    return train_datasets(config)


def test_dataset(config: WakeWordConfig, progress: Progress | None = None) -> Path:
    """The held-out test set (unseen voices, noise and rooms; cached)."""
    d = config.dataset_dir / "test"
    change = _config_change(d, config) if _done(d, "test") else None
    stale = change is not None
    if stale:
        logger.info("%s: regenerating %s", change, d)
    if not _done(d, "test") or stale:
        problems = check_environment(config)
        if problems:
            raise SetupError("cannot generate the test set:\n  - " + "\n  - ".join(problems))
        logger.info("generating the test set for %r", config.wakeword)
        _generate(config, d, "test", "test", overwrite=stale, progress=progress)
    return d


def run_train(
    config: WakeWordConfig,
    type: ModelType = "standard",
    device: str | None = None,
    progress: Progress | None = None,
) -> Path:
    """Train, calibrate and export; returns the model path. standard: `<name>.onnx`. micro:
    `<name>_micro.tflite` (needs the `tflite` extra, else `<name>_micro.onnx`), distilled from
    the phrase's standard model, which is trained first if needed. `progress` gets the stages
    "train standard", "train micro" (steps), "calibrate" and "export"."""
    step = _stages(progress)
    import torch

    from .encoders import load_pretrained
    from .export import calibrate, export_streaming
    from .loop import TrainConfig, calibration_logit, default_aug, train

    reason = next(iter(pending_sets(config).values()), None)  # train never generates speech
    if reason is not None:
        problem = (
            f"no training speech for {config.wakeword!r}"
            if reason == "missing"
            else f"training speech is out of date ({reason})"
        )
        raise SetupError(
            f'{problem}: run `livekit-wakeword setup --wakeword "{config.wakeword}"` first'
        )
    data = train_datasets(config)
    config.runs_dir.mkdir(parents=True, exist_ok=True)
    std_ckpt = config.runs_dir / "standard.pt"
    if type == "standard" or not std_ckpt.exists():
        start = load_pretrained("standard").bake(config.wakeword)
        aug = default_aug(start)
        train_aug = replace(aug, p_party=STANDARD_P_PARTY)
        step("train standard")
        det = train(
            start,
            data,
            TrainConfig(steps=config.steps, aug=train_aug),
            device=device,
            progress=progress and (lambda i, n: progress("train standard", i, n)),
        )
        torch.save(det.state_dict(), std_ckpt)  # micro's teacher
        step("calibrate")
        c = calibration_logit(det, target_fpph=config.target_fpph, device=device, aug=aug)
        logger.info(
            "calibration: score 0.5 = %.2f false alarms / hour (logit %.2f)", config.target_fpph, c
        )
        step("export")
        out = config.model_path("standard")
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"wake_word": config.wakeword, "language": config.language, "threshold": "0.5"}
        path = export_streaming(
            calibrate(det.cpu(), c), out, metadata={**meta, "format": "livekit-wakeword-v2"}
        )
        if type == "standard":
            return path
    return _train_micro(config, data, std_ckpt, device, progress)


def _stages(progress: Progress | None) -> Callable[[str], None]:
    """Announce a stage without a count (shown as a spinner until its first count)."""
    return (lambda stage: progress(stage, 0, 0)) if progress else (lambda stage: None)


def _train_micro(
    config: WakeWordConfig,
    data: list[str],
    std_ckpt: Path,
    device: str | None,
    progress: Progress | None = None,
) -> Path:
    import torch

    from .encoders import load_pretrained
    from .export import calibrate
    from .loop import TrainConfig, calibration_logit, default_aug, train
    from .micro import export_micro

    teacher = load_pretrained("standard").bake(config.wakeword)
    teacher.load_state_dict(torch.load(std_ckpt, map_location="cpu"))
    start = load_pretrained("micro").bake(config.wakeword)
    aug = default_aug(start)
    # party scenes (overlapping talkers) in training only; calibration stays on the plain mix
    train_aug = replace(aug, p_party=MICRO_P_PARTY)
    cfg = TrainConfig(steps=config.micro_steps, ft_top_blocks=None, kd_weight=2.0, aug=train_aug)
    step = _stages(progress)
    step("train micro")
    mdet = train(
        start,
        data,
        cfg,
        device=device,
        teacher=teacher,
        progress=progress and (lambda i, n: progress("train micro", i, n)),
    )
    step("calibrate")
    c = calibration_logit(mdet, target_fpph=config.target_fpph, device=device, aug=aug)
    # micro scores are sharper; temperature 4 keeps useful thresholds clear of 1.0
    mdet = calibrate(mdet.cpu(), c, temperature=4.0)
    torch.save(mdet.state_dict(), config.runs_dir / "micro.pt")
    step("export")
    out = config.model_path("micro")
    files = export_micro(mdet, out.parent, config.name, dataset=data)
    logger.info("micro model: %s", ", ".join(str(p) for p in files.values()))
    return files.get("tflite", files["onnx"])


def _is_streaming_onnx(path: Path) -> bool:
    """A standard model takes raw audio (`chunk`); a micro `.onnx` takes log-mels (`mel`)."""
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    return any(i.name == "chunk" for i in graph.input)


def run_eval(
    config: WakeWordConfig,
    model_path: str | Path | None = None,
    media: str | Path | None = None,
    workers: int = 4,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """The livekit-wakeword-bench summary on the phrase's test set: `score` (recall at 0.5 false
    alarms per hour), metrics at threshold 0.5 and, with `media` (`lkwb media`), false alarms per
    hour on long-form TV, music and podcasts."""
    from livekit_wakeword_bench import benchmark

    path = Path(model_path or config.model_path("standard"))
    if not path.exists():
        raise SetupError(f"no model at {path}: train it first (`livekit-wakeword train`)")
    if media is not None and not Path(media).is_dir():
        raise SetupError(f"no media set at {media}: build it once with `lkwb media -o {media}`")
    if path.suffix == ".onnx" and _is_streaming_onnx(path):
        spec = f"livekit:{path}"
    else:  # micro: the host reference runtime, same numerics as the device
        spec = f"livekit.wakeword_train.micro:MicroRuntime?path={path}"
    data = test_dataset(config, progress=progress)
    res = benchmark(spec, data, workers=workers, media=media, progress=progress or True)
    res.save(config.runs_dir / f"eval_{path.stem}")
    summary: dict[str, Any] = res.summary()
    summary.pop("curve", None)
    return summary
