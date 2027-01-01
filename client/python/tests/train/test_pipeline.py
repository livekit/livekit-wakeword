"""Config, environment checks and the CLI surface (no training, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from livekit.wakeword_train.config import WakeWordConfig, default_config_path, load_config, slug
from livekit.wakeword_train.pipeline import prepare as real_prepare  # not the conftest's stub


@pytest.fixture(autouse=True)
def no_samples(monkeypatch: pytest.MonkeyPatch) -> list[WakeWordConfig]:
    """setup's samples cost TTS requests: none here, unless a test fakes bench's `preview`."""
    made: list[WakeWordConfig] = []
    monkeypatch.setattr(
        "livekit.wakeword_train.pipeline.preview_speech", lambda cfg: made.append(cfg) or []
    )
    return made


def test_only_the_wakeword_is_required(tmp_path: Path) -> None:
    cfg = WakeWordConfig(wakeword="Hey LiveKit!")
    assert cfg.name == "hey_livekit"
    assert cfg.model_path("standard").name == "hey_livekit.onnx"
    assert cfg.model_path("micro").name == "hey_livekit_micro.tflite"
    assert cfg.steps == 5000 and cfg.plan == "build" and cfg.concurrency is None
    assert (
        slug("你好小智") == "你好小智"
        and default_config_path("hey jarvis").name == "hey_jarvis.yaml"
    )


def test_config_round_trip(sample_config: WakeWordConfig, tmp_path: Path) -> None:
    cfg = sample_config.model_copy(update={"plan": "ship", "concurrency": 12, "steps": 1000})
    again = load_config(cfg.save(tmp_path / "c.yaml"))
    assert again == cfg


def test_environment_problems_are_reported(
    sample_config: WakeWordConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.wakeword_train.pipeline import check_environment

    for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.delenv(k, raising=False)
    problems = check_environment(sample_config.model_copy(update={"plan": "nope"}))
    assert any("LIVEKIT_URL" in p for p in problems)
    assert any("unknown plan" in p for p in problems)


def test_cli_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        "livekit.wakeword_train.pipeline.run_setup",
        lambda cfg, eval=False, progress=None: calls.append(("setup", cfg)) or [],
    )
    monkeypatch.setattr(
        "livekit.wakeword_train.pipeline.run_train",
        lambda cfg, type="standard", progress=None: calls.append((type, cfg)) or Path("x.onnx"),
    )
    monkeypatch.setattr("livekit.wakeword_train.pipeline.check_environment", lambda cfg: [])
    runner = CliRunner()
    r = runner.invoke(cli.app, ["setup", "--wakeword", "hey robot", "--plan", "ship"])
    assert r.exit_code == 0, r.output
    assert load_config("hey_robot.yaml").plan == "ship"  # setup wrote the default config
    r = runner.invoke(
        cli.app, ["train", "--wakeword", "hey robot", "--type", "micro", "--steps", "7"]
    )
    assert r.exit_code == 0, r.output
    kind, cfg = calls[-1]
    assert kind == "micro" and cfg.plan == "ship" and cfg.micro_steps == 7  # read the saved config
    r = runner.invoke(cli.app, ["train", "--wakeword", "hey robot", "--type", "large"])
    assert r.exit_code != 0


def test_cli_clips_and_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    calls: list[WakeWordConfig] = []
    monkeypatch.setattr(
        "livekit.wakeword_train.pipeline.run_setup",
        lambda cfg, eval=False, progress=None: calls.append(cfg) or [],
    )
    monkeypatch.setattr(
        "livekit.wakeword_train.pipeline.run_train",
        lambda cfg, type="standard", progress=None: calls.append(cfg) or Path("x.onnx"),
    )
    monkeypatch.setattr("livekit.wakeword_train.pipeline.check_environment", lambda cfg: [])
    runner = CliRunner()
    r = runner.invoke(cli.app, ["setup", "-w", "hey robot", "--clips", "4"])
    assert r.exit_code == 0, r.output
    saved = load_config("hey_robot.yaml")
    assert (saved.n_positive, saved.n_confusable, saved.n_sentence) == (2000, 2000, 600)
    r = runner.invoke(cli.app, ["train", "-w", "hey robot", "--out", "models"])
    assert r.exit_code == 0, r.output
    assert calls[-1].model_path("standard") == Path("models/hey_robot.onnx")
    assert calls[-1].n_positive == 2000  # train reads the counts setup saved
    assert "--config" not in runner.invoke(cli.app, ["setup", "--help"]).output


def test_setup_regenerates_when_clip_counts_change(
    sample_config: WakeWordConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    from livekit.wakeword_train import pipeline

    made: list[tuple[str, bool, int]] = []

    def fake_generate(config, out, kind, split, overwrite=False, progress=None, **knobs):  # type: ignore[no-untyped-def]
        made.append((out.name, overwrite, knobs["splits__train__n_positive"]))
        (out / "data").mkdir(parents=True, exist_ok=True)
        (out / "data" / "train-00000.parquet").touch()
        split = {
            "n_positive": knobs["splits__train__n_positive"],
            "n_adversarial": knobs["splits__train__n_adversarial"],
            "n_speech": knobs["splits__train__n_speech"],
        }
        bench = {
            "wake_word": config.wakeword,
            "language": config.language,
            "pronunciations": dict(config.pronunciations),
            "tts": {"phonemes": kind != "natural"},
            "positive_texts": pipeline._positive_texts(config, kind != "natural"),
            "splits": {"train": split},
        }
        (out / "bench_config.yaml").write_text(yaml.safe_dump(bench))

    monkeypatch.setattr("livekit.wakeword_train.config.CACHE", tmp_path / "cache")
    monkeypatch.setattr(pipeline, "check_environment", lambda config: [])
    monkeypatch.setattr(
        "livekit.wakeword_train.encoders.encoder_dir", lambda tier: tmp_path / "enc" / tier
    )
    monkeypatch.setattr(pipeline, "natural_positives_help", lambda phrase, language="en": True)
    monkeypatch.setattr(pipeline, "_generate", fake_generate)
    cfg = sample_config.model_copy(update={"data_dir": tmp_path / "data"})
    pipeline.run_setup(cfg)
    assert made == [("steered", False, 500), ("natural", False, 500)]
    pipeline.run_setup(cfg)  # cached: nothing new
    assert len(made) == 2
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    (cfg.runs_dir / "standard.pt").touch()
    pipeline.run_setup(cfg.model_copy(update={"n_positive": 2000}))
    assert made[2:] == [("steered", True, 2000), ("natural", True, 2000)]
    assert not (cfg.runs_dir / "standard.pt").exists()  # the old teacher learned from other speech
    # a changed pronunciation: the steered clips say the phrase differently, the plain-text
    # ones do not use it
    bigger = cfg.model_copy(update={"n_positive": 2000})
    pipeline.run_setup(bigger)
    assert len(made) == 4
    same = bigger.model_copy(update={"pronunciations": {"test": "T EH1 S T"}})
    pipeline.run_setup(same)  # the dictionary's own reading: the same clips
    assert len(made) == 4
    fixed = bigger.model_copy(update={"pronunciations": {"test": "T IY1 S T"}})
    pipeline.run_setup(fixed)  # and plain-text voices, which cannot follow it, are left out
    assert made[4:] == [("steered", True, 4000)]
    assert pipeline.train_datasets(fixed) == [str(fixed.dataset_dir / "steered")]
    pipeline.run_setup(fixed)
    assert len(made) == 5
    pipeline.run_setup(bigger)  # dropping it is a change too: back to the dictionary's reading
    assert made[5:] == [("steered", True, 2000)]  # the plain-text set is still up to date


def test_cli_overrides_are_validated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("livekit.wakeword_train.pipeline.check_environment", lambda cfg: [])
    monkeypatch.setattr(
        "livekit.wakeword_train.pipeline.run_setup", lambda cfg, eval=False, progress=None: []
    )
    runner = CliRunner()
    r = runner.invoke(cli.app, ["setup", "-w", "hey robot", "--concurrency", "0"])
    assert r.exit_code == 1 and "concurrency" in r.output
    assert not Path("hey_robot.yaml").exists()
    r = runner.invoke(cli.app, ["train", "-w", "hey robot", "--steps", "0"])
    assert r.exit_code == 1 and "steps" in r.output
    Path("hey_robot.yaml").write_text("wakeword: hey robot\nmicro_step: 10\n")  # typo
    r = runner.invoke(cli.app, ["train", "-w", "hey robot"])
    assert r.exit_code == 1 and "micro_step" in r.output and "hey_robot.yaml" in r.output


def test_language_codes() -> None:
    from livekit.wakeword_train.config import is_english
    from livekit.wakeword_train.pipeline import natural_positives_help, phrase_problems

    assert is_english("en") and is_english("en-US") and is_english("EN_gb")
    assert not is_english("es") and not is_english("eng-x")
    assert "zork" in phrase_problems(WakeWordConfig(wakeword="hey zork", language="en-US"))[0]
    assert not natural_positives_help("hey livekit", language="en-US")


def test_clip_cache_follows_the_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from livekit.wakeword_train import data

    ds = tmp_path / "ds"
    (ds / "data").mkdir(parents=True)
    parquet = ds / "data" / "train-00000.parquet"
    parquet.touch()
    cdir = tmp_path / "cache"
    assert not data._cache_fresh(cdir, ds)
    for c in data._CATS:
        (cdir / c).mkdir(parents=True)
        (cdir / c / "ends.npy").touch()
    assert data._cache_fresh(cdir, ds)
    later = (cdir / "speech" / "ends.npy").stat().st_mtime + 10
    os.utime(parquet, (later, later))  # regenerated after the cache was built
    assert not data._cache_fresh(cdir, ds)


def test_cli_setup_checks_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.delenv(k, raising=False)
    runner = CliRunner()
    r = runner.invoke(cli.app, ["setup", "-w", "hey zork"])
    assert r.exit_code == 1
    assert "LIVEKIT_URL" in r.output and "--pronounce" in r.output and "zork" in r.output
    assert not Path("hey_zork.yaml").exists()  # nothing written when setup cannot run
    assert runner.invoke(cli.app, ["--version"]).output.startswith("livekit-wakeword ")
    r = runner.invoke(cli.app, ["eval", "-w", "hey zork", "-m", "missing.onnx"])
    assert r.exit_code == 1 and "no model at missing.onnx" in r.output


def test_cli_pronounce_is_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.wakeword_train import cli, pipeline

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "run_setup", lambda cfg, eval=False, progress=None: [])
    seen: list[list[str]] = []
    monkeypatch.setattr(
        pipeline, "check_environment", lambda cfg: seen.append(pipeline.phrase_problems(cfg)) or []
    )
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey zork", "--pronounce", "Zork=Z AO1 R K"])
    assert r.exit_code == 0, r.output
    assert seen == [[]]  # the pronunciation covers the unknown word
    assert load_config("hey_zork.yaml").pronunciations == {"zork": "Z AO1 R K"}


def test_phrase_pronunciations() -> None:
    from livekit.wakeword_train.pipeline import _wanted, phoneme_steered, phrase_problems

    assert phrase_problems(WakeWordConfig(wakeword="hey livekit")) == []  # live + kit
    zork = WakeWordConfig(wakeword="hey zork")
    assert "zork" in phrase_problems(zork)[0] and not phoneme_steered(zork)
    fixed = zork.model_copy(update={"pronunciations": {"zork": "Z AO1 R K"}})
    assert phrase_problems(fixed) == [] and phoneme_steered(fixed)
    bad = zork.model_copy(update={"pronunciations": {"zork": "zork"}})
    assert "not ARPAbet" in phrase_problems(bad)[0]
    # other languages: no error, plain-text TTS only, one set with every clip
    vi = WakeWordConfig(wakeword="xin chào", language="vi")
    assert phrase_problems(vi) == [] and not phoneme_steered(vi)
    assert _wanted(vi) == {"natural": (1000, 500, 150)}
    es = WakeWordConfig(wakeword="hola amigo", language="es")  # dictionary words, still Spanish
    assert not phoneme_steered(es) and _wanted(es) == {"natural": (1000, 500, 150)}


def test_generate_knobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import livekit_wakeword_bench
    import yaml

    from livekit.wakeword_train import pipeline

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(livekit_wakeword_bench, "generate", lambda *a, **kw: calls.append(kw) or {})
    monkeypatch.setattr(pipeline, "_check_speech", lambda *a: None)  # nothing is generated
    monkeypatch.setattr(pipeline, "_check_tts_access", lambda config: None)
    cfg = WakeWordConfig(wakeword="hey zork", pronunciations={"zork": "Z AO1 R K"})
    pipeline._generate(cfg, tmp_path, "steered", "train")
    assert calls[-1]["pronunciations__zork"] == '"Z AO1 R K"' and "tts__phonemes" not in calls[-1]
    assert "positive_texts" not in calls[-1]  # bench's own forms of the phrase
    vi = WakeWordConfig(wakeword="xin chào", language="vi")
    pipeline._generate(vi, tmp_path, "natural", "train")
    assert calls[-1]["tts__phonemes"] is False and "pronunciations__xin" in calls[-1]
    assert calls[-1]["language"] == '"vi"'  # JSON-quoted: bench reads knobs as YAML
    pipeline._generate(cfg, tmp_path, "test", "test")
    for call in calls:
        assert yaml.safe_load(str(call["tts__models"])) == ["cartesia/sonic-3", "rime/mistv3"]
    from livekit_wakeword_bench.config import make_config

    nb = WakeWordConfig(wakeword="hei laivkit", language="no")  # YAML would read no as False
    kv = {k.replace("__", "."): v for k, v in pipeline._knobs(nb, "natural").items()}
    assert make_config(nb.wakeword, None, "small", None, kv).language == "no"
    # `say`: what plain-text voices say; phoneme-steered sets keep the phrase
    said = vi.model_copy(update={"say": "sin chao"})
    assert "Sin Chao" in yaml.safe_load(pipeline._knobs(said, "natural")["positive_texts"])
    assert "positive_texts" not in pipeline._knobs(cfg, "steered")
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="say is for languages other than English"):
        WakeWordConfig(wakeword="hey robot", say="hey row bot")  # English: pronunciations


def test_default_aug_follows_the_log_mel_floor() -> None:
    import torch

    from livekit.wakeword_train.augment import AugConfig, robust_aug
    from livekit.wakeword_train.loop import default_aug
    from livekit.wakeword_train.nn import MEL_DEFAULT, MEL_LOW_FLOOR, LogMel

    def det(params: tuple[float, float, float]) -> torch.nn.Module:
        m = torch.nn.Module()
        m.encoder = torch.nn.Module()
        m.encoder.frontend = LogMel(params=params)
        return m

    assert default_aug(det(MEL_DEFAULT)) == AugConfig(p_codec=0.25)  # float32 params
    assert default_aug(det(MEL_LOW_FLOOR)) == robust_aug()


def test_hard_negatives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hand-written confusables: the only ones for languages other than English (#118, #119)."""
    import livekit_wakeword_bench
    import yaml
    from pydantic import ValidationError

    from livekit.wakeword_train import pipeline

    zh = WakeWordConfig(
        wakeword="嘿小机", language="zh", hard_negatives=[" 喂小机", "嘿小七", "喂小机", ""]
    )
    assert zh.hard_negatives == ["喂小机", "嘿小七"]
    en = WakeWordConfig(wakeword="hey robot", hard_negatives=["hey rabbit", "hey zork"])
    assert pipeline.unknown_hard_negative_words(en) == ["zork"]
    assert any("'zork' in hard_negatives" in p for p in pipeline.phrase_problems(en))
    fixed = en.model_copy(update={"pronunciations": {"zork": "Z AO1 R K"}})
    assert pipeline.phrase_problems(fixed) == []
    for said in ("嘿小机", "嘿，小机啊"):
        with pytest.raises(ValidationError, match="wake word"):
            WakeWordConfig(wakeword="嘿小机", language="zh", hard_negatives=[said])
    for said in ("Hey Zork!", "hey zork robot", "ok, hey-zork"):
        with pytest.raises(ValidationError, match="wake word"):
            WakeWordConfig(wakeword="hey zork", hard_negatives=[said])
    WakeWordConfig(wakeword="hey zork", hard_negatives=["hey zorkington", "say zork", "hey"])
    WakeWordConfig(wakeword="привет", language="ru", hard_negatives=["приветствую"])
    with pytest.raises(ValidationError, match="wake word"):
        WakeWordConfig(wakeword="ねえ ロボット", language="ja", hard_negatives=["ねえロボット君"])

    # listed (empty) in a non-English config to fill in, left out of an English one
    assert (
        "hard_negatives: []"
        in WakeWordConfig(wakeword="hola", language="es").save(tmp_path / "es.yaml").read_text()
    )
    assert (
        "hard_negatives"
        not in WakeWordConfig(wakeword="hey robot").save(tmp_path / "en.yaml").read_text()
    )
    assert load_config(zh.save(tmp_path / "zh.yaml")) == zh

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(livekit_wakeword_bench, "generate", lambda *a, **kw: calls.append(kw) or {})
    monkeypatch.setattr(pipeline, "_check_speech", lambda *a: None)  # nothing is generated
    monkeypatch.setattr(pipeline, "_check_tts_access", lambda config: None)
    pipeline._generate(zh, tmp_path, "natural", "train")
    assert yaml.safe_load(str(calls[-1]["hard_negatives"])) == ["喂小机", "嘿小七"]
    pipeline._generate(WakeWordConfig(wakeword="hola", language="es"), tmp_path, "natural", "train")
    assert "hard_negatives" not in calls[-1]
    pipeline._generate(en, tmp_path, "steered", "train")  # English: plus its own confusables
    assert yaml.safe_load(str(calls[-1]["hard_negatives"])) == ["hey rabbit", "hey zork"]
    pipeline._generate(en, tmp_path, "natural", "train", splits__train__n_adversarial=0)
    assert "hard_negatives" not in calls[-1]  # a set without confusables

    # a dataset made with other hard negatives is out of date
    bench = {"wake_word": "嘿小机", "language": "zh", "hard_negatives": ["嘿小七", "喂小机"]}
    (tmp_path / "bench_config.yaml").write_text(yaml.safe_dump(bench, allow_unicode=True))
    assert pipeline._config_change(tmp_path, zh) is None
    other = zh.model_copy(update={"hard_negatives": ["小机"]})
    assert pipeline._config_change(tmp_path, other) == "hard_negatives changed"
    none = zh.model_copy(update={"hard_negatives": []})
    assert pipeline._config_change(tmp_path, none) == "hard_negatives changed"
    assert pipeline._config_change(tmp_path, none, confusables=False) is None


def test_train_needs_up_to_date_speech(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`train` never generates speech: missing or out-of-date speech (such as edited
    hard_negatives) stops it with the setup command to run."""
    import yaml

    from livekit.wakeword_train import encoders, pipeline

    class Trained(Exception):
        pass

    def stop(*a: object, **k: object) -> None:
        raise Trained

    def generate(*a: object, **k: object) -> None:
        raise AssertionError("train generated speech")

    monkeypatch.setattr("livekit.wakeword_train.config.CACHE", tmp_path / "cache")
    monkeypatch.setattr(pipeline, "_generate", generate)
    monkeypatch.setattr(encoders, "load_pretrained", stop)
    zh = WakeWordConfig(wakeword="嘿小机", language="zh", data_dir=tmp_path / "data")
    with pytest.raises(pipeline.SetupError, match="no training speech.*setup --wakeword"):
        pipeline.run_train(zh)
    out = zh.dataset_dir / "natural"
    (out / "data").mkdir(parents=True)
    (out / "data" / "train-00000.parquet").touch()
    bench = {
        "wake_word": "嘿小机",
        "language": "zh",
        "splits": {"train": {"n_positive": 1000, "n_adversarial": 500, "n_speech": 150}},
    }
    (out / "bench_config.yaml").write_text(yaml.safe_dump(bench, allow_unicode=True))
    with pytest.raises(Trained):  # up to date: straight to training
        pipeline.run_train(zh)
    with pytest.raises(pipeline.SetupError, match=r"out of date \(hard_negatives changed\)"):
        pipeline.run_train(zh.model_copy(update={"hard_negatives": ["喂小机"]}))
    with pytest.raises(pipeline.SetupError, match=r"out of date \(clip counts changed\)"):
        pipeline.run_train(zh.model_copy(update={"n_sentence": 300}))


def test_setup_hard_negative_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("livekit.wakeword_train.pipeline.check_environment", lambda cfg: [])
    monkeypatch.setattr(
        "livekit.wakeword_train.pipeline.run_setup", lambda cfg, eval=False, progress=None: []
    )
    runner = CliRunner()
    args = ["setup", "-w", "嘿小机", "-l", "zh", "--hard-negative", "喂小机"]
    assert runner.invoke(cli.app, [*args, "--hard-negative", "嘿小七"]).exit_code == 0
    path = default_config_path("嘿小机")
    assert load_config(path).hard_negatives == ["喂小机", "嘿小七"]
    r = runner.invoke(cli.app, ["setup", "-w", "嘿小机", "--hard-negative", "小机"])  # adds
    assert r.exit_code == 0, r.output
    assert load_config(path).hard_negatives == ["喂小机", "嘿小七", "小机"]
    r = runner.invoke(cli.app, ["setup", "-w", "hey robot", "--hard-negative", "hey rabbit"])
    assert r.exit_code == 0, r.output
    assert load_config("hey_robot.yaml").hard_negatives == ["hey rabbit"]
    r = runner.invoke(cli.app, ["setup", "-w", "hey robot", "--hard-negative", "hey robot"])
    assert r.exit_code == 1 and "wake word" in r.output


@pytest.mark.parametrize(
    ("rows", "failed", "match"),
    [
        (0, 1650, r"produced no speech for '你好万事通' \(natural train set: 1650 clips failed"),
        (1500, 150, r"150 of 1650 clips failed TTS for '你好万事通' \(natural train set\)"),
        (1649, 1, r"1 of 1650 clips failed TTS"),
    ],
)
def test_setup_fails_loudly_on_tts_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: int, failed: int, match: str
) -> None:
    """Bench skips clips whose TTS failed and returns normally; a bad key or an exhausted quota
    must stop setup, not leave no speech (train asks for setup forever, #125) or a short set."""
    import livekit_wakeword_bench

    from livekit.wakeword_train import pipeline

    def generate(wake_word, out, *, splits, **kw):  # type: ignore[no-untyped-def]
        if rows:  # bench writes a shard only when some clip was made
            (out / "data").mkdir(parents=True, exist_ok=True)
            (out / "data" / "train-00000.parquet").touch()
        return {"train": {"rows": rows, "hours": 1.0, "tts_failures": failed}}

    monkeypatch.setattr("livekit.wakeword_train.config.CACHE", tmp_path / "cache")
    monkeypatch.setattr(pipeline, "check_environment", lambda config: [])
    monkeypatch.setattr(
        "livekit.wakeword_train.encoders.encoder_dir", lambda tier: tmp_path / "enc" / tier
    )
    monkeypatch.setattr(livekit_wakeword_bench, "generate", generate)
    monkeypatch.setattr(pipeline, "_check_tts_access", lambda config: None)
    zh = WakeWordConfig(wakeword="你好万事通", language="zh", data_dir=tmp_path / "data")
    with pytest.raises(pipeline.SetupError, match=match) as e:
        pipeline.run_setup(zh)
    assert "LIVEKIT_API_KEY" in str(e.value) and "quota" in str(e.value)
    assert not pipeline.train_datasets(zh)  # nothing partial is left for train
    with pytest.raises(pipeline.SetupError, match="no training speech"):
        pipeline.run_train(zh)


def test_setup_keeps_speech_without_tts_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import livekit_wakeword_bench

    from livekit.wakeword_train import pipeline

    def generate(wake_word, out, *, splits, **kw):  # type: ignore[no-untyped-def]
        (out / "data").mkdir(parents=True, exist_ok=True)
        (out / "data" / "train-00000.parquet").touch()
        return {"train": {"rows": 1650, "hours": 1.0, "tts_failures": 0}}

    monkeypatch.setattr("livekit.wakeword_train.config.CACHE", tmp_path / "cache")
    monkeypatch.setattr(pipeline, "check_environment", lambda config: [])
    monkeypatch.setattr(
        "livekit.wakeword_train.encoders.encoder_dir", lambda tier: tmp_path / "enc" / tier
    )
    monkeypatch.setattr(livekit_wakeword_bench, "generate", generate)
    monkeypatch.setattr(pipeline, "_check_tts_access", lambda config: None)
    zh = WakeWordConfig(wakeword="你好万事通", language="zh", data_dir=tmp_path / "data")
    assert pipeline.run_setup(zh) == [str(zh.dataset_dir / "natural")]


def test_unsupported_language_stops_before_tts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A language available only outside the selected models cannot use a fallback voice."""
    from livekit.wakeword_train import pipeline

    def load_voices(*, models: list[str]) -> list[object]:
        assert models == ["cartesia/sonic-3", "rime/mistv3"]
        return []

    monkeypatch.setattr("livekit_wakeword_bench.voices.load_voices", load_voices)
    cfg = WakeWordConfig(wakeword="hello", language="xx")
    assert any("No TTS voice speaks 'xx'" in p for p in pipeline.check_environment(cfg))
    with pytest.raises(pipeline.SetupError, match="No TTS voice speaks 'xx'"):
        pipeline._check_tts_access(cfg)


def test_setup_stops_fast_when_tts_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrong key fails one test request in seconds, before bench spends an hour retrying."""
    import livekit_wakeword_bench

    from livekit.agents import inference
    from livekit.wakeword_train import pipeline

    class Refused:
        def __init__(self, **kw: object) -> None:
            pass

        async def synthesize(self, text: str):  # type: ignore[no-untyped-def]
            raise RuntimeError("Invalid response status (401 Unauthorized)")
            yield

        async def aclose(self) -> None:
            pass

    def generate(*a: object, **k: object) -> None:
        raise AssertionError("generated after a refused test request")

    monkeypatch.setattr(pipeline, "_TTS_OK", set())
    monkeypatch.setattr(inference, "TTS", Refused)
    monkeypatch.setattr(livekit_wakeword_bench, "generate", generate)
    zh = WakeWordConfig(wakeword="你好万事通", language="zh")
    with pytest.raises(pipeline.SetupError, match=r"refused a test request.*401.*LIVEKIT_API_KEY"):
        pipeline._generate(zh, tmp_path, "natural", "train")


def test_prepare_builds_the_generation_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Words bench cannot pronounce get placeholders, as in generation, or the background
    download would fail and leave the 3 GB to the foreground."""
    from livekit_wakeword_bench.sources import SOURCES

    fetched: list[tuple[str, Path]] = []
    monkeypatch.setattr("livekit.wakeword_train.config.BENCH_CACHE", tmp_path)
    monkeypatch.setattr("livekit.wakeword_train.encoders.encoder_dir", lambda tier: tmp_path)
    monkeypatch.setattr(
        "livekit_wakeword_bench.sources.prepare_source", lambda n, c: fetched.append((n, c))
    )
    real_prepare(WakeWordConfig(wakeword="hola laivkit", language="es"))
    assert fetched == [(n, tmp_path) for n in SOURCES]


def test_a_failed_download_is_a_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a traceback: what failed, what to do, and that finished downloads are kept."""
    from livekit_wakeword_bench.sources import SOURCES

    from livekit.wakeword_train.pipeline import SetupError

    def fail(name: str, cache: Path) -> None:
        if name != next(iter(SOURCES)):  # the first download works, the next fails
            raise OSError("connection reset")

    monkeypatch.setattr("livekit.wakeword_train.config.BENCH_CACHE", tmp_path)
    monkeypatch.setattr("livekit.wakeword_train.encoders.encoder_dir", lambda tier: tmp_path)
    monkeypatch.setattr("livekit_wakeword_bench.sources.prepare_source", fail)
    seen: list[tuple[str, int, int]] = []
    with pytest.raises(SetupError, match="cannot download .*connection reset.*the 1 finished"):
        real_prepare(WakeWordConfig(wakeword="hey zork"), lambda *now: seen.append(now))
    assert seen == [("download", 0, len(SOURCES)), ("download", 1, len(SOURCES))]
