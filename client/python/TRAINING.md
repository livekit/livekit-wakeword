# Training (`livekit-wakeword[train]`)

Setup (credentials, install) is in the [main README](../../README.md#train-a-wake-word).

```bash
livekit-wakeword setup --wakeword "hey livekit" --eval
livekit-wakeword train --wakeword "hey livekit" --type standard  # or --type micro
livekit-wakeword eval --wakeword "hey livekit"
```

or, in Python:

```python
from livekit.wakeword_train import WakeWordConfig, preview_speech, run_eval, run_setup, run_train

if __name__ == "__main__":  # required: training starts worker processes (spawned on macOS)
    config = WakeWordConfig(wakeword="hey livekit")
    for clip in preview_speech(config):  # listen before spending a whole dataset's credits
        print(clip.path)
    run_setup(config, eval=True)
    model = run_train(config, type="standard")  # or "micro"
    print(run_eval(config, model)["score"])
```

## What each step does

1. **`setup`** checks the environment (Python 3.12+, LiveKit credentials, disk), downloads the
   pretrained encoders once (37 MB, checksum verified, cached under
   `~/.cache/livekit-wakeword/encoders`), writes the default config `<name>.yaml` if there is
   none, and generates speech for the phrase with
   [livekit-wakeword-bench](https://github.com/livekit/wakeword-bench) through LiveKit Inference
   TTS: the phrase in many voices, close-sounding confusables (your `hard_negatives`, plus
   automatic ones in English) and everyday sentences. It is
   cached under `~/.cache/livekit-wakeword/datasets/<name>` (or `data_dir`). Later runs reuse it
   when its settings match; changing the clip counts, pronunciations, `say` or `hard_negatives`
   regenerates the affected training sets.

   Before generating, `setup` makes up to 8 clean samples using the same settings as training.
   Each training set uses up to two preview voices per provider (Cartesia and Rime) that speak
   the phrase's language. `setup` shows how each word is pronounced, marks readings guessed
   from parts of a word (such as live + kit) and asks how the samples sound.
   Meanwhile the one-time downloads (noise and rooms, about 4 GB, and the encoders) run in the
   background, so generation starts right away once you answer.
   **Listen to them, especially for brand names**: TTS often gets them wrong, and a model trained
   on a wrong pronunciation misses the real wake word without any error. If they sound wrong,
   pick **Wrong, fix how it's said**: in English you choose the word and another reading, spell
   it the way it sounds (`SAN-tuh`: one vowel sound per syllable, the stressed one in capitals) or type ARPAbet, which also leaves out plain-text voices since they cannot follow it; in other
   languages you spell the phrase the way it should sound (`say`). Each fix is saved to the
   config and makes new samples. For other languages, which get no automatic close-sounding
   phrases, `setup` then asks for a few that must not wake the model (`hard_negatives`).
   Without a terminal (scripts, CI, notebooks) `setup` writes the samples, prints where they are
   and goes on; `--yes` skips them, `--preview` makes them and stops. `--eval` also generates the held-out test set, which
   includes the `hard_negatives`. If TTS requests still fail after retries, `setup` reports an
   error and removes the incomplete set; successfully generated clips remain cached for the
   next attempt. See [LiveKit usage and quota](#livekit-usage-and-quota).
2. **`train --type standard`** adapts the pretrained encoder `livekit-wakeword-encoder-standard`
   to the phrase, fine-tunes it on the generated speech (background speech streamed from public
   datasets, on-the-fly noise, reverberation, codec and microphone augmentation, quiet input
   and party scenes with several people talking included), calibrates it on held-out speech and on speech-free noise so a score of 0.5 means
   about `target_fpph` (default 0.5) false alarms per hour in both, and exports `<name>.onnx`: one
   stateful streaming model for the [clients](..).
3. **`train --type micro`** does the same from `livekit-wakeword-encoder-micro`, with the phrase's
   standard model as its teacher (trained first if it does not exist), and exports
   `<name>_micro.tflite` (int8; needs the `tflite` extra) plus
   `<name>_micro.onnx`, for the [ESP32 client](../esp32).
4. **`eval`** scores a model on the phrase's held-out test set (unseen voices, noise and rooms,
   confusables, real conversational speech) and prints the bench score (recall at 0.5 false alarms
   per hour) and the numbers at the 0.5 threshold. `--media DIR` adds false alarms per hour on
   long-form TV, music and podcasts (`lkwb media -o DIR` builds that set once; it downloads a
   gated Hugging Face dataset, so log in with `hf auth login` and accept its terms first).

## Flags

Use `--wakeword` (or `-w`) to select the phrase for `setup`, `train` and `eval`. Run these commands
from the same directory so they can find the settings saved by `setup`. Each command has
`--help`, for example `livekit-wakeword train --help`.

| Command | Option | Behavior |
|---|---|---|
| `setup` | `--language`, `-l` | Language of the phrase (ISO 639-1, such as `es` or `ja`); defaults to `en` for a new config. See [multilingual wake words](../../README.md#train-a-wake-word). |
| `setup` | `--pronounce WORD=ARPABET` | Pronunciation of an English word outside the dictionary, such as `"zork=Z AO1 R K"`; repeat for several words. Saved in the config. |
| `setup` | `--say TEXT` | Languages other than English: what the voices say instead of the phrase, spelt the way it sounds, such as `"hola laivkit"`; the phrase and model name stay. `""` clears it. Saved in the config. |
| `setup` | `--yes`, `-y` | Generate without the samples and the question. |
| `setup` | `--preview` | Only make the samples to listen to, then stop. |
| `setup` | `--hard-negative PHRASE` | A close-sounding phrase the model must not fire on, such as `"hey rabbit"` or `"喂小机"`; repeat for several. Added to `hard_negatives` in the config. |
| `setup` | `--plan` | TTS concurrency preset: `build` (5 requests), `ship` (20), or `scale` (50). Defaults to `build` for a new config. |
| `setup` | `--concurrency` | Concurrent TTS requests; overrides the plan's preset. |
| `setup` | `--clips N` | Multiply the default training clip counts by `N`; accepts decimals of at least `0.1`. |
| `setup` | `--eval` | Also generate the held-out test set. |
| `train` | `--type`, `-t` | `standard` (default) exports ONNX; `micro` exports int8 TFLite and a host ONNX model. |
| `train` | `--steps` | Override fine-tuning steps for the selected model type. Both types default to 5,000. |
| `train` | `--out`, `-o` | Directory for exported models; defaults to the saved `output_dir`, or the current directory for a new config. |
| `eval` | `--type`, `-t` | Select the standard (default) or micro model path from the config. |
| `eval` | `--model`, `-m` | Evaluate a specific model file instead of the path selected by `--type`. |
| `eval` | `--media DIR` | Also measure false alarms on long-form media prepared with `lkwb media` (needs a Hugging Face login). |
| `eval` | `--json` | Print the full evaluation summary as JSON. |
| all | `--verbose`, `-v` | Before the command (`livekit-wakeword -v setup ...`): also print progress logs. |
| `listen` | Model file paths | Listen for one or more standard ONNX models. |
| `listen` | `--threshold` | Detection score threshold; defaults to `0.5`. |

For example, generate four times the default training speech and write the model to `./models`:

```bash
livekit-wakeword setup --wakeword "hey robot" --clips 4 --eval
livekit-wakeword train --wakeword "hey robot" --out ./models
livekit-wakeword eval --wakeword "hey robot" --model ./models/hey_robot.onnx
uvx --from "livekit-wakeword[listener]" livekit-wakeword listen ./models/hey_robot.onnx
```

`--clips 4` sets `n_positive` to 2,000, `n_confusable` to 2,000 and `n_sentence` to 600, four times
the defaults of 500, 500 and 150. Positive clips come from two sets, or one doubled set when
plain-text generation is unavailable, giving 4,000 wake-word clips in total. The multiplier
always applies to the defaults, not the previous run's counts. It does not change the test set.

When the requested counts differ from the cached data, `setup` regenerates the affected training
sets and removes the saved standard training checkpoint, so micro training can build a new
teacher. Repeating `setup` with unchanged counts reuses the cached speech; omitting `--clips`
keeps the saved counts. More clips require more speech generation; use `eval` to measure their
effect on detection and false alarms.

`--out` and `--steps` apply only to that training command; they do not update the saved YAML.
After using `--out`, pass the exported file to `eval --model` and `listen`, as above.

A wake word in another language takes its code with `--language`. Confusables are generated
automatically for English only, so give close-sounding phrases with `--hard-negative` (or under
`hard_negatives` in the config); change a sound, not only the tone, and skip homophones. English
phrases can take them too, on top of the automatic ones:

```bash
livekit-wakeword setup --wakeword "嘿小机" --language zh --eval \
  --hard-negative "喂小机" --hard-negative "嘿小七" --hard-negative "嘿小弟" \
  --hard-negative "小机" --hard-negative "嘿小"
livekit-wakeword train --wakeword "嘿小机"
livekit-wakeword eval --wakeword "嘿小机"
```

To change them later, edit `hard_negatives` in `嘿小机.yaml` (or add more with `--hard-negative`),
then run `setup` again, then `train`. `train` never generates speech: when the speech no longer
matches the config, it stops and names the `setup` command to run. The test set holds the same
hard negatives, so `eval` measures how well the model rejects your list. `eval` (and
`setup --eval`) regenerates the test set when the list changes, so scores from before and after
are not directly comparable.

## The config file

`setup` writes settings to `<name>.yaml` in the current directory, such as `hey_robot.yaml`.
Later commands load that file when you pass the same phrase. You can use the CLI without writing
YAML yourself. To load another file, use `--config PATH` (or `-c`) with `setup`, `train` or `eval`;
this option is supported but hidden from `--help`.

Edit the file to set options without a flag, such as `target_fpph` or `data_dir`, or to save defaults
for later commands. For example, setting `output_dir` here lets training and evaluation use the
same directory without additional flags.

| field | default | |
|---|---|---|
| `language` | `en` | Selects voices that speak the language. At least one Cartesia or Rime voice must support it. |
| `pronunciations` | none | ARPAbet for English words outside the dictionary, e.g. `zork: Z AO1 R K` (`setup --pronounce`) |
| `say` | none | languages other than English: what the voices say instead of the phrase, spelt the way it sounds (`setup --say`) |
| `hard_negatives` | none | close-sounding phrases the model must not fire on, e.g. `[hey rabbit]` or `[喂小机, 嘿小七]` (`setup --hard-negative`); English adds automatic ones, other languages have only these. English words outside the dictionary need `pronunciations`. Run `setup` after changing them |
| `plan` / `concurrency` | `build` / none | LiveKit plan sets concurrent TTS requests (build 5, ship 20, scale 50); `concurrency` overrides it |
| `n_positive`, `n_confusable`, `n_sentence` | 500, 500, 150 | generated clips per category (`--clips` scales all three; `n_positive` doubles for phrases with no plain-text positives, e.g. brand names) |
| `steps`, `micro_steps` | 5000, 5000 | fine-tuning steps |
| `target_fpph` | 0.5 | calibration target in false alarms per hour at score 0.5; measured rates can differ on other audio |
| `output_dir`, `data_dir` | `.`, the cache | where models and datasets go |

## Time

On one data-center GPU a new phrase takes about 11 minutes to a standard model: 6 minutes of
speech generation (at the `build` plan's 5 concurrent requests) and 5 of training, calibration
and export. A micro model adds about 7 minutes. The first run also downloads about 4 GB of noise,
room and speech sources once.

On an Apple silicon Mac, training runs on the GPU (MPS). On an M4 Pro a standard model takes
about 36 minutes after the same speech generation, and a micro model about 1.5 hours more
(0.87 s per training step, plus about 6 minutes for the TFLite export).

## LiveKit usage and quota

Speech generation uses LiveKit Inference TTS with your LiveKit Cloud project credentials.
With the default settings, each phrase needs about 1,650 training clips and another 1,150
for the held-out test set (`--eval`). `--clips N` scales the training counts only; actual counts
can be lower for languages without automatic confusables when no `hard_negatives` are supplied.
Before generating speech, check your project's usage in the [LiveKit Cloud
dashboard](https://cloud.livekit.io). See [LiveKit quotas and
limits](https://docs.livekit.io/deploy/admin/quotas-and-limits/) for allowances and concurrency
limits, and [pricing](https://livekit.io/pricing) for current rates.

Before generating, `setup` sends one test request, so wrong credentials, a used-up allowance or
no network stop it within seconds, with the gateway's error:

```text
LiveKit Inference TTS refused a test request (cartesia/sonic-3: ... 401 Unauthorized ...). ...
```

If TTS requests still fail after retries during generation, `setup` reports how many clips
failed, for example:

```text
TTS produced no speech for 'hey robot' (natural train set: 1650 clips failed, none made). ...
```

or `150 of 1650 clips failed TTS ...` if some clips succeeded. The incomplete dataset is
removed so `train` cannot use it. Successfully generated clips remain in the bench's TTS
cache at `~/.cache/livekit-wakeword/lkwb/`, shared by every run wherever you start it.

Check the TTS errors in the output to identify the cause:

- **Credentials:** verify that `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` belong
  to the intended project. To refresh them, run `lk cloud auth` and `lk app env -w`, then export
  them with `set -a && source .env.local && set +a`.
- **Usage allowance:** check the dashboard. If you have reached a usage cap, increase the
  allowance or wait for it to reset before retrying.
- **Concurrency limit:** lower `--concurrency` to fit your project's available TTS capacity.
  Changing `--plan` selects a concurrency preset; it does not change your Cloud subscription.
- **Connection errors:** check your network, proxy and firewall settings.

After addressing the error, rerun the same `setup` command from the same directory. Keep
`~/.cache/livekit-wakeword/lkwb/` so the retry can reuse successful clips and request only the missing speech.

## Requirements

- A CUDA GPU or an Apple silicon Mac.
- LiveKit Cloud credentials (`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`) and sufficient
  TTS allowance. See [Get LiveKit credentials](../../README.md#train-a-wake-word) and
  [LiveKit usage and quota](#livekit-usage-and-quota).
- Python 3.12+ for dataset generation (`livekit-wakeword-bench`).
- Network access for the one-time encoder download from the GitHub release. To use your own copy
  instead, point `LIVEKIT_WAKEWORD_ENCODERS` at a directory with `standard/` and `micro/`.
