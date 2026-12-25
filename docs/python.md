# Python use

<!-- agent-hint
covers: FasterWhisperSTT, FasterWhisperLangClassifier and the entry points
source: ovos_stt_plugin_fasterwhisper/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: languages.md, language-detection.md
-->

This page shows how to call the plugin from Python code.

## Detect the language and transcribe

```python
from ovos_plugin_manager.utils.audio import AudioFile
from ovos_stt_plugin_fasterwhisper import FasterWhisperSTT

stt = FasterWhisperSTT(config={"model": "small"})
with AudioFile("jfk.wav") as source:
    audio = source.read()

code, probability = stt.detect_language(audio, valid_langs=["en-US", "pt-PT"])
print(code, probability)
print(stt.execute(audio, language=code))
```

`config` takes the keys of the plugin block in `mycroft.conf`. See the [README](../README.md).

## FasterWhisperSTT

| Method | Returns |
| :--- | :--- |
| `execute(audio, language=None)` | The transcription as one string. With `language="auto"`, it detects the language first. |
| `detect_language(audio, valid_langs=None)` | A tuple of language code and probability. |

`audio` is an `AudioData` object of ovos-plugin-manager. Give it 16000 Hz mono audio: the plugin does not change the sample rate.

`detect_language` obeys these rules:

- Without `valid_langs`, the candidates are all the languages of the plugin.
- It keeps the first part of each tag in `valid_langs`.
- It reads the first 30 seconds of the audio.
- It scales the probabilities so that the candidates add to 1.
- An English-only model always returns `("en", 1)`.
- It raises `IndexError` when the model knows none of the candidates.

## FasterWhisperLangClassifier

This class is the audio transformer. It takes raw 16000 Hz, 16-bit mono PCM bytes:

```python
from ovos_stt_plugin_fasterwhisper import FasterWhisperLangClassifier

classifier = FasterWhisperLangClassifier()
code, probability = classifier.detect(audio.get_raw_data(), valid_langs=["en", "pt"])
```

Here `audio` is the object of the first example.

## Entry points

| Group | Name | Object |
| :--- | :--- | :--- |
| `opm.stt` | `ovos-stt-plugin-fasterwhisper` | `FasterWhisperSTT` |
| `opm.stt.config` | `ovos-stt-plugin-fasterwhisper.config` | `FasterWhisperSTTConfig` |
| `opm.transformer.audio` | `ovos-audio-transformer-plugin-fasterwhisper` | `FasterWhisperLangClassifier` |

`FasterWhisperSTTConfig` holds one entry for each pair of a language and a model name. Configuration tools read it to list the choices.

---
[← Prev](language-detection.md) · [Home](index.md)
