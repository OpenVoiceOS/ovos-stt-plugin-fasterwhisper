# FasterWhisper STT plugin

<!-- agent-hint
covers: what the plugin does, install, configuration keys, one Python example
source: ovos_stt_plugin_fasterwhisper/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) plugin changes speech into text with [Faster Whisper](https://github.com/SYSTRAN/faster-whisper), a fast engine for [OpenAI Whisper](https://github.com/openai/whisper) models. The model runs on your machine. The same package has an audio transformer that detects the spoken language.

## Install

```bash
uv pip install ovos-stt-plugin-fasterwhisper
```

Install it in the Python environment that runs your listener or STT server, then restart that service. For a model name or a repo ID, the first load downloads the model from Hugging Face. That load needs internet access.

## Configuration

Set the plugin in `mycroft.conf`:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-fasterwhisper",
    "ovos-stt-plugin-fasterwhisper": {}
  }
}
```

Put the keys in the `ovos-stt-plugin-fasterwhisper` block:

| Key | Default | Effect |
| :--- | :--- | :--- |
| `model` | `"large-v3-turbo"` | Model name, Hugging Face repo ID or local folder. See [Models](docs/models.md). |
| `use_cuda` | `false` | `true` runs the model on an NVIDIA GPU. |
| `compute_type` | `"int8"` | Number format that the engine uses for the model. |
| `cpu_threads` | `4` | Number of CPU threads for the model. |
| `beam_size` | `5` | Beam size of the decoder. |
| `vad_filter` | `false` | `true` removes the parts without speech before the transcription. |

The `lang` key gives the language of the audio when the caller gives none. Its default is the top-level `lang` of `mycroft.conf`. ovos-dinkum-listener always gives a language, so set the top-level `lang` for it. See [Languages](docs/languages.md).

## Example

This script reads a WAV file and prints the transcription:

```python
from ovos_plugin_manager.utils.audio import AudioFile
from ovos_stt_plugin_fasterwhisper import FasterWhisperSTT

stt = FasterWhisperSTT(config={"model": "small"})
with AudioFile("jfk.wav") as source:
    audio = source.read()

print(stt.execute(audio, language="en"))
```

The file [`jfk.wav`](jfk.wav) is in this repository.

The plugin transcribes a complete recording. It does not transcribe a stream. It does not change the sample rate, so give it 16000 Hz mono audio.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Models](docs/models.md) | Which `model` values work, where the files go, GPU and CPU settings |
| [Languages](docs/languages.md) | How the plugin chooses the language, and which codes to give |
| [Language detection](docs/language-detection.md) | The audio transformer that detects the spoken language |
| [Python use](docs/python.md) | The classes, their methods and the entry points |
| [OpenVoiceOS technical manual](https://openvoiceos.github.io/beta-technical-manual/stt-plugins-reference/) | This plugin next to the other STT plugins |

## Credits

- [Faster Whisper](https://github.com/SYSTRAN/faster-whisper) by SYSTRAN runs the models.
- [Whisper](https://github.com/openai/whisper) by OpenAI is the speech recognition model.
- [ovos-plugin-manager](https://github.com/OpenVoiceOS/ovos-plugin-manager) loads the plugin.
- [ovos-dinkum-listener](https://github.com/OpenVoiceOS/ovos-dinkum-listener) is the OpenVoiceOS listener that runs STT plugins and audio transformers.

## License

Apache-2.0. See [LICENSE](LICENSE).
