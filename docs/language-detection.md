# Language detection

<!-- agent-hint
covers: the audio transformer, its configuration and what the listener does with the result
source: ovos_stt_plugin_fasterwhisper/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: languages.md, python.md
-->

The audio transformer `ovos-audio-transformer-plugin-fasterwhisper` detects the language of each command before the transcription. Use it when people speak more than one language to the same device.

## Configuration

The top-level `audio_transformers` section needs ovos-dinkum-listener 0.8.2a2 or later. These releases are prereleases. Install the listener and the plugin in one command, so that uv selects an ovos-plugin-manager that both accept:

```bash
uv pip install --prerelease=allow "ovos-dinkum-listener>=0.8.2a2" ovos-stt-plugin-fasterwhisper
```

For the stable release 0.5.0, see [Stable listener release](#stable-listener-release).

Add the transformer to the `audio_transformers` section of `mycroft.conf`, and list your other languages in `secondary_langs`:

```json
{
  "secondary_langs": ["pt-PT"],
  "audio_transformers": {
    "ovos-audio-transformer-plugin-fasterwhisper": {}
  }
}
```

The block accepts these keys:

| Key | Default | Effect |
| :--- | :--- | :--- |
| `model` | `"small"` | Model that detects the language. |
| `use_cuda` | `false` | `true` runs the model on an NVIDIA GPU. |
| `compute_type` | `"int8"` | Number format that the engine uses for the model. |
| `cpu_threads` | `4` | Number of CPU threads for the model. |

The default `small` applies only to an empty block. When you set any key in the block, also set `model`. If you do not, the transformer loads `large-v3-turbo`.

To stop the transformer, set `"active": false` in its block, or remove the block.

The transformer loads its own model. It does not share the model of the STT plugin, so the two use memory separately.

## What the listener does with the result

```mermaid
flowchart LR
    A[Command audio] --> B[Transformer detects a language]
    B --> C{In lang or secondary_langs?}
    C -- Yes --> D[STT gets the detected language]
    C -- No --> E[STT gets the value of lang]
```

The transformer compares the audio with all the languages of the plugin. It reads the first 30 seconds. It adds `stt_lang` and `lang_probability` to the context of the command.

ovos-dinkum-listener uses `stt_lang` only when the language is the top-level `lang` or one of `secondary_langs`. In other cases it uses `lang`.

## Stable listener release

ovos-dinkum-listener 0.5.0 reads `listener.audio_transformers`, not the top-level section:

```json
{
  "secondary_langs": ["pt-PT"],
  "listener": {
    "audio_transformers": {
      "ovos-audio-transformer-plugin-fasterwhisper": {}
    }
  }
}
```

It gives the transformer no keys, so the transformer always uses the `small` model on the CPU. Releases before 0.8.2a2 do the same.

---
[← Prev](languages.md) · [Home](index.md) · [Next →](python.md)
