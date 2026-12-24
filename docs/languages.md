# Languages

<!-- agent-hint
covers: how the plugin chooses a language, the codes that work
source: ovos_stt_plugin_fasterwhisper/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: language-detection.md, models.md
-->

This page tells you how the plugin chooses the language of the audio, and which language codes to give.

## How the plugin chooses the language

The plugin uses the first value that exists:

1. The `language` argument of the call.
2. The `lang` key of the plugin block, or of the `stt` section.
3. The top-level `lang` of `mycroft.conf`.

ovos-dinkum-listener gives a language with each request, so it does not use the `lang` key of the plugin block. It gives the top-level `lang`, or the language that the [language detection](language-detection.md) transformer finds. After the listener reloads the STT plugin for a configuration change, a `lang` key in the `stt` section replaces the top-level `lang`. To detect the language of each command with this listener, use the transformer.

The `lang` key applies to a program that calls the plugin without a `language` argument. When the value is `auto`, the plugin detects the language from the audio.

The plugin keeps only the first part of the tag. For example, `pt-PT` and `pt-BR` both become `pt`. With a multilingual model, Faster Whisper raises an error for a code that it does not know.

## Leader languages

| Tag | Code that Whisper gets | Supported |
| :--- | :--- | :--- |
| `pt-PT` | `pt` | Yes |
| `pt-BR` | `pt` | Yes |
| `es-CO` | `es` | Yes |
| `fr-FR` | `fr` | Yes |
| `it-IT` | `it` | Yes |
| `de-DE` | `de` | Yes |
| `nl-NL` | `nl` | Yes |
| `da-DK` | `da` | Yes |
| `kab` | `kab` | No |
| `hi-IN` | `hi` | Yes |
| `bn-IN` | `bn` | Yes |
| `mwr` | `mwr` | No |

The plugin lists all its language codes in the `LANGUAGES` table of [the source](../ovos_stt_plugin_fasterwhisper/__init__.py). This command prints them:

```bash
python3 -c "from ovos_stt_plugin_fasterwhisper import FasterWhisperSTT as S; print(sorted(S.available_languages))"
```

## Codes to watch

| Language | Give | Do not give |
| :--- | :--- | :--- |
| Hebrew | `he` | `iw` |
| Norwegian Bokmål | `no` | `nb` |

The list of the plugin holds `iw` for Hebrew, but Faster Whisper knows only `he`. The list does not hold `yue` (Cantonese). Thus automatic detection over the full list never gives Hebrew or Cantonese. In Python code, you can give `valid_langs` with `he` or `yue` to [`detect_language`](python.md). For `yue`, the model must also know Cantonese.

Faster Whisper knows Javanese as `jw`. A `lang` key with the value `jw` does not work: ovos-plugin-manager changes it to `jv`, and Faster Whisper does not know `jv`. With ovos-plugin-manager 2.2.0 and ovos-utils 0.8.5, a `lang` key with the value `tl` (Tagalog) becomes `fil` and fails in the same way.

In Python code, give `jw` or `tl` as the `language` argument of `execute`. When `secondary_langs` holds `jw` or `tl`, the [language detection](language-detection.md) transformer can also give that code to the plugin.

---
[← Prev](models.md) · [Home](index.md) · [Next →](language-detection.md)
