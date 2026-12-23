# Models

<!-- agent-hint
covers: values of the model key, model download, GPU and CPU settings
source: ovos_stt_plugin_fasterwhisper/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: languages.md, python.md
-->

This page tells you which value to give the `model` key, and how to run the model on a GPU or a CPU.

## The model key

The `model` key accepts one of these values:

- A model name that faster-whisper knows, for example `base.en`, `small` or `large-v3`.
- A Hugging Face repo ID of a model in the Faster Whisper format, for example `projecte-aina/faster-whisper-large-v3-ca-3catparla`.
- The path of a local folder that holds a model in the Faster Whisper format.

When you set no model, the STT plugin uses `large-v3-turbo`. A value that is not a known name, a repo ID or a folder stops the plugin from loading.

The installed faster-whisper decides which names it knows. This command prints them:

```bash
python3 -c "from faster_whisper import available_models; print(available_models())"
```

A model in another format must be converted first. See [model conversion](https://github.com/SYSTRAN/faster-whisper?tab=readme-ov-file#model-conversion), or pick a [compatible model on Hugging Face](https://huggingface.co/models?pipeline_tag=automatic-speech-recognition&sort=modified&search=faster-whisper).

A model with a name that ends in `.en` knows English only. It transcribes in English for each language that you give.

## Model files

For a name or a repo ID, faster-whisper downloads the model at the first load. The files go to the Hugging Face cache, in `~/.cache/huggingface` by default. The plugin sets no other download folder.

The download shows no progress bar, so the first start can seem to stop. See [issue 3](https://github.com/OpenVoiceOS/ovos-stt-plugin-fasterwhisper/issues/3).

## GPU and CPU

The model runs on the CPU with the `int8` compute type by default. To use an NVIDIA GPU, set `use_cuda` to `true`. The GPU needs the libraries that the [faster-whisper GPU section](https://github.com/SYSTRAN/faster-whisper?tab=readme-ov-file#gpu) lists.

This example runs the `large-v3` model on a GPU:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-fasterwhisper",
    "ovos-stt-plugin-fasterwhisper": {
      "model": "large-v3",
      "use_cuda": true,
      "compute_type": "float16",
      "beam_size": 5,
      "cpu_threads": 4
    }
  }
}
```

For the values of `compute_type`, see [CTranslate2 quantization](https://opennmt.net/CTranslate2/quantization.html).

---
[Home](index.md) · [Next →](languages.md)
