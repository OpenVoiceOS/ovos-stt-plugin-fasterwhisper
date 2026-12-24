# ovos-stt-plugin-fasterwhisper

This package is an OpenVoiceOS STT plugin that runs Whisper models with Faster Whisper. It also has an audio transformer that detects the spoken language.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_stt_plugin_fasterwhisper/__init__.py` | All the code: `FasterWhisperSTT`, `FasterWhisperLangClassifier`, `FasterWhisperSTTConfig` |
| `ovos_stt_plugin_fasterwhisper/version.py` | Package version |
| `pyproject.toml` | Metadata, dependencies and the three entry points |
| `test/test_plugin.py` | Tests of the two classes and of the audio conversion |
| `jfk.wav` | Audio file that the tests read |
| `docs/` | User documentation, with `docs/check_examples.py` |
| `.github/workflows/` | CI, which calls the shared workflows of `OpenVoiceOS/gh-automations` |

## Setup

```bash
uv venv
uv pip install --python .venv/bin/python -e '.[test]'
uv pip install --python .venv/bin/python pytest-cov ruff
```

## Test and lint

Run the commands from the repository root, because the tests open `jfk.wav` by a relative path. The tests download the `large-v3-turbo` and `small` models.

| Command | Workflow |
| :--- | :--- |
| `.venv/bin/pytest test/` | `build-tests.yml` |
| `.venv/bin/pytest --cov=ovos_stt_plugin_fasterwhisper test/` | `coverage.yml` |
| `.venv/bin/ruff check . --exclude _gh_automations` | `lint.yml` |

`python3 docs/check_examples.py` compares the documentation tables with the source. No workflow runs it, so run it after a change to a default, a language, a method or an entry point.

## Rules

- The release workflows (`release_workflow.yml`, `publish_stable.yml`) write `version.py`. Do not edit it.
- Open pull requests against `dev`.
- `opm-check.yml` checks that the plugin entry points load.
- `license_check.yml` and `pip_audit.yml` check the dependencies.
