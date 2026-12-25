"""Compare the tables of README.md and docs/ with the source. Standard library only."""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = (ROOT / "ovos_stt_plugin_fasterwhisper" / "__init__.py").read_text(encoding="utf-8")
LEADERS = ["pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE",
           "nl-NL", "da-DK", "kab", "hi-IN", "bn-IN", "mwr"]

errors = []


def check(label, documented, actual):
    count = 1 if isinstance(actual, str) else len(actual)
    print(f"{label}: compared {count} item(s)")
    if documented != actual:
        errors.append(f"{label}\n  documented: {documented}\n  source:     {actual}")


def table(page, header):
    """Rows of the markdown table whose header row starts with `header`."""
    lines = (ROOT / page).read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(header)), None)
    if start is None:
        errors.append(f"{page}: no table with header {header}")
        return []
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip().strip("`") for cell in line.strip("|").split("|")])
    return rows


def literal(value):
    if isinstance(value, bool):
        return str(value).lower()
    return f'"{value}"' if isinstance(value, str) else str(value)


tree = ast.parse(SOURCE)
classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
stt = classes["FasterWhisperSTT"]

languages = next(
    [key.value for key in node.value.keys]
    for node in stt.body
    if isinstance(node, ast.Assign) and node.targets[0].id == "LANGUAGES"
)

defaults = {}
for node in ast.walk(stt):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get" and ast.unparse(node.func.value) == "self.config"
            and len(node.args) == 2):
        defaults[node.args[0].value] = literal(node.args[1].value)
    if (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
            and ast.unparse(node.values[0]) == "self.config.get('model')"):
        defaults["model"] = literal(node.values[1].value)

classifier_model = next(
    literal(ast.literal_eval(node.values[1])["model"])
    for node in ast.walk(classes["FasterWhisperLangClassifier"])
    if isinstance(node, ast.BoolOp) and isinstance(node.values[1], ast.Dict)
)

check("README configuration keys",
      {row[0]: row[1] for row in table("README.md", "| Key |")},
      defaults)

classifier_keys = ("model", "use_cuda", "compute_type", "cpu_threads")
check("language-detection configuration keys",
      {row[0]: row[1] for row in table("docs/language-detection.md", "| Key |")},
      {key: classifier_model if key == "model" else defaults[key] for key in classifier_keys})

project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
check("python.md entry points",
      sorted(tuple(row) for row in table("docs/python.md", "| Group |")),
      sorted((group, name, target.split(":")[1])
             for group, items in project["entry-points"].items()
             for name, target in items.items()))

methods = {node.name: [arg.arg for arg in node.args.args if arg.arg != "self"]
           for node in stt.body if isinstance(node, ast.FunctionDef)}
documented_methods = {}
for row in table("docs/python.md", "| Method |"):
    name, args = re.match(r"(\w+)\((.*)\)", row[0]).groups()
    documented_methods[name] = [arg.split("=")[0].strip() for arg in args.split(",")]
check("python.md methods", documented_methods,
      {name: methods.get(name) for name in ("execute", "detect_language")})

check("languages.md leader languages",
      [tuple(row) for row in table("docs/languages.md", "| Tag |")],
      [(tag, tag.split("-")[0], "Yes" if tag.split("-")[0] in languages else "No")
       for tag in LEADERS])

rows = table("docs/languages.md", "| Language |")
check("languages.md codes to watch (fixed list)",
      [(row[0], row[1], row[2]) for row in rows],
      [("Hebrew", "he", "iw"), ("Norwegian Bokmål", "no", "nb")])
# the prose under that table depends on these members of LANGUAGES
check("LANGUAGES members behind that text",
      {code: code in languages for code in ("iw", "he", "yue", "no", "nb", "jw", "jv", "tl", "fil")},
      {"iw": True, "he": False, "yue": False, "no": True, "nb": False, "jw": True, "jv": False,
       "tl": True, "fil": False})

models = (ROOT / "docs/models.md").read_text(encoding="utf-8")
index = (ROOT / "docs/index.md").read_text(encoding="utf-8")
block = json.loads(re.search(r"```json\n(.*?)```", models, re.S).group(1))["stt"]["ovos-stt-plugin-fasterwhisper"]
check("models.md configuration keys", {key: key in defaults for key in block}, {key: True for key in block})
check("models.md default model", re.search(r"STT plugin uses `([^`]+)`", models).group(1),
      defaults["model"].strip('"'))
check("models.md default compute type", re.search(r"with the `([^`]+)` compute type", models).group(1),
      defaults["compute_type"].strip('"'))
check("index.md default model", re.search(r"default model is `([^`]+)`", index).group(1),
      defaults["model"].strip('"'))

for error in errors:
    print(f"FAIL {error}")
print(f"differences: {len(errors)}")
sys.exit(1 if errors else 0)
