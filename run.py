"""Run a numbered step from the repository root, keeping successful stdout in UTF-8."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
parser = argparse.ArgumentParser()
parser.add_argument("step", type=int, choices=range(1, 7))
step = parser.parse_args().step
logs = Path("results")
logs.mkdir(exist_ok=True)
readme = Path("README.md")

def update(text, key, content):
    a, b = f"<!-- {key} -->", f"<!-- /{key} -->"
    start = text.index(a) + len(a)
    end = text.index(b, start)
    return text[:start] + "\n" + content + "\n" + text[end:]

def report(n, output):
    if not output:
        return "_Вивід з’явиться після запуску кроку %02d._" % n
    return "<details><summary>Вивід кроку %02d</summary>\n\n````text\n%s\n````\n\n</details>" % (n, output.strip())

if step > 1 and not (logs / f"{step-1:02}.txt").exists():
    sys.exit(f"Спочатку виконайте крок {step-1} через run.py")
if step >= 3:
    from dotenv import dotenv_values
    key = os.getenv("PINECONE_API_KEY") or dotenv_values(".env").get("PINECONE_API_KEY")
    if not key or key == "your-api-key-here":
        sys.exit("Заповніть PINECONE_API_KEY у файлі .env")

script = next(Path("scripts").glob(f"{step:02}_*.py"))
doc = readme.read_text(encoding="utf-8")
for n in range(step, 7):
    doc = update(doc, str(n), report(n, ""))
    (logs / f"{n:02}.txt").unlink(missing_ok=True)
doc = update(doc, "leaders", "_Таблиця формується на кроці 06._")
(logs/"leaders.json").unlink(missing_ok=True)
readme.write_text(doc, encoding="utf-8")
proc = subprocess.Popen([sys.executable, "-u", str(script)], stdout=subprocess.PIPE,
                        encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
out = []
for line in proc.stdout:
    out.append(line)
    print(line, end="", flush=True)
if proc.wait():
    sys.exit(proc.returncode)
output = "".join(out)
doc = update(doc, str(step), report(step, output))
if step == 6:
    leaders = json.loads((logs/"leaders.json").read_text(encoding="utf-8"))
    table = ["| Запит | BM25 | SPECTER2 | RRF (k=60) |", "|---|---|---|---|"]
    for row in leaders:
        table.append("| " + " | ".join(v.replace("|", r"\|") for v in row) + " |")
    doc = update(doc, "leaders", "\n".join(table))
readme.write_text(doc, encoding="utf-8")
(logs / f"{step:02}.txt").write_text(output, encoding="utf-8")
