# scripts/01_prepare_data.py
import json
import os
import random
from zipfile import ZipFile
from pathlib import Path
from contextlib import contextmanager
import io
import pandas as pd
from tqdm import tqdm

INPUT_FILE  = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000

# The snapshot is ordered by arXiv id, so its first 10 000 lines are all papers
# from spring 2007 (mostly physics). To get a subset where year and category
# filters are meaningful, take a uniform random sample of papers whose primary
# category is listed here. Set to None to take the first MAX_RECORDS records.
CATEGORIES = {"cs.LG", "cs.CV", "cs.CL", "cs.AI", "cs.NE", "stat.ML"}
RANDOM_SEED = 42

os.makedirs("data", exist_ok=True)

def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            # Рік стоїть на 4-й позиції після split по пробілу
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(paper.get("update_date", "2000-01-01")[:4])

def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last  = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        return ", ".join(parts)
    # Запасний варіант: сирий рядок авторів
    return paper.get("authors", "").replace("\n", " ")

rng = random.Random(RANDOM_SEED)
matched = 0  # number of suitable records seen so far (for reservoir sampling)

records = []
@contextmanager
def snapshot():
    if Path(INPUT_FILE).is_file():
        with open(INPUT_FILE, encoding="utf-8") as stream:
            yield stream
    else:
        with ZipFile("arxiv.zip") as archive:
            member = next(n for n in archive.namelist() if Path(n).name == INPUT_FILE)
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8") as stream:
                yield stream

with snapshot() as f:
    for line in tqdm(f, desc="Читаємо датасет"):
        if CATEGORIES is None and len(records) >= MAX_RECORDS:
            break
        line = line.strip()
        if not line:
            continue
        paper = json.loads(line)

        abstract = (paper.get("abstract") or "").strip()
        title    = (paper.get("title") or "").strip()

        # Пропускаємо записи без анотації або заголовка
        if not abstract or not title:
            continue

        # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
        # Беремо першу як основну
        categories_raw = paper.get("categories", "unknown")
        primary_category = ((categories_raw or "").split() or ["unknown"])[0]

        if CATEGORIES is not None and primary_category not in CATEGORIES:
            continue

        record = {
            "id":       paper["id"],
            "title":    " ".join(title.split()),
            "abstract": " ".join(abstract.split()),
            "authors":  format_authors(paper),
            "year":     extract_year(paper),
            "category": primary_category,
        }

        # Reservoir sampling: every suitable record ends up in the subset
        # with the same probability MAX_RECORDS / matched, in a single pass.
        matched += 1
        if len(records) < MAX_RECORDS:
            records.append(record)
        else:
            slot = rng.randrange(matched)
            if slot < MAX_RECORDS:
                records[slot] = record

if len(records) < 5000:
    raise ValueError("Менше 5000 придатних статей. Перевірте повноту snapshot.")
df = pd.DataFrame(records)
if not df.id.is_unique:
    raise ValueError("Повторні arXiv ID")
from datetime import date
n_recent = ((df.year.between(date.today().year - 4, date.today().year)) & (df.category == "cs.LG")).sum()
n_old = (df.year < 2015).sum()
print(f"Кандидати для фільтрів: A={n_recent}, B={n_old}")
if min(n_recent, n_old) < 5:
    raise ValueError("Недостатньо статей для порівняння обох топ-5")
print(f"\nЗавантажено статей: {len(df)}")
print(f"\nРозподіл за категоріями (топ-10):")
print(df["category"].value_counts().head(10))
print(f"\nРозподіл за роками:")
print(df["year"].value_counts().sort_index())
print(f"\nПриклад запису:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
