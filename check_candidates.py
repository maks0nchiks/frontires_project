import json
from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "corpus_candidates.json"


with open(CORPUS_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)


print("Всего записей:", len(records))

ids = [record["id"] for record in records]
print("Уникальных ID:", len(set(ids)))

word_counts = [len(record["text"].split()) for record in records]

print("Минимум слов:", min(word_counts))
print("Максимум слов:", max(word_counts))
print("Среднее количество слов:", round(sum(word_counts) / len(word_counts), 1))

print("\nРаспределение по объёму:")

for record, count in zip(records, word_counts):
    print(f"{record['id']}: {count} слов")

print("\nПроверка записей:")

for record in records:
    problems = []

    for field in ("id", "text", "source"):
        if not record.get(field):
            problems.append(f"пустое поле {field}")

    if len(record.get("text", "").split()) < 80:
        problems.append("слишком короткий текст")

    if problems:
        print(record.get("id"), "—", ", ".join(problems))

print("\nИсточники:")
source_counts = Counter(
    record["source"].split(", стр.")[0]
    for record in records
)

for source, count in source_counts.items():
    print(f"{source}: {count}")
