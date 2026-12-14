import json
import re
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "corpus.json"

MIN_WORDS = 80
MAX_WORDS = 180
MIN_RECORDS = 50
MAX_RECORDS = 100

EXPECTED_SECTIONS = {f"2.{number}" for number in range(1, 9)}


def main():
    with open(CORPUS_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    errors = []

    if not isinstance(records, list) or not records:
        raise ValueError("Корпус должен быть непустым списком")

    print("Всего записей:", len(records))

    if not MIN_RECORDS <= len(records) <= MAX_RECORDS:
        errors.append(
            f"Количество записей должно быть от "
            f"{MIN_RECORDS} до {MAX_RECORDS}"
        )

    identifiers = set()
    word_counts = []
    section_counts = Counter()

    for number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            errors.append(f"Запись {number} не является словарём")
            continue

        record_id = record.get("id")
        text = record.get("text")
        source = record.get("source")

        if not isinstance(record_id, str) or not record_id.strip():
            errors.append(f"Запись {number}: некорректный ID")
        elif record_id in identifiers:
            errors.append(f"Повторяющийся ID: {record_id}")
        else:
            identifiers.add(record_id)

        if not isinstance(text, str) or not text.strip():
            errors.append(f"Запись {number}: пустой или некорректный текст")
        else:
            words = len(text.split())
            word_counts.append(words)

            if words < MIN_WORDS:
                errors.append(
                    f"{record_id}: слишком короткий текст ({words} слов)"
                )

            if words > MAX_WORDS:
                errors.append(
                    f"{record_id}: слишком длинный текст ({words} слов)"
                )

        if not isinstance(source, str) or not source.strip():
            errors.append(f"{record_id}: отсутствует источник")
        else:
            match = re.search(r"§\s*(\d+\.\d+)", source)

            if match:
                section_counts[match.group(1)] += 1
            else:
                errors.append(
                    f"{record_id}: не удалось определить раздел источника"
                )

    print("Уникальных ID:", len(identifiers))

    if word_counts:
        print("Минимум слов:", min(word_counts))
        print("Максимум слов:", max(word_counts))
        print(
            "Среднее количество слов:",
            round(sum(word_counts) / len(word_counts), 1)
        )

        print("\nРаспределение по объёму:")

        for record in records:
            if isinstance(record, dict) and isinstance(record.get("text"), str):
                print(
                    f"{record.get('id', 'Без ID')}: "
                    f"{len(record['text'].split())} слов"
                )

    print("\nРаспределение по разделам:")

    for section in sorted(section_counts):
        print(f"§{section}: {section_counts[section]} фрагментов")

    missing_sections = EXPECTED_SECTIONS - set(section_counts)

    if missing_sections:
        errors.append(
            "В корпусе отсутствуют разделы: "
            + ", ".join(sorted(missing_sections))
        )

    print("\nРезультат проверки:")

    if errors:
        print(f"Обнаружено проблем: {len(errors)}")

        for error in errors:
            print("-", error)

        raise SystemExit(1)

    print("Все проверки пройдены.")


if __name__ == "__main__":
    main()
