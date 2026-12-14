import re
from pathlib import Path
from pypdf import PdfReader


BASE_DIR = Path(__file__).resolve().parent
SOURCES_DIR = BASE_DIR / "sources"
OUTPUT_DIR = SOURCES_DIR / "text"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    lines = text.splitlines()
    cleaned = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if re.match(r"\d{2}\.\d{2}\.\d{4},", line):
            continue

        if line.startswith("https://physics.ru/"):
            continue

        if line.startswith(("Главная", "Доступ к бесплатным урокам")):
            continue

        if "© Физикон" in line:
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def main():
    pdf_files = sorted(SOURCES_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("В папке sources не найдены PDF-файлы")

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = clean_text(text)

            pages.append(
                f"===== СТРАНИЦА {page_number} =====\n{text}"
            )

        output_path = OUTPUT_DIR / f"{pdf_path.stem}.txt"
        output_path.write_text(
            "\n\n".join(pages),
            encoding="utf-8"
        )

        print(f"Обработан: {pdf_path.name}")

    print("\nИзвлечение завершено.")


if __name__ == "__main__":
    main()
