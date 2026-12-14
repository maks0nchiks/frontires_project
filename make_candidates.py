import json
import re
import shutil
from pathlib import Path

from pypdf import PdfReader


BASE_DIR = Path(__file__).resolve().parent
SOURCES_DIR = BASE_DIR / "sources"
CONVERTED_DIR = BASE_DIR / "converted_txt"
OUTPUT_PATH = BASE_DIR / "corpus.json"

TARGET_WORDS = 120
MIN_WORDS = 80
MAX_WORDS = 180

# Формулы, которые в исходных PDF находятся в виде отдельных изображений.
# Они внесены вручную по изображениям в оригинальных страницах учебника.
# Обычный текст PDF по-прежнему извлекается автоматически через pypdf.
MANUAL_FORMULAS = {
    "2.1": {
        2: [
            "Частота гармонических колебаний равна f = 1 / T.",
            "Связь частоты, циклической частоты и периода: ω = 2πf = 2π / T.",
        ],
        4: [
            "Пример начальной фазы: φ'_0 = −π / 2 рад.",
            "Мгновенная скорость при движении вдоль оси: υ = Δx / Δt, при Δt → 0.",
            "Производная координаты по времени: dx(t) / dt = x'(t).",
            "Гармонический закон координаты: x(t) = x_m cos(ωt + φ_0).",
            "Скорость гармонического движения: υ(t) = x'(t) = −ωx_m sin(ωt + φ_0) = ωx_m cos(ωt + φ_0 + π / 2).",
            "Ускорение определяется как предел отношения изменения скорости ко времени: a = Δυ / Δt, при Δt → 0.",
            "Ускорение гармонического движения: a(t) = υ'(t) = x''(t) = −ω²x_m cos(ωt + φ_0) = −ω²x(t).",
        ],
    },
    "2.2": {
        2: [
            "Для груза на пружине второй закон Ньютона имеет вид ma = −kx = −mω_0²x.",
            "Собственная циклическая частота пружинного маятника: ω_0 = √(k / m).",
            "Период колебаний груза на пружине: T = 2π / ω_0 = 2π√(m / k).",
            "Растяжение пружины в положении равновесия для подвешенного груза: x_0 = mg / k.",
            "Ускорение является второй производной координаты: a(t) = x''(t).",
            "Уравнение движения груза на пружине: m x'' = −kx.",
            "Уравнение свободных колебаний: x'' + ω_0²x = 0.",
            "Квадрат собственной циклической частоты: ω_0² = k / m.",
        ],
        3: [
            "При начальном толчке скорость груза в положении равновесия равна v(0) = ±v_0.",
            "Амплитуда колебаний при начальной скорости v_0: x_m = √(m / k) v_0.",
            "Начальная фаза в этом случае: φ_0 = ±π / 2.",
            "Для крутильного маятника уравнение моментов имеет вид Iε = M_упр = −χθ, или Iθ'' = −χθ.",
            "Собственная частота крутильного маятника: ω_0 = √(χ / I).",
            "Период крутильных колебаний: T = 2π√(I / χ).",
        ],
    },
    "2.3": {
        1: [
            "В положении равновесия силы натяжения нити и тяжести уравновешивают друг друга: вектор T + вектор mg = 0.",
            "Угловое отклонение математического маятника связано с перемещением по дуге соотношением φ = x / l.",
            "Касательная составляющая силы тяжести и второй закон Ньютона: ma_τ = F_τ = −mg sin(x / l).",
        ],
        2: [
            "Для малых углов используется приближение sin φ ≈ φ, где φ = x / l.",
            "При малых колебаниях касательное ускорение и смещение связаны выражением a_τ = −(g / l)x.",
            "Квадрат собственной частоты математического маятника: ω_0² = g / l.",
            "Собственная циклическая частота математического маятника: ω_0 = √(g / l).",
            "Период малых колебаний математического маятника: T = 2π / ω_0 = 2π√(l / g).",
        ],
        4: [
            "Возвращающий момент физического маятника: M = −mgd sin φ; при малых углах M ≈ −mgdφ.",
            "Уравнение вращательного движения физического маятника: Iε = M = −mgdφ.",
            "Угловое ускорение является второй производной углового смещения: ε(t) = φ''(t).",
            "Уравнение малых колебаний физического маятника: φ'' + (mgd / I)φ = 0.",
            "Квадрат собственной циклической частоты физического маятника: ω_0² = mgd / I.",
            "Собственная циклическая частота физического маятника: ω_0 = √(mgd / I).",
            "Период малых колебаний физического маятника: T = 2π / ω_0 = 2π√(I / (mgd)).",
            "По теореме Штейнера момент инерции равен I = I_C + md².",
            "С учетом теоремы Штейнера собственная частота: ω_0 = √(mgd / (I_C + md²)).",
        ],
    },
    "2.4": {
        2: [
            "Полная энергия груза на пружине: E = E_k + E_p = mv² / 2 + kx² / 2; ω_0² = k / m.",
            "Максимальная потенциальная энергия пружины: (E_p)_max = kx_m² / 2.",
            "Максимальная кинетическая энергия: (E_k)_max = mv_m² / 2 = mω_0²x_m² / 2 = (E_p)_max.",
            "Полная энергия малых колебаний математического маятника: E = E_k + E_p = mv² / 2 + mgh = mv² / 2 + mgx² / (2l); ω_0² = g / l.",
            "Максимальная потенциальная энергия математического маятника: (E_p)_max = mgh_m = mgx_m² / (2l).",
            "Максимальная кинетическая энергия маятника: (E_k)_max = mv_m² / 2 = mω_0²x_m² / 2 = (E_p)_max.",
            "Закон координаты груза на пружине: x(t) = x_m cos(ω_0t), где ω_0² = k / m, а период T = 2π / ω_0.",
            "Потенциальная энергия груза на пружине: E_p(t) = kx² / 2 = kx_m² cos²(ω_0t) / 2 = kx_m²(1 + cos(2ω_0t)) / 4.",
            "Кинетическая энергия груза на пружине: E_k(t) = mv² / 2 = mω_0²x_m² sin²(ω_0t) / 2 = kx_m²(1 − cos(2ω_0t)) / 4.",
            "При отсутствии трения сумма энергий сохраняется: E_p(t) + E_k(t) = E = const.",
        ],
        3: [
            "Добротность колебательной системы: Q = πN = πτ / T, где N — число колебаний за время затухания τ.",
            "Энергетическое определение добротности: Q = 2π умножить на отношение запаса энергии к потере энергии за один период колебаний.",
        ],
    },
    "2.5": {
        2: [
            "Ускорение тела связано со второй производной координаты: a(t) = x''(t).",
            "Уравнение вынужденных колебаний груза на пружине: x'' + ω_0²x = A cos(ωt).",
            "Собственная циклическая частота пружинной системы: ω_0 = √(k / m).",
            "Амплитуда вынуждающей части в уравнении: A = (k / m)y_m = ω_0²y_m.",
        ],
    },
    "2.6": {
        3: [
            "Уравнение бегущей синусоидальной волны: y(x, t) = A cos(ω(t − x / υ)) = A cos(ωt − kx).",
            "Скорость распространения волны, волновое число и длина волны связаны соотношением υ = Δx / Δt = ω / k, а k = 2π / λ = ω / υ.",
            "Волновое число: k = 2π / λ.",
            "Циклическая частота волны: ω = 2π / T.",
        ],
        4: [
            "Для волны, распространяющейся в направлении, противоположном оси OX, скорость υ = −ω / k.",
            "Скорость поперечной волны в натянутой струне: υ = √(T / μ), где T — сила натяжения, μ — масса единицы длины.",
            "Скорость продольной волны в упругом стержне: υ = √(E / ρ), где E — модуль Юнга.",
            "Изменение давления при объемной деформации: Δp = −B(ΔV / V), где B — модуль всестороннего сжатия.",
            "Скорость продольной волны в безграничной однородной среде: υ = √(B / ρ).",
        ],
        6: [
            "Для стоячей волны на струне, закрепленной на обоих концах, длина струны l = nλ_n / 2, поэтому λ_n = 2l / n, где n = 1, 2, 3, ... .",
            "Собственные частоты колебаний струны: f_n = υ / λ_n = nυ / (2l) = nf_1.",
            "Связь циклической и обычной частоты: f_0 = ω_0 / (2π).",
        ],
    },
    "2.7": {
        1: [
            "Скорость волны, длина волны и период связаны равенством υ = λ / T = ω / k.",
            "Волновое число: k = 2π / λ.",
            "Циклическая частота: ω = 2πf = 2π / T.",
            "Скорость продольной волны в однородной среде: υ = √(B / ρ).",
            "Звуковое давление гармонической волны: p(x, t) = p_0 cos(ωt ± kx).",
        ],
        2: [
            "Формула Лапласа для скорости звука в газе: υ = √(γp / ρ), где γ — отношение теплоемкостей.",
            "С учетом уравнения состояния идеального газа: υ = √(γRT / M).",
        ],
        4: [
            "Давление двух звуковых волн одинаковой амплитуды: p = p_1 + p_2 = 2A_0 cos(((ω_1 − ω_2)t) / 2) cos(((ω_1 + ω_2)t) / 2) = 2A_0 cos(Δωt / 2) cos(ω_ср t).",
            "Разность циклических частот: Δω = ω_1 − ω_2.",
            "Средняя циклическая частота: ω_ср = (ω_1 + ω_2) / 2.",
        ],
        5: [
            "Амплитуда биений: A = 2A_0 |cos(Δωt / 2)|.",
            "Период биений: T_b = T_1T_2 / (T_2 − T_1) = 2π / (ω_1 − ω_2) = 2π / Δω.",
            "Частота биений: f_b = 1 / T_b = 1 / T_1 − 1 / T_2 = f_1 − f_2 = Δf.",
        ],
    },
    "2.8": {
        1: [
            "Период воспринимаемого звука: T_H = 1 / f_H.",
            "Длина волны звука, излучаемого неподвижным источником: λ = υ / f_I.",
            "Для движущегося наблюдателя и неподвижного источника: υ_H T_H + υT_H = λ.",
        ],
        2: [
            "Для движущегося наблюдателя: f_H = ((υ + υ_H) / υ)f_I = (1 + υ_H / υ)f_I.",
            "Период звука источника: T = 1 / f_I.",
            "Длина волны у неподвижного наблюдателя: λ = υ / f_H.",
            "Для движущегося источника и неподвижного наблюдателя: f_H = (υ / (υ + υ_I))f_I.",
            "Для движущихся источника и наблюдателя: f_H = ((υ + υ_H) / (υ + υ_I))f_I.",
        ],
        3: [
            "Релятивистский эффект Доплера для света: f_H = √((c − υ) / (c + υ)) f_I.",
        ],
    },
}


def clean_page(text: str) -> str:
    cleaned = []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"\d{2}\.\d{2}\.\d{4},", line):
            continue
        if line.startswith(("https://physics.ru/", "http://physics.ru/")):
            continue
        # Удаляем элементы навигации и колонтитулы, даже если PDF склеил их
        # с концом соседней строки.
        for noise in (
            "Главная", "Новости", "Доступ к бесплатным урокам",
            "Бесплатные онлайн учебники",
            "Бесплатная подготовка по всем предметам онлайн",
        ):
            line = line.replace(noise, " ")
        if "© Физикон" in line or "E-mail:" in line:
            continue
        line = re.sub(r"<m>m>ym", "y_m", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            cleaned.append(line)

    text = " ".join(cleaned)
    # pypdf иногда склеивает колонтитул с последним предложением страницы.
    text = re.sub(
        r"Бесплатная\s+подготовка\s+по\s+всем\s+предметам\s+онлайн",
        " ", text, flags=re.IGNORECASE
    )
    text = re.sub(r"Бесплатные\s+онлайн\s+учебники", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<m>m>ym", "y_m", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])", text)


def count_words(text: str) -> int:
    return len(text.split())


def make_chunks(pages: list[tuple[int, str]]) -> list[list[tuple[str, int]]]:
    sentences = []

    for page_number, text in pages:
        for sentence in split_sentences(text):
            sentence = sentence.strip()
            if count_words(sentence) >= 5:
                sentences.append((sentence, page_number))

    chunks = []
    current = []
    current_words = 0

    for sentence, page_number in sentences:
        words = count_words(sentence)

        if current and (
            current_words >= TARGET_WORDS
            or current_words + words > MAX_WORDS
        ):
            chunks.append(current)
            current = []
            current_words = 0

        current.append((sentence, page_number))
        current_words += words


    if current:
        if chunks and current_words < MIN_WORDS:
            combined = chunks[-1] + current
            best_split = None
            best_difference = None

            for split_index in range(1, len(combined)):
                left = combined[:split_index]
                right = combined[split_index:]

                left_words = sum(
                    count_words(sentence)
                    for sentence, page in left
                )
                right_words = sum(
                    count_words(sentence)
                    for sentence, page in right
                )

                if (
                    MIN_WORDS <= left_words <= MAX_WORDS
                    and MIN_WORDS <= right_words <= MAX_WORDS
                ):
                    difference = abs(right_words - TARGET_WORDS)

                    if best_difference is None or difference < best_difference:
                        best_split = split_index
                        best_difference = difference

            if best_split is not None:
                chunks[-1] = combined[:best_split]
                chunks.append(combined[best_split:])
            else:
                chunks.append(current)
        else:
            chunks.append(current)


    return chunks


def process_pdf(pdf_path: Path):
    reader = PdfReader(str(pdf_path))
    section_match = re.match(r"(\d+\.\d+)", pdf_path.stem)
    section = section_match.group(1) if section_match else pdf_path.stem
    formula_map = MANUAL_FORMULAS.get(section, {})

    pages_for_chunks = []
    converted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_page(page.extract_text() or "")
        formulas = formula_map.get(page_number, [])

        body_text = text
        if formulas:
            formula_block = " " + " ".join(formulas)
            text = (text + formula_block).strip()

        if text:
            pages_for_chunks.append((page_number, text))
            converted_pages.append((page_number, body_text, formulas))

    return make_chunks(pages_for_chunks), converted_pages, section


def main():
    pdf_files = sorted(SOURCES_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            "В папке sources не найдены PDF-файлы. "
            "Положите исходные PDF в папку sources рядом с make_candidates.py."
        )

    # Полностью очищаем только старые промежуточные TXT, не трогая sources.
    if CONVERTED_DIR.exists():
        shutil.rmtree(CONVERTED_DIR)
    # Убираем результаты прежнего неудачного OCR-прохода, если они остались.
    old_ocr_dir = BASE_DIR / "formula_review"
    old_review_file = BASE_DIR / "review.json"
    if old_ocr_dir.exists():
        shutil.rmtree(old_ocr_dir)
    if old_review_file.exists():
        old_review_file.unlink()
    CONVERTED_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    for pdf_path in pdf_files:
        chunks, converted_pages, section = process_pdf(pdf_path)
        url = (
            "https://physics.ru/courses/op25part1/"
            f"content/chapter2/section/paragraph{section.split('.')[1]}/theory.html"
        )

        txt_path = CONVERTED_DIR / f"{pdf_path.stem}.txt"
        with open(txt_path, "w", encoding="utf-8") as file:
            for page_number, text, formulas in converted_pages:
                file.write(f"[Страница {page_number}]\n")
                file.write(text)
                file.write("\n")
                if formulas:
                    for formula in formulas:
                        file.write(f"- {formula}\n")
                file.write("\n")

        for chunk in chunks:
            text = " ".join(sentence for sentence, page in chunk)
            start_page = min(page for sentence, page in chunk)
            end_page = max(page for sentence, page in chunk)

            if count_words(text) < MIN_WORDS:
                continue

            records.append({
                "id": f"F{len(records) + 1:03d}",
                "text": text,
                "source": (
                    f"Открытая физика 2.6, §{section}, "
                    f"стр. {start_page}–{end_page}, {url}"
                ),
            })

        print(f"{pdf_path.name}: {len(chunks)} кандидатов; TXT: {txt_path.name}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    print("\nПодготовка завершена.")
    print(f"Всего кандидатов: {len(records)}")
    print(f"Файл корпуса: {OUTPUT_PATH}")
    print(f"Промежуточные TXT: {CONVERTED_DIR}")
    if not 50 <= len(records) <= 100:
        print("ПРЕДУПРЕЖДЕНИЕ: по заданию нужно 50–100 фрагментов; проверьте размер корпуса.")


if __name__ == "__main__":
    main()
