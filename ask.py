import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "index.json"


INSTRUCTIONS = """
Отвечай на русском языке.
Если предоставлены учебные материалы, основывай ответ на них
и ссылайся на идентификаторы соответствующих фрагментов.
Если материалов нет, отвечай на основе собственных знаний.
Не выдумывай сведения. Если информации недостаточно,
прямо сообщи об этом.
"""



def load_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError("Файл index.json не найден")

    with open(INDEX_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("Индекс пуст или имеет неправильный формат")

    required_fields = {"id", "text", "source", "embedding"}
    identifiers = set()
    dimensions = set()

    for number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(
                f"Запись {number} не является словарём"
            )

        if not required_fields.issubset(record):
            raise ValueError(
                f"В записи {number} отсутствуют обязательные поля"
            )

        for field in ("id", "text", "source"):
            if not isinstance(record[field], str) or not record[field].strip():
                raise ValueError(
                    f"Некорректное поле {field} в записи {number}"
                )

        if record["id"] in identifiers:
            raise ValueError(
                f"Повторяющийся ID: {record['id']}"
            )

        identifiers.add(record["id"])

        try:
            embedding = np.asarray(record["embedding"], dtype=float)
        except (TypeError, ValueError):
            raise ValueError(
                f"Некорректный вектор: {record['id']}"
            )

        if embedding.ndim != 1 or len(embedding) == 0:
            raise ValueError(
                f"Некорректная размерность вектора: {record['id']}"
            )

        if not np.all(np.isfinite(embedding)):
            raise ValueError(
                f"Вектор содержит некорректные числа: {record['id']}"
            )

        if np.linalg.norm(embedding) == 0:
            raise ValueError(
                f"Нулевой вектор: {record['id']}"
            )

        dimensions.add(len(embedding))

    if len(dimensions) != 1:
        raise ValueError("Размерности векторов различаются")

    return records



def get_query_embedding(client, model, question):
    query_prefix = os.getenv("QUERY_PREFIX", "")

    response = client.embeddings.create(
        model=model,
        input=[query_prefix + question],
        encoding_format="float",
    )

    return response.data[0].embedding


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError("Размерности векторов не совпадают")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Невозможно сравнить нулевой вектор")

    return float(np.dot(a, b) / (norm_a * norm_b))


def search(question, records, query_embedding):
    results = []

    for record in records:
        score = cosine_similarity(
            query_embedding,
            record["embedding"],
        )

        results.append({
            "id": record["id"],
            "text": record["text"],
            "source": record["source"],
            "score": score,
        })

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:3]


def generate_answers(client, model, question, results):
    labelled_fragments = []

    for fragment in results:
        labelled_fragments.append(
            f"[{fragment['id']}]\n{fragment['text']}"
        )

    rag_input = (
        "Учебные материалы:\n\n"
        + "\n\n".join(labelled_fragments)
        + "\n\nВопрос:\n"
        + question
    )

    print("\nЗапрос к модели с RAG:")
    print(rag_input)

    response_rag = client.responses.create(
        model=model,
        instructions=INSTRUCTIONS,
        input=rag_input,
    )

    response_without_rag = client.responses.create(
        model=model,
        instructions=INSTRUCTIONS,
        input=question,
    )

    print("\nОтвет с RAG:")
    print(response_rag.output_text)

    print("\nОтвет без RAG:")
    print(response_without_rag.output_text)


def main():
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    embedding_model = os.getenv("EMBEDDING_MODEL")
    llm_model = os.getenv("LLM_MODEL")

    if not api_key or not base_url or not embedding_model:
        raise RuntimeError("Не заданы настройки API в файле .env")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    records = load_index()

    question = input("Введите вопрос: ").strip()

    if not question:
        raise ValueError("Вопрос не может быть пустым")

    query_embedding = get_query_embedding(
        client,
        embedding_model,
        question,
    )

    results = search(question, records, query_embedding)

    print("\nТри наиболее подходящих фрагмента:\n")

    for result in results:
        print(f"ID: {result['id']}")
        print(f"Сходство: {result['score']:.3f}")
        print(f"Источник: {result['source']}")
        print(f"Текст: {result['text']}")
        print("-" * 60)

    if not llm_model:
        print("\nLLM_MODEL пока не задан. Генерация ответов пропущена.")
        return

    generate_answers(client, llm_model, question, results)


if __name__ == "__main__":
    main()
