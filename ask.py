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

Если предоставлены учебные материалы, основывай ответ прежде всего на них.
При использовании информации из найденных фрагментов указывай ID
соответствующих фрагментов в квадратных скобках, например [F004].

Используй только ID, которые присутствуют в предоставленных материалах.
Не придумывай идентификаторы и не ссылайся на отсутствующие фрагменты.

Старайся дать полный ответ на вопрос, используя всю необходимую
информацию из предоставленных материалов.

Не выдумывай сведения. Если информации недостаточно,
прямо сообщи об этом.
"""


def load_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "Файл index.json не найден. Сначала запусти build_index.py"
        )

    with open(INDEX_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("Индекс пуст или имеет неправильный формат")

    required_fields = {"id", "text", "source", "embedding"}
    identifiers = set()
    dimensions = set()

    for number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Запись {number} не является словарём")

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
            raise ValueError(f"Повторяющийся ID: {record['id']}")

        identifiers.add(record["id"])

        try:
            embedding = np.asarray(record["embedding"], dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Некорректный вектор: {record['id']}"
            ) from error

        if embedding.ndim != 1 or len(embedding) == 0:
            raise ValueError(
                f"Некорректная размерность вектора: {record['id']}"
            )

        if not np.all(np.isfinite(embedding)):
            raise ValueError(
                f"Вектор содержит некорректные числа: {record['id']}"
            )

        if np.linalg.norm(embedding) == 0:
            raise ValueError(f"Нулевой вектор: {record['id']}")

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


def search(records, query_embedding):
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


def generate_answer(client, model, question, results=None):
    if results:
        fragments = []

        for fragment in results:
            fragments.append(
                f"[{fragment['id']}]\n{fragment['text']}"
            )

        user_message = (
            "Учебные материалы:\n\n"
            + "\n\n".join(fragments)
            + "\n\nВопрос:\n"
            + question
        )
    else:
        user_message = question

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": INSTRUCTIONS,
            },
            {
                "role": "user",
                "content": user_message,
            },
        ],
        temperature=0.2,
        max_tokens=1500,
    )

    return response.choices[0].message.content or ""


def main():
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    embedding_model = os.getenv("EMBEDDING_MODEL")
    llm_model = os.getenv("LLM_MODEL")

    if not all((api_key, base_url, embedding_model, llm_model)):
        raise RuntimeError(
            "Не заданы LLM_API_KEY, LLM_BASE_URL, "
            "EMBEDDING_MODEL или LLM_MODEL в .env"
        )

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=90.0,
        max_retries=2,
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

    results = search(records, query_embedding)

    print("\nТри наиболее подходящих фрагмента:\n")

    for result in results:
        print(f"ID: {result['id']}")
        print(f"Сходство: {result['score']:.3f}")
        print(f"Источник: {result['source']}")
        print(f"Текст: {result['text']}")
        print("-" * 60)

    print("\nОтвет с RAG:")
    print(generate_answer(client, llm_model, question, results))

    print("\nОтвет без RAG:")
    print(generate_answer(client, llm_model, question))


if __name__ == "__main__":
    main()