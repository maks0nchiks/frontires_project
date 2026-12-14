import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "corpus.json"
INDEX_PATH = BASE_DIR / "index.json"

BATCH_SIZE = 16


def load_corpus():
    with open(CORPUS_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("Корпус должен быть непустым списком")

    required_fields = {"id", "text", "source"}
    identifiers = set()

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Каждая запись должна быть словарём")

        if not required_fields.issubset(record):
            raise ValueError("В записи отсутствуют обязательные поля")

        if not record["id"] or not record["text"] or not record["source"]:
            raise ValueError("Поля id, text и source не должны быть пустыми")

        if record["id"] in identifiers:
            raise ValueError(f"Повторяющийся ID: {record['id']}")

        identifiers.add(record["id"])

    return records


def create_embeddings(client, model, records):
    document_prefix = os.getenv("DOCUMENT_PREFIX", "")
    embeddings = [None] * len(records)

    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]

        texts = [
            document_prefix + record["text"]
            for record in batch
        ]

        response = client.embeddings.create(
            model=model,
            input=texts,
            encoding_format="float",
        )

        received_indexes = set()

        for item in response.data:
            index = item.index

            if index < 0 or index >= len(batch):
                raise ValueError("Некорректный индекс эмбеддинга")

            if index in received_indexes:
                raise ValueError("Повторяющийся индекс эмбеддинга")

            embeddings[start + index] = item.embedding
            received_indexes.add(index)

        if len(received_indexes) != len(batch):
            raise ValueError("Получены не все эмбеддинги")

    if any(embedding is None for embedding in embeddings):
        raise ValueError("Не для всех фрагментов получены эмбеддинги")

    return embeddings


def save_index(records, embeddings):
    indexed_records = []

    for record, embedding in zip(records, embeddings):
        indexed_records.append({
            "id": record["id"],
            "text": record["text"],
            "source": record["source"],
            "embedding": embedding,
        })

    dimensions = {len(record["embedding"]) for record in indexed_records}

    if len(dimensions) != 1:
        raise ValueError("Размерности эмбеддингов различаются")

    with open(INDEX_PATH, "w", encoding="utf-8") as file:
        json.dump(
            indexed_records,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Количество фрагментов: {len(indexed_records)}")
    print(f"Размерность векторов: {dimensions.pop()}")
    print(f"Индекс сохранён: {INDEX_PATH}")


def main():
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("EMBEDDING_MODEL")

    if not api_key or not base_url or not model:
        raise RuntimeError("Не заданы настройки API в файле .env")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    records = load_corpus()
    embeddings = create_embeddings(client, model, records)
    save_index(records, embeddings)


if __name__ == "__main__":
    main()
