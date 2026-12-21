import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("EMBEDDING_MODEL")

if not all((api_key, base_url, model)):
    raise RuntimeError(
        "Не заданы LLM_API_KEY, LLM_BASE_URL или EMBEDDING_MODEL в .env"
    )

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=60.0,
    max_retries=0,
)

response = client.embeddings.create(
    model=model,
    input=[
        "Механические колебания — периодические движения тела около положения равновесия."
    ],
    encoding_format="float",
)

embedding = response.data[0].embedding

print("Подключение к embedding API успешно.")
print("Модель:", model)
print("Размерность эмбеддинга:", len(embedding))
print("Первые пять координат:", embedding[:5])