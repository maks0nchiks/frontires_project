import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("EMBEDDING_MODEL")

if not api_key or not base_url or not model:
    raise RuntimeError("Не все настройки найдены в .env")

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=30.0,
    max_retries=0,
)

response = client.embeddings.create(
    model=model,
    input=["Механические колебания — периодические движения тела около положения равновесия."],
    encoding_format="float",
)

embedding = response.data[0].embedding

print("Размерность эмбеддинга:", len(embedding))
print("Первые пять координат:", embedding[:5])