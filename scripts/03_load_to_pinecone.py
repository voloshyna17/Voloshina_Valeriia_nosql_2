import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import time

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 100  # Рекомендація Pinecone для стабільності на безкоштовному тарифі


def main():
    if not os.environ.get("PINECONE_API_KEY"):
        raise ValueError(
            "PINECONE_API_KEY не найден в переменных окружения. Проверьте файл .env")

    # Ініціалізація клієнта
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    # 1. Створення індексу, якщо він не існує
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if INDEX_NAME not in existing_indexes:
        print(f"Створення нового індексу '{INDEX_NAME}' у Pinecone...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric="cosine",  # Для Specter2 використовуємо косинусну схожість
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"  # Безкоштовний регіон для Starter-тарифу
            )
        )
        print("Індекс успішно створено!")
    else:
        print(f"Індекс '{INDEX_NAME}' вже існує.")

    # Підключаємося до індексу
    index = pc.Index(INDEX_NAME)

    # 2. Завантаження локальних даних
    print("Завантаження даних з локальних файлів...")
    df = pd.read_parquet(INPUT_PARQUET)
    embeddings = np.load(INPUT_EMBEDDINGS)

    # 3. Підготовка та завантаження батчами
    print(
        f"Початок завантаження векторів у Pinecone (батчі по {BATCH_SIZE})...")

    vectors_to_upsert = []

    for i in tqdm(range(len(df)), desc="Підготовка векторів"):
        # Обрізаємо метадані згідно з лімітами Pinecone
        abstract_truncated = str(df.iloc[i]["abstract"])[:500]
        authors_truncated = str(df.iloc[i]["authors"])[:200]

        # Формуємо словник метаданих (перетворюємо типи в нативні Python-типи)
        metadata = {
            "arxiv_id": str(df.iloc[i]["id"]),
            "title": str(df.iloc[i]["title"]),
            "abstract": abstract_truncated,
            "authors": authors_truncated,
            "year": int(df.iloc[i]["year"]),
            "category": str(df.iloc[i]["category"])
        }

        # Перетворюємо рядок ембеддингу в список (list)
        vector_data = embeddings[i].tolist()

        vectors_to_upsert.append((f"paper_{i}", vector_data, metadata))

        # Якщо батч заповнений, або це останній елемент — відправляємо
        if len(vectors_to_upsert) == BATCH_SIZE or i == len(df) - 1:
            index.upsert(vectors=vectors_to_upsert)
            # Невелика пауза (0.5 сек), щоб сервер встигав обробляти запити
            time.sleep(0.5)
            vectors_to_upsert = []  # Очищуємо батч

    print("\n" + "="*40)
    print("Завантаження завершено успішно!")
    stats = index.describe_index_stats()
    print(
        f"Загальна кількість開放векторів в індексі: {stats['total_vector_count']}")
    print("="*40 + "\n")


if __name__ == "__main__":
    main()
