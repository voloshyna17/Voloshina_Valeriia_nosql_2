import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5


def local_cosine_similarity(v1, v2_matrix):
    # Матриця вже нормалізована, але для надійності прорахуємо класичну косинусну
    dot_prod = np.dot(v2_matrix, v1)
    norms = np.linalg.norm(v1) * np.linalg.norm(v2_matrix, axis=1)
    return dot_prod / norms


def main():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME)

    # Завантажуємо локальний датасет для відновлення повних абстрактів
    df = pd.read_parquet("data/arxiv_subset.parquet")
    embeddings = np.load("embeddings/embeddings.npy")

    # Тестовий запит
    query_text = "teaching machines to recognize objects in pictures"
    print(f"--- Ембеддинг для запиту: '{query_text}' ---")
    query_vector = model.encode(query_text, normalize_embeddings=True).tolist()

    # 1. Чистий семантичний пошук у Pinecone
    print("\n🚀 [Pinecone] Чистий семантичний пошук (Top-5):")
    results = index.query(vector=query_vector,
                          top_k=TOP_K, include_metadata=True)
    for match in results["matches"]:
        meta = match["metadata"]
        print(
            f"ID: {match['id']} | Score: {match['score']:.4f} | Year: {meta['year']} | Cat: {meta['category']}")
        print(f"Title: {meta['title']}")
        print(f"Abstract: {meta['abstract'][:150]}...\n")

    # 2. Пошук з фільтрацією (Приклад А: останні 5 років, категорія cs.LG)
    print("\n🔍 [Pinecone] Фільтрація А (category == cs.LG, year >= 2021):")
    filter_a = {"category": {"$eq": "cs.LG"}, "year": {"$gte": 2021}}
    results_filter_a = index.query(
        vector=query_vector, top_k=TOP_K, include_metadata=True, filter=filter_a)
    for match in results_filter_a["matches"]:
        print(
            f"ID: {match['id']} | Score: {match['score']:.4f} | Year: {match['metadata']['year']} | Title: {match['metadata']['title'][:60]}...")

    # Пошук з фільтрацією (Приклад B: старі статті до 2015 року)
    print("\n🔍 [Pinecone] Фільтрація B (year <= 2015):")
    filter_b = {"year": {"$lte": 2015}}
    results_filter_b = index.query(
        vector=query_vector, top_k=TOP_K, include_metadata=True, filter=filter_b)
    for match in results_filter_b["matches"]:
        print(
            f"ID: {match['id']} | Score: {match['score']:.4f} | Year: {match['metadata']['year']} | Title: {match['metadata']['title'][:60]}...")

    # 3. Локальне порівняння метрик схожості
    print("\n" + "="*50)
    print("📊 Локальне порівняння метрик схожості (Cosine vs Dot Product vs L2)")
    print("="*50)

    q_vec_np = np.array(query_vector)

    # Обчислюємо відстані/подібності локально
    cos_scores = local_cosine_similarity(q_vec_np, embeddings)
    dot_scores = np.dot(embeddings, q_vec_np)
    l2_distances = np.linalg.norm(embeddings - q_vec_np, axis=1)

    # Отримуємо топ-5 індексів для кожної метрики
    top_cos_idx = np.argsort(cos_scores)[::-1][:TOP_K]
    top_dot_idx = np.argsort(dot_scores)[::-1][:TOP_K]
    # Для L2 шукаємо найменшу відстань
    top_l2_idx = np.argsort(l2_distances)[:TOP_K]

    print("\n🔝 Top-5 за Cosine Similarity:")
    for idx in top_cos_idx:
        print(
            f" paper_{idx} (Score: {cos_scores[idx]:.4f}) -> {df.iloc[idx]['title'][:60]}...")

    print("\n🔝 Top-5 за Dot Product:")
    for idx in top_dot_idx:
        print(
            f" paper_{idx} (Score: {dot_scores[idx]:.4f}) -> {df.iloc[idx]['title'][:60]}...")

    print("\n🔝 Top-5 за L2-distance (найближчі):")
    for idx in top_l2_idx:
        print(
            f" paper_{idx} (Dist: {l2_distances[idx]:.4f}) -> {df.iloc[idx]['title'][:60]}...")


if __name__ == "__main__":
    main()
