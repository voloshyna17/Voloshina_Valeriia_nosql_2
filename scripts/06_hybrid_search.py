import os
import math
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10  # Беремо з запасом для переранжування


def rrf(bm25_results, vector_results, k=60, top_n=5):
    """
    Reciprocal Rank Fusion (RRF) для об'єднання двох ранжованих списків.
    bm25_results та vector_results — списки унікальних ID документів у порядку релевантності.
    """
    rrf_scores = {}

    # Обробка результатів BM25
    for rank, doc_id in enumerate(bm25_results, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # Обробка результатів векторного пошуку
    for rank, doc_id in enumerate(vector_results, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # Сортуємо за спаданням RRF-скору
    sorted_docs = sorted(rrf_scores.items(),
                         key=lambda item: item[1], reverse=True)
    return sorted_docs[:top_n]


def main():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME)

    # Завантажуємо локальний датасет
    df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

    # 1. Токенізація для побудови локального індексу BM25
    print("Будуємо локальний індекс BM25...")
    # Об'єднуємо назву та абстракт для пошуку за ключовими словами
    corpus_texts = (df["title"] + " " + df["abstract"]
                    ).str.lower().str.split().tolist()
    bm25 = BM25Okapi(corpus_texts)

    # Наші три тестові запити з завдання
    queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text"
    ]

    for q_idx, query in enumerate(queries, start=1):
        print("\n" + "="*70)
        print(f"🔎 ЗАПИТ {q_idx}: '{query}'")
        print("="*70)

        # --- A. Пошук через BM25 ---
        tokenized_query = query.lower().split()
        bm25_scores = bm25.get_scores(tokenized_query)
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:TOP_K]
        bm25_res_ids = [
            f"paper_{idx}" for idx in top_bm25_indices if bm25_scores[idx] > 0]

        print("\n🔝 Top-5 BM25:")
        for rank, idx in enumerate(top_bm25_indices[:5], start=1):
            print(
                f" [{rank}] paper_{idx} (Score: {bm25_scores[idx]:.2f}) -> {df.iloc[idx]['title'][:60]}...")

        # --- B. Векторний пошук через Pinecone ---
        q_emb = model.encode(query, normalize_embeddings=True).tolist()
        pinecone_res = index.query(
            vector=q_emb, top_k=TOP_K, include_metadata=True)
        vector_res_ids = [match["id"] for match in pinecone_res["matches"]]

        print("\n🔝 Top-5 Векторний пошук (Pinecone):")
        for rank, match in enumerate(pinecone_res["matches"][:5], start=1):
            print(
                f" [{rank}] {match['id']} (Score: {match['score']:.4f}) -> {match['metadata']['title'][:60]}...")

        # --- C. Гібридний пошук через RRF ---
        hybrid_top = rrf(bm25_res_ids, vector_res_ids, k=60, top_n=5)

        print("\n🌟 Top-5 ГІБРИДНИЙ ПОШУК (BM25 + Векторний через RRF):")
        for rank, (doc_id, rrf_score) in enumerate(hybrid_top, start=1):
            # Відновлюємо індекс рядка з ID вигляду "paper_123"
            row_idx = int(doc_id.split("_")[1])
            print(
                f" [{rank}] {doc_id} (RRF Score: {rrf_score:.5f}) -> {df.iloc[row_idx]['title'][:60]}...")


if __name__ == "__main__":
    main()
