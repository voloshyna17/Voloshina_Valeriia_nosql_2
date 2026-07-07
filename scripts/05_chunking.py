import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"

# Стратегія 1: Fixed-size chunking (по словах з перекриттям)


def fixed_size_chunking(text, chunk_size=50, overlap=10):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunks.append(" ".join(chunk_words))
        if i + chunk_size >= len(words):
            break
        i += (chunk_size - overlap)
    return chunks

# Стратегія 2: Semantic-ish chunking (групування за реченнями)


def semantic_sentence_chunking(text, max_words=60):
    # Розбиваємо на речення за допомогою регулярного виразу
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current_word_count + sentence_words <= max_words:
            current_chunk.append(sentence)
            current_word_count += sentence_words
        else:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = sentence_words

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def create_pinecone_index(pc, name):
    existing = [idx.name for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Створення індексу '{name}'...")
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )


def main():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    model = SentenceTransformer(MODEL_NAME)
    df = pd.read_parquet("data/arxiv_subset.parquet")

    # 1. Вибираємо 30 статей з найдовшими анотаціями
    print("Вибір 30 статей з найдовшими абстрактами...")
    df["abstract_len"] = df["abstract"].apply(lambda x: len(str(x).split()))
    top_30_df = df.nlargest(30, "abstract_len").copy()

    # 2. Створюємо індекси в Pinecone
    create_pinecone_index(pc, FIXED_INDEX)
    create_pinecone_index(pc, SEMANTIC_INDEX)

    idx_fixed = pc.Index(FIXED_INDEX)
    idx_semantic = pc.Index(SEMANTIC_INDEX)

    # 3. Обробка та завантаження
    for _, row in tqdm(top_30_df.iterrows(), total=30, desc="Обробка довгих статей"):
        paper_id = row["id"]
        title = row["title"]
        abstract = row["abstract"]

        # Нарізаємо двома стратегіями
        fixed_chunks = fixed_size_chunking(abstract, chunk_size=40, overlap=10)
        semantic_chunks = semantic_sentence_chunking(abstract, max_words=50)

        # Завантажуємо Fixed Chunks
        fixed_vectors = []
        for c_idx, chunk_text in enumerate(fixed_chunks):
            text_to_embed = f"{title} [SEP] {chunk_text}"
            emb = model.encode(
                text_to_embed, normalize_embeddings=True).tolist()
            fixed_vectors.append((
                f"fixed_{paper_id}_{c_idx}",
                emb,
                {"arxiv_id": paper_id, "title": title, "chunk_text": chunk_text,
                    "chunk_num": c_idx, "year": int(row["year"]), "category": row["category"]}
            ))
        if fixed_vectors:
            idx_fixed.upsert(vectors=fixed_vectors)

        # Завантажуємо Semantic Chunks
        semantic_vectors = []
        for c_idx, chunk_text in enumerate(semantic_chunks):
            text_to_embed = f"{title} [SEP] {chunk_text}"
            emb = model.encode(
                text_to_embed, normalize_embeddings=True).tolist()
            semantic_vectors.append((
                f"semantic_{paper_id}_{c_idx}",
                emb,
                {"arxiv_id": paper_id, "title": title, "chunk_text": chunk_text,
                    "chunk_num": c_idx, "year": int(row["year"]), "category": row["category"]}
            ))
        if semantic_vectors:
            idx_semantic.upsert(vectors=semantic_vectors)

    print("\n🚀 Чанкінг та завантаження завершено успішно для обох стратегій!")

    # Тестовий пошук по чанках
    test_query = "deep learning models and neural networks performance"
    q_emb = model.encode(test_query, normalize_embeddings=True).tolist()

    print(f"\n🔍 Тестовий пошук за чанками для запиту: '{test_query}'")

    print("\n--- Результати для FIXED-size chunking (Top-3):")
    res_f = idx_fixed.query(vector=q_emb, top_k=3, include_metadata=True)
    for m in res_f["matches"]:
        print(
            f"Score: {m['score']:.4f} | Title: {m['metadata']['title'][:50]}... | Chunk: {m['metadata']['chunk_text'][:100]}...")

    print("\n--- Результати для SEMANTIC chunking (Top-3):")
    res_s = idx_semantic.query(vector=q_emb, top_k=3, include_metadata=True)
    for m in res_s["matches"]:
        print(
            f"Score: {m['score']:.4f} | Title: {m['metadata']['title'][:50]}... | Chunk: {m['metadata']['chunk_text'][:100]}...")


if __name__ == "__main__":
    main()
