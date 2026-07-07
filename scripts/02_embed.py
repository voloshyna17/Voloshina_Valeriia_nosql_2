import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def main():
    if not os.path.exists(INPUT_PARQUET):
        raise FileNotFoundError(
            f"Не знайдено файл даних: {INPUT_PARQUET}. Спочатку запустіть 01_prepare_data.py")

    print(f"Завантаження датасету з {INPUT_PARQUET}...")
    df = pd.read_parquet(INPUT_PARQUET)

    print("Підготовка текстів для кодування...")
    # З'єднуємо заголовок та абстракт через обов'язковий токен [SEP]
    texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

    print(f"Завантаження моделі {MODEL_NAME} з HuggingFace...")
    model = SentenceTransformer(MODEL_NAME)

    print(
        f"Генерація ембеддингів (батч: {BATCH_SIZE}). Це займе кілька хвилин...")
    embeddings = model.encode(
        sentences=texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True  # Важливо: нормалізуємо вектори!
    )

    total_texts = len(embeddings)
    vector_dim = embeddings.shape[1]
    first_vector_norm = np.linalg.norm(embeddings[0])

    print("\n" + "="*40)
    print(f"Успішно оброблено текстів: {total_texts}")
    print(f"Розмірність ембеддингів: {vector_dim}")
    print(
        f"Норма першого ембеддингу: {first_vector_norm:.4f} (очікується ~1.0)")
    print("="*40 + "\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"Ембеддинги успішно збережено у {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
