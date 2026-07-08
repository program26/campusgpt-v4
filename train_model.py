import os
import sys
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

print("=" * 60)
print(" CAMPUSGPT V4 - TRAIN MODEL")
print("=" * 60)

# ==========================================================
# Lokasi Dataset
# ==========================================================

CSV_PATH = "dataset/dataset_chatbot_upgrisba.csv"

print(f"Lokasi file : {os.path.abspath(CSV_PATH)}")

if not os.path.exists(CSV_PATH):
    print("\nERROR : Dataset tidak ditemukan.")
    sys.exit()

# ==========================================================
# Load Dataset
# ==========================================================

try:
    df = pd.read_csv(
        CSV_PATH,
        encoding="utf-8",
        engine="python"
    )

except Exception as e:
    print("\nGagal membaca dataset.")
    print(e)
    sys.exit()

print("\nDataset berhasil dibaca.")

# ==========================================================
# Validasi Kolom
# ==========================================================

required_columns = [
    "pertanyaan",
    "jawaban"
]

for col in required_columns:

    if col not in df.columns:
        print(f"\nKolom '{col}' tidak ditemukan.")
        print("Kolom yang tersedia:")
        print(df.columns.tolist())
        sys.exit()

# ==========================================================
# Bersihkan Dataset
# ==========================================================

df = df.drop_duplicates()

df = df.dropna(subset=["pertanyaan", "jawaban"])

df["pertanyaan"] = df["pertanyaan"].astype(str).str.strip()

df["jawaban"] = df["jawaban"].astype(str).str.strip()

df = df[
    (df["pertanyaan"] != "")
    &
    (df["jawaban"] != "")
]

df.reset_index(drop=True, inplace=True)

# ==========================================================
# Informasi Dataset
# ==========================================================

print("\nJumlah Data :", len(df))
print("Jumlah Kolom :", len(df.columns))

print("\nKolom Dataset")
print(df.columns.tolist())

print("\n5 Data Pertama")
print(df.head())

# ==========================================================
# Training TF-IDF
# ==========================================================

print("\nMelatih Vectorizer...")

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words=None,
    ngram_range=(1,2)
)

X = vectorizer.fit_transform(df["pertanyaan"])

print("Training selesai.")

# ==========================================================
# Simpan Model
# ==========================================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    vectorizer,
    "models/vectorizer.pkl"
)

joblib.dump(
    df,
    "models/chatbot_data.pkl"
)

print("\nModel berhasil disimpan.")

print("models/vectorizer.pkl")

print("models/chatbot_data.pkl")

print("=" * 60)
print("TRAINING BERHASIL")
print("=" * 60)