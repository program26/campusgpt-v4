import joblib
from sklearn.metrics.pairwise import cosine_similarity

# ==========================
# Load Model
# ==========================

vectorizer = joblib.load("models/vectorizer.pkl")
df = joblib.load("models/chatbot_data.pkl")

X = vectorizer.transform(df["pertanyaan"])

print("=" * 60)
print("🎓 CampusGPT V4")
print("Program Studi Pendidikan Informatika")
print("Ketik 'exit' untuk keluar")
print("=" * 60)

SIMILARITY_THRESHOLD = 0.25

while True:

    tanya = input("\nAnda : ").strip()

    if tanya.lower() == "exit":
        print("\nTerima kasih telah menggunakan CampusGPT.")
        break

    query = vectorizer.transform([tanya])

    similarity = cosine_similarity(query, X)

    score = similarity.max()

    idx = similarity.argmax()

    if score < SIMILARITY_THRESHOLD:

        print("\nCampusGPT :")
        print("Maaf, saya belum memiliki informasi mengenai pertanyaan tersebut.")
        print(f"(Similarity Score : {score:.2f})")

    else:

        print("\nCampusGPT :")
        print(df.iloc[idx]["jawaban"])

        print("\nInformasi Tambahan")
        print("----------------------------")
        print("Kategori :", df.iloc[idx]["kategori"])
        print("Topik    :", df.iloc[idx]["sub_kategori"])
        print("Sumber   :", df.iloc[idx]["sumber"])
        print(f"Similarity Score : {score:.2f}")