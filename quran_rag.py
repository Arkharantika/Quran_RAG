"""
=============================================================
  RAG Quran Juz 30 - Terjemahan Indonesia
  Model  : gemma3:12b (via Ollama)
  Embed  : nomic-embed-text (via Ollama)
  DB     : ChromaDB (lokal)
=============================================================
  Cara pakai:
    1. pip install chromadb langchain langchain-community langchain-ollama
    2. ollama pull nomic-embed-text
    3. Letakkan file juz30_quran_indonesia.txt di folder yang sama
    4. python quran_rag.py
=============================================================
"""

import os
import sys
import chromadb
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# ─────────────────────────────────────────
#  KONFIGURASI — sesuaikan jika perlu
# ─────────────────────────────────────────
QURAN_FILE    = "juz30_quran_indonesia.txt"   # path ke file txt
OLLAMA_URL    = "http://localhost:11434"
EMBED_MODEL   = "bge-m3:latest"
LLM_MODEL     = "gemma3:12b"
COLLECTION    = "quran_juz30"
DB_PATH       = "./quran_chroma_db"
TOP_K         = 5   # jumlah ayat yang diambil per pertanyaan

# ─────────────────────────────────────────
#  1. MUAT & PARSING FILE TXT
# ─────────────────────────────────────────
def load_quran(filepath: str) -> list[dict]:
    """
    Membaca file dengan format:
    NOMOR_SURAH|NAMA_SURAH|NOMOR_AYAT|ARAB|TERJEMAHAN
    Mengembalikan list of dict per ayat.
    """
    ayat_list = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) < 5:
                continue
            nomor_surah, nama_surah, nomor_ayat, arab, terjemahan = (
                parts[0], parts[1], parts[2], parts[3], "|".join(parts[4:])
            )
            ayat_list.append({
                "nomor_surah" : nomor_surah.strip(),
                "nama_surah"  : nama_surah.strip(),
                "nomor_ayat"  : nomor_ayat.strip(),
                "arab"        : arab.strip(),
                "terjemahan"  : terjemahan.strip(),
                "teks_lengkap": (
                    f"Surah {nama_surah.strip()} ayat {nomor_ayat.strip()}: "
                    f"{arab.strip()} — {terjemahan.strip()}"
                ),
            })
    return ayat_list


# ─────────────────────────────────────────
#  2. BANGUN / MUAT VECTOR DATABASE
# ─────────────────────────────────────────
def build_or_load_db(ayat_list: list[dict]):
    """
    Jika DB sudah ada → langsung pakai.
    Jika belum        → embed semua ayat lalu simpan.
    """
    client = chromadb.PersistentClient(path=DB_PATH)

    # Cek apakah koleksi sudah ada & berisi data
    existing = [c.name for c in client.list_collections()]
    if COLLECTION in existing:
        col = client.get_collection(COLLECTION)
        if col.count() > 0:
            print(f"✅ Database sudah ada ({col.count()} ayat). Langsung dipakai.\n")
            return client, col

    print("⏳ Membangun database vektor, tunggu sebentar...")
    embedder = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)

    col = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    # Embed dalam batch agar lebih cepat
    BATCH = 50
    total = len(ayat_list)
    for i in range(0, total, BATCH):
        batch = ayat_list[i : i + BATCH]
        teks   = [a["teks_lengkap"] for a in batch]
        ids    = [f"{a['nomor_surah']}_{a['nomor_ayat']}" for a in batch]
        metas  = [{
            "surah"     : a["nama_surah"],
            "nomor_surah": a["nomor_surah"],
            "ayat"      : a["nomor_ayat"],
            "arab"      : a["arab"],
        } for a in batch]

        vectors = embedder.embed_documents(teks)
        col.add(documents=teks, embeddings=vectors, ids=ids, metadatas=metas)
        print(f"   [{i+len(batch)}/{total}] ayat diproses...", end="\r")

    print(f"\n✅ Selesai! {col.count()} ayat tersimpan di database.\n")
    return client, col


# ─────────────────────────────────────────
#  3. FUNGSI RETRIEVAL
# ─────────────────────────────────────────
def cari_ayat(pertanyaan: str, col, embedder) -> list[str]:
    """Ambil TOP_K ayat yang paling relevan dengan pertanyaan."""
    query_vec = embedder.embed_query(pertanyaan)
    hasil = col.query(
        query_embeddings=[query_vec],
        n_results=TOP_K,
        include=["documents", "metadatas"],
    )
    ayat_relevan = []
    for doc, meta in zip(hasil["documents"][0], hasil["metadatas"][0]):
        ayat_relevan.append(
            f"[QS. {meta['surah']} : {meta['ayat']}]\n{doc}"
        )
    return ayat_relevan


# ─────────────────────────────────────────
#  4. GENERATE JAWABAN DENGAN LLM
# ─────────────────────────────────────────
SYSTEM_PROMPT = """Kamu adalah asisten yang memahami Al-Qur'an Juz 30.
Jawab pertanyaan pengguna HANYA berdasarkan ayat-ayat Al-Qur'an yang diberikan di bawah ini.
Gunakan Bahasa Indonesia yang baik dan sopan.
Sebutkan nama surah dan nomor ayat ketika mengutip.
Jika pertanyaan tidak berkaitan dengan ayat yang tersedia, katakan dengan jujur bahwa kamu tidak memiliki informasi tersebut dalam Juz 30.
Jangan mengarang atau menambahkan informasi di luar konteks ayat yang diberikan.
"""

def tanya_quran(pertanyaan: str, col, embedder, llm) -> str:
    """Pipeline lengkap: retrieve → augment → generate."""
    ayat_relevan = cari_ayat(pertanyaan, col, embedder)

    konteks = "\n\n".join(ayat_relevan)

    prompt = f"""{SYSTEM_PROMPT}

=== AYAT AL-QUR'AN YANG RELEVAN ===
{konteks}

=== PERTANYAAN ===
{pertanyaan}

=== JAWABAN ==="""

    jawaban = llm.invoke(prompt)
    return jawaban, ayat_relevan


# ─────────────────────────────────────────
#  5a. INISIALISASI (dipakai CLI & Flask)
# ─────────────────────────────────────────
def init_rag():
    """
    Muat data, hubungkan model, bangun/muat DB.
    Mengembalikan (col, embedder, llm) yang siap dipakai.
    """
    if not os.path.exists(QURAN_FILE):
        raise FileNotFoundError(
            f"File tidak ditemukan: {QURAN_FILE}. "
            "Pastikan juz30_quran_indonesia.txt ada di folder yang sama."
        )

    ayat_list = load_quran(QURAN_FILE)
    embedder = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
    llm      = OllamaLLM(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0.1)
    _client, col = build_or_load_db(ayat_list)
    return col, embedder, llm


# ─────────────────────────────────────────
#  5b. MAIN — CHAT LOOP
# ─────────────────────────────────────────
def main():
    print("=" * 60)
    print("  🕌  RAG Al-Qur'an Juz 30 — Bahasa Indonesia")
    print("=" * 60)

    print("🤖 Memuat data & menghubungkan ke Ollama...")
    try:
        col, embedder, llm = init_rag()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        sys.exit(1)
    print("   OK.\n")

    print("💬 Siap! Ketik pertanyaanmu tentang Juz 30.")
    print("   Ketik 'keluar' atau 'exit' untuk berhenti.")
    print("   Ketik 'ayat' untuk melihat ayat-ayat yang diambil.\n")
    print("-" * 60)

    tampilkan_ayat = False

    while True:
        try:
            pertanyaan = input("\n🧑 Kamu : ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nSampai jumpa! 👋")
            break

        if not pertanyaan:
            continue

        if pertanyaan.lower() in ("keluar", "exit", "quit"):
            print("Sampai jumpa! 👋")
            break

        if pertanyaan.lower() == "ayat":
            tampilkan_ayat = not tampilkan_ayat
            status = "ON" if tampilkan_ayat else "OFF"
            print(f"   [Mode tampil ayat referensi: {status}]")
            continue

        print("\n🤔 Mencari ayat relevan dan menyusun jawaban...\n")
        try:
            jawaban, ayat_ref = tanya_quran(pertanyaan, col, embedder, llm)

            if tampilkan_ayat:
                print("📚 Ayat referensi yang digunakan:")
                for i, a in enumerate(ayat_ref, 1):
                    print(f"  [{i}] {a[:120]}...")
                print()

            print(f"🕌 Jawaban:\n{jawaban}")
            print("-" * 60)

        except Exception as e:
            print(f"❌ Error: {e}")
            print("   Pastikan Ollama berjalan: ollama serve")


if __name__ == "__main__":
    main()