"""
=============================================================
  Web Chatbot — RAG Al-Qur'an Juz 30
  Flask + HTML frontend, terkoneksi ke quran_rag.py
=============================================================
  Cara pakai:
    1. pip install flask
    2. ollama serve   (pastikan model bge-m3 & gemma3:12b sudah di-pull)
    3. python app.py
    4. Buka http://localhost:5000 di browser
=============================================================
"""

import sys

# Pastikan emoji & teks Arab tampil benar di console Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from flask import Flask, request, jsonify, render_template

from quran_rag import init_rag, tanya_quran

app = Flask(__name__)

# Inisialisasi RAG sekali saat startup (model & DB di-load di memori)
print("🤖 Menyiapkan RAG Al-Qur'an Juz 30...")
col, embedder, llm = init_rag()
print("✅ Siap melayani di http://localhost:5000\n")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    pertanyaan = (data.get("pesan") or "").strip()

    if not pertanyaan:
        return jsonify({"error": "Pertanyaan kosong."}), 400

    try:
        jawaban, ayat_ref = tanya_quran(pertanyaan, col, embedder, llm)
        return jsonify({"jawaban": jawaban, "ayat": ayat_ref})
    except Exception as e:
        return jsonify({
            "error": f"Terjadi kesalahan: {e}. Pastikan Ollama berjalan (ollama serve)."
        }), 500


if __name__ == "__main__":
    # threaded=False agar permintaan ke Ollama diproses berurutan (lebih stabil)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
