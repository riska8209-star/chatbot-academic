# Chatbot Akademik Kampus

Proyek *Machine Learning* klasik (tanpa LLM) untuk menjawab pertanyaan seputar informasi akademik kampus Indonesia menggunakan dataset **`nayabe13/uajy-chatbot-dataset`** (8.115 pasang tanya jawab, 401 *intent*).

Model menggunakan pendekatan 2-tahap yang ringan dan cepat dilatih (~3–5 detik di CPU):
1. **Klasifikasi *Intent***: `TF-IDF (unigram + bigram)` + `LinearSVC`.
2. **Pencarian Jawaban Spesifik**: *Cosine Similarity* pada kandidat jawaban di dalam *Top-3 intent* hasil prediksi.

## Fitur Utama

- **Antarmuka Desktop Ringan (`PyQt6`)**: Tampilan ruang obrolan modern dengan tombol reset percakapan dan saran pertanyaan cepat.
- **Normalisasi Bahasa Informal**: Menangani singkatan dan bahasa sehari-hari Indonesia melalui `SLANG_MAP` (misalnya `yg`, `gak`, `gmn`, `matkul`, `mhs`, `klo`).
- **Penanganan Sapaan & Ucapan Terima Kasih**: Merespons sapaan pembuka dan ungkapan terima kasih secara langsung.
- **Pelatihan Cepat di CPU**: Tidak memerlukan GPU; pelatihan penuh selesai dalam hitungan detik.

## Hasil Evaluasi Model

Berdasarkan berkas `models/metadata.json` dengan pembagian data **Train: 6.492 | Validasi: 811 | Uji: 812** (401 *intent*):

| Split | Accuracy | Macro-F1 | Weighted-F1 | Top-3 Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Validasi** | 64,86% | 57,35% | 62,90% | 83,97% |
| **Uji** | 61,95% | 55,03% | 60,66% | 81,53% |

- **Durasi *training***: ~3,26 detik di CPU.

## Struktur Proyek

```text
chatbot-academic/
├── models/
│   ├── .gitkeep
│   ├── chatbot_model.joblib        # Model terlatih (TF-IDF + LinearSVC)
│   └── metadata.json               # Ringkasan metrik dan konfigurasi dataset
├── notebooks/
│   └── train_chatbot_colab.ipynb   # Notebook Google Colab untuk training
├── app.py                          # Aplikasi desktop ringan (PyQt6)
├── chatbot_core.py                 # Preprocessing teks dan mesin inferensi 2-tahap
├── train.py                        # Skrip training cepat di lokal (opsional)
├── requirements.txt                # Daftar dependensi Python
├── .gitignore
└── README.md
```

## Prasyarat

- **Python 3.10+** (diuji pada Python 3.12)
- **`pip`** (pengelola paket Python)
- **`git`**

## Cara Pemasangan

1. **Kloning repositori** lalu masuk ke direktori proyek:

   ```bash
   git clone https://github.com/riska8209-star/chatbot-academic.git
   cd chatbot-academic
   ```

2. **Buat dan aktifkan *virtual environment***:

   - **Linux / macOS**:

     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

   - **Windows (PowerShell)**:

     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```

   - **Windows (Command Prompt / CMD)**:

     ```cmd
     python -m venv .venv
     .venv\Scripts\activate.bat
     ```

3. **Instal dependensi**:

   ```bash
   pip install -r requirements.txt
   ```

## Cara Menjalankan Aplikasi

Karena model terlatih (`models/chatbot_model.joblib` dan `models/metadata.json`) sudah disertakan di repositori, aplikasi desktop `PyQt6` dapat langsung dijalankan:

```bash
python app.py
```

## Melatih Ulang Model (Opsional)

### Opsi A: Training di Komputer Lokal

Skrip `train.py` akan mengunduh otomatis dataset dari Hugging Face ke folder `data/` (jika belum tersedia), melatih model, menampilkan metrik evaluasi, lalu menyimpan hasilnya ke folder `models/`:

```bash
python train.py
```

### Opsi B: Training di Google Colab

1. Buka [Google Colab](https://colab.research.google.com/) lalu unggah berkas `notebooks/train_chatbot_colab.ipynb`.
2. Jalankan seluruh sel secara berurutan (**Runtime -> Run all**). Tidak memerlukan GPU karena pelatihan hanya memakan waktu beberapa detik di CPU.
3. Pada sel terakhir, Google Colab akan mengunduh otomatis dua berkas:
   - `chatbot_model.joblib`
   - `metadata.json`
4. Pindahkan kedua berkas tersebut ke dalam folder `models/` di proyek ini.

## Pemecahan Masalah Singkat

- **`FileNotFoundError: Berkas model tidak ditemukan`**: Pastikan `models/chatbot_model.joblib` ada, atau jalankan `python train.py` terlebih dahulu untuk membuat model.
- **Error *platform plugin* Qt / `xcb` di Linux**: Pastikan pustaka sistem untuk `PyQt6` tersedia (misalnya pada distro berbasis Debian/Ubuntu, pasang `libxcb-cursor0` atau `libxcb-xinerama0` jika diminta oleh Qt).
