# Decoder-Only Transformer (GPT-Style) — NumPy Implementation (From Scratch)

## Oleh: 
Fatimah Nadia Eka Putri (22/497876/TK/54588)

## Arsitektur Model
Model terdiri dari beberapa komponen modular, yang masing-masing diimplementasikan dalam file terpisah di folder `src/`:

| No | Komponen | Deskripsi |
|----|-----------|-----------|
| 1 | **Token Embedding** | Mengubah token (angka) menjadi vektor representasi berdimensi *d_model*. |
| 2 | **Positional Encoding** | Menambahkan informasi posisi token (sinusoidal). |
| 3 | **Scaled Dot-Product Attention** | Menghitung relevansi antar token menggunakan Q, K, V dan softmax. |
| 4 | **Multi-Head Attention** | Menjalankan beberapa *head* paralel dan menggabungkan hasilnya. |
| 5 | **Feed-Forward Network (FFN)** | Dua lapisan linear dengan aktivasi non-linear (GELU). |
| 6 | **Residual Connection + Layer Normalization (Pre-Norm)** | Menstabilkan training dan menjaga gradien. |
| 7 | **Causal Masking** | Menjaga token agar tidak melihat token masa depan. |
| 8 | **Output Layer + Softmax** | Menghasilkan *logits* `[batch, seq_len, vocab_size]` dan probabilitas token berikutnya. |

## Cara Menjalankan Program

### 1️⃣ Clone Repository
Clone repository ini ke dalam direktori lokal:
```bash
git clone https://github.com/fatimahnadiaekaputri/decoder-only-transformer.git
```

### 2️⃣ Masuk ke Folder Proyek
```bash
cd decoder-only-transformer
```

### 3️⃣ Buat virtual environment
```bash
python -m venv .venv
```

Aktifkan virtual environment:
-  Windows (PowerShell)
```bash
.\.venv\Scripts\Activate.ps1
```
- Mac/Linux
```bash
source .venv/bin/activate
```

### 4️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 5️⃣ Jalankan program
Jalankan model Decoder-Only Transformer:
```bash
python main.py
```