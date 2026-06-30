# Rekomendasi Course (KNN) — Versi Web (Django)

Implementasi web dari "Contoh pemakaian" pada notebook
`Rekomendasi_Course_KNN_Udemy.ipynb` (Kelompok 2 — Machine Learning,
Teknik Informatika, Untag Surabaya).

Logika KNN-nya sama persis dengan notebook: pengguna mengisi 4 input
(topik, jam belajar/hari, level, rentang budget), sistem memfilter
course berdasarkan topik + budget, lalu mencari course terdekat dengan
K-Nearest Neighbor (fitur: durasi, level, harga — sudah di-scale
dengan `StandardScaler`, metric `cosine`, K=20). Hasilnya satu
**Anchor Course** + beberapa course lanjutan sebagai **Learning Path**,
ditampilkan sebagai jalur (trail) di halaman web.

## Struktur proyek

```
course_recommender/        # konfigurasi proyek Django (settings, urls)
recommender/                # app utama
  ml/engine.py               # port logika rekomendasi_course() dari notebook
  forms.py                   # form 4 input (topik, jam/hari, level, budget)
  views.py                   # FormView: terima input -> panggil engine -> render hasil
  urls.py
  apps.py                    # memuat dataset & melatih scaler sekali saat server start
  data/
    udemy_course_dataset.csv   # dataset hasil cleaning (83.146 baris)
    udemy_list_topics.txt      # daftar 405 topik
  templates/recommender/index.html
  static/recommender/css/style.css
manage.py
requirements.txt
```

## Cara menjalankan

1. (Opsional tapi disarankan) buat virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```

2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan migrasi (hanya untuk tabel bawaan Django — aplikasi ini
   tidak memakai database untuk data course, datanya langsung dari CSV):
   ```bash
   python manage.py migrate
   ```

4. Jalankan server:
   ```bash
   python manage.py runserver
   ```

5. Buka di browser: **http://127.0.0.1:8000/**

Saat server pertama kali start, dataset (83 ribuan baris) dimuat dan
`StandardScaler` dilatih sekali (lihat `recommender/apps.py`), supaya
proses ini tidak terjadi berulang setiap ada request.

## Mengganti dataset

Kalau dataset/daftar topik di-update, cukup timpa file di
`recommender/data/udemy_course_dataset.csv` dan
`recommender/data/udemy_list_topics.txt`, lalu restart server.
Skema kolom yang diharapkan tetap sama seperti hasil `data_cleaning.ipynb`:
`subject` (kode topik 1-405), `durations` (menit), `level` (1-4),
`price` (Rupiah).

## Mengubah parameter KNN

`GLOBAL_K` dan `GLOBAL_METRIC` ada di `recommender/ml/engine.py`,
persis seperti `GLOBAL_K`/`GLOBAL_METRIC` di notebook — tinggal
diubah di situ untuk eksperimen (mis. ganti metric ke `"euclidean"`
atau ubah K).
