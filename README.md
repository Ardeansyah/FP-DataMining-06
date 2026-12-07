# Final Project Data Mining — Streamlit

Aplikasi ini menampilkan EDA dan pemodelan Association Rule Mining untuk dua skenario.

## Struktur repository

```text
.
├── app.py
├── requirements.txt
├── README.md
└── data/
    ├── Data_Transaksi_2.csv
    └── Fashion_Retail_Cleaned.csv
```

## Menjalankan secara lokal untuk pengujian

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit untuk memeriksa aplikasi sebelum deployment online.

## Deployment online ke Streamlit Community Cloud

1. Buat repository GitHub baru.
2. Unggah seluruh isi folder project ini ke root repository (jangan mengunggah folder pembungkus `FP_DM_Streamlit` sebagai satu subfolder jika ingin memakai path `app.py`).
3. Pastikan `app.py`, `requirements.txt`, `README.md`, dan folder `data/` terlihat pada halaman utama repository.
4. Buka https://share.streamlit.io/ dan masuk menggunakan GitHub.
5. Pilih **Create app**.
6. Pilih repository, branch `main`, dan file utama `app.py`.
7. Klik **Deploy** dan tunggu proses instalasi dependency serta startup selesai.
8. Buka URL `*.streamlit.app` yang diberikan. Uji semua halaman dan tombol pemodelan.
9. Simpan URL publik tersebut untuk dicantumkan dalam PDF terpisah sesuai FP Guide.

## Catatan

- Skenario 1 memakai nilai support dan confidence yang dapat diatur melalui slider. Kedua algoritma memakai nilai yang sama pada satu eksekusi agar perbandingan adil.
- Skenario 2 memakai nilai awal sesuai konfigurasi penelitian: support 0.0036, confidence 0.55, dan lift > 1.10. Kontrol parameter tetap tersedia untuk eksplorasi.
- Setiap baris `Fashion_Retail_Cleaned.csv` diperlakukan sebagai satu transaksi yang terdiri dari token Product, Payment, dan Spending.
- Repository publik berarti file dataset di dalamnya dapat diunduh publik. Pastikan penggunaan dataset sesuai lisensi/sumbernya dan tidak mengandung data pribadi yang tidak boleh dipublikasikan.
- Waktu eksekusi yang ditampilkan merupakan waktu pengukuran saat aplikasi menjalankan algoritma pada lingkungan Streamlit, sehingga dapat berbeda dari Google Colab atau perangkat lokal.
