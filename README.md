# Deteksi Aksara Madura dengan YOLOv8s

Letakkan `best.pt` dari folder `weights` skenario training terbaik sejajar dengan `app.py`. Gunakan checkpoint hasil training dataset Aksara Madura milikmu. Nama kelas diambil langsung dari checkpoint.

## Menjalankan di laptop

Gunakan Python 3.11 atau 3.12. Dari folder proyek, jalankan perintah berikut. Jika terminal mengenali Python sebagai `py`, ganti `python` dengan `py`.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy di Streamlit Community Cloud

1. Simpan `app.py`, `requirements.txt`, `packages.txt`, dan `best.pt` di root repositori GitHub.
2. Buka https://share.streamlit.io, pilih **Create app**, lalu pilih repositori dan branch yang berisi proyek.
3. Isi **Main file path** dengan `app.py`. Pilih Python 3.12 di **Advanced settings**, lalu tekan **Deploy**.

Jika checkpoint gagal dimuat karena versi Ultralytics berbeda, cek versi di lingkungan training dengan `python -m pip show ultralytics`. Sesuaikan pin Ultralytics di `requirements.txt` dengan versi yang kompatibel dengan checkpoint.

## Mencoba gambar uji

Unggah gambar yang berisi satu huruf, beberapa huruf, atau satu kalimat. Mulai dengan ukuran input 640 dan confidence 0,25. Untuk membandingkan hasil antarukuran input, uji gambar yang sama pada 640, 960, dan 1280 dengan confidence tetap. Simpan hasil PNG dan CSV setiap percobaan.

Aplikasi menampilkan bounding box, kelas, dan confidence setiap objek yang terdeteksi. Aplikasi tidak menyusun karakter menjadi transkripsi kalimat.
