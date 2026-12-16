# Prediksi Harga Rumah Ames (Streamlit)

Regresi harga rumah dengan dataset Ames Housing: EDA, preprocessing, 4 model, metrik, dan prediksi (satuan atau CSV).

## Menjalankan di komputer
    pip install -r requirements.txt
    streamlit run app.py

## Deploy gratis ke Streamlit Community Cloud
1. Buat repository **public** di GitHub.
2. Unggah `app.py`, `requirements.txt`, `AmesHousing.csv`, `README.md` ke halaman utama repo.
3. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
4. Klik **Create app**, pilih repo, branch `main`, file `app.py`.
5. Di **Advanced settings** pilih Python **3.13**, lalu **Deploy**.
6. Salin URL aplikasi untuk dikumpulkan di Mentari.

## Catatan
- Model memakai 18 fitur terpilih agar form prediksi tetap ringkas.
- Data berasal dari penjualan di Ames, Iowa (2006-2010), jadi hasil tidak berlaku untuk pasar lain.
