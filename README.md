# ML_Masagus-M.-Ramzi
Project ini disubmit untuk memenuhi assignment GDGoC 2026/27, Machine Learning
Nama: Masagus Muhammad Ramzi
Divisi: Machine Learning (GDGOC Edition 2026/2027)
Dataset: Hotel Booking Demand (https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
Dua berkas yang digunakan:  hotel_bookings.csv: dataset mentah asli Kaggle.
                            hotel_bookings_clean.csv: dataset hasil setelah cleaning.
                            
## Case Study “From Data to Insight: Exploratory Data Analysis for Hotel Booking Demand Decision Making”
Proyek analisis data (Exploratory Data Analysis) dan pemodelan klasifikasi berbasis dataset Hotel Booking Demand untuk mengidentifikasi pola pembatalan reservasi, musiman tarif harian rata-rata (ADR), serta faktor pendorong risiko pembatalan pada City Hotel dan Resort Hotel.

### Cara Menjalankan Notebook dan Dashboard
1. Persiapan Lingkungan
   Pastikan Python 3.12 atau lebih baru terpasang, lalu instal seluruh dependensi:
[Code snippet](textBlock;label:code_block:pip%20install%20-r%20requirements.txt)  

2. Menjalankan Notebook (notebook.ipynb)
  Buka notebook.ipynb melalui Jupyter Notebook, VS Code, atau Google Colab, lalu jalankan seluruh sel secara berurutan (Run All).    Proses di sel Cleaning Data akan menghasilkan hotel_bookings_clean.csv secara otomatis.

3. Menjalankan Dashboard (dashboard.py)
[Code snippet](textBlock;label:code_block:streamlit%20run%20dashboard.py)  
Jika menggunakan uv:
[Code snippet](textBlock;label:code_block:uv%20run%20--python%203.12%20--with%20streamlit%20--with%20pandas%20--with%20numpy%20--with%20scipy%20--with%20scikit-learn%20--with%20plotly%20streamlit%20run%20dashboard.py)  
  
Dashboard dapat diakses melalui browser di http://localhost:8501 atau anda dapat langsung membuka di website yaitu: https://gdgoc-ramzi-ml.streamlit.app/

## Ringkasan Insight

- **Pembersihan data krusial:** penghapusan 32.164 baris bermasalah (119.390 menjadi 87.226 baris) menurunkan tingkat pembatalan dari **37,04%** menjadi **27,52%** dan menggeser rata-rata ADR dari **€101,83** ke **€106,46** (median **€94,58** ke **€98,20**).
- **City Hotel lebih rentan batal:** tingkat batal *City Hotel* (**30,10%**) lebih tinggi dibanding *Resort Hotel* (**23,48%**).
- **Musiman ADR berbeda:** *Resort Hotel* memuncak di **Agustus (€187,57)** dan terendah di **November (€48,87)**, sedangkan *City Hotel* lebih stabil dengan puncak di **Mei (€128,06)**.
- **Risiko tertinggi pada `lead_time` panjang, `Online TA`, dan `Non Refund`:** pembatalan melonjak dari **8,41%** (`0-7 hr`) menjadi **40,78%** (`>365 hr`; median batal 80 hr vs check-in 38 hr). Kanal *Online TA* (**35,38%**) tertinggi dibanding *Direct* (**14,75%**), dan deposit *Non Refund* mencatat anomali batal **94,70%** (Chi-Square `2.374,42`, *p < 0,001*).
- **Model prediksi (Logistic Regression L2):** mencapai **ROC-AUC 0,789** (akurasi **78,0%**) tanpa *data leakage*, unggul atas baseline `lead_time + adr` (**AUC 0,643**); permintaan parkir dan permintaan khusus paling kuat menekan risiko batal.
- **Rekomendasi utama:** terapkan konfirmasi H-14/H-7 untuk *Online TA* & *Groups* dengan `lead_time > 90` hari tanpa permintaan khusus, audit pencatatan *Non Refund* di PMS, serta terapkan *dynamic pricing* musiman sambil mendorong kanal *Direct*.
