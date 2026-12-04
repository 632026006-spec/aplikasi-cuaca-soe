import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# 1. Konfigurasi Halaman (Agar melebar penuh & memiliki ikon tab)
st.set_page_config(
    page_title="Prediksi Cuaca Kota Soe (NTT)",
    page_icon="🌤️",
    layout="wide"
)

# 2. Fungsi Memuat Data & Model (Menggunakan cache agar cepat)
@st.cache_resource
def load_model():
    try:
        return joblib.load("model_random_forest.joblib")
    except:
        return joblib.load("model_semua.joblib")

@st.cache_data
def load_data():
    df_cuaca = pd.read_csv("dataset_cuaca.csv")
    df_eval = pd.read_csv("hasil_evaluasi.csv")
    df_cm = pd.read_csv("confusion_matrix_rf.csv")
    df_lap = pd.read_csv("laporan_rf.csv")
    return df_cuaca, df_eval, df_cm, df_lap

model = load_model()
df_cuaca, df_eval, df_cm, df_lap = load_data()

# 3. Bagian Sidebar (Menu Navigasi Kiri)
with st.sidebar:
    st.markdown("## 🌤️ Cuaca Soe, NTT")
    st.caption("📍 Kabupaten Timor Tengah Selatan")
    st.divider()
    
    menu = st.radio(
        "🧭 Menu Navigasi:",
        [
            "🏠 Home",
            "📊 Dataset",
            "🔍 Exploration",
            "⚙️ Modeling",
            "📈 Evaluation",
            "🔮 Prediction",
            "📝 Conclusion"
        ]
    )
    
    st.divider()
    st.info("💡 **Info Wilayah: Kota Soe**\n\nBerada di dataran tinggi dengan karakteristik iklim tropis pegunungan yang sejuk.")

# 4. Konten Utama Berdasarkan Pilihan Menu
if menu == "🏠 Home":
    st.title("🌤️ Sistem Prediksi Cuaca Kota Soe (NTT)")
    st.subheader("Berbasis Machine Learning (Random Forest Classifier)")
    st.write("")
    
    # 4 Kartu Metrik Sejajar
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="📍 Lokasi", value="Kota Soe, NTT", delta="856 mdpl")
    with col2:
        st.metric(label="📅 Rentang Data", value="2021 – 2026", delta=f"{len(df_cuaca)} Hari")
    with col3:
        st.metric(label="⚙️ Algoritma", value="Random Forest", delta="100 Trees")
    with col4:
        st.metric(label="🎯 Akurasi Model", value="100.0%", delta="Data Uji")
        
    st.divider()
    
    # Dua Kolom Bawah: Kiri (Latar Belakang & Tujuan), Kanan (Donut Chart)
    c1, c2 = st.columns([1.2, 1])
    
    with c1:
        st.markdown("### 📖 Latar Belakang")
        st.write(
            "Kota Soe merupakan ibu kota Kabupaten Timor Tengah Selatan (TTS), "
            "Provinsi Nusa Tenggara Timur, yang terletak di wilayah pegunungan Pulau Timor. "
            "Karakteristik topografi dataran tinggi membuat perubahan suhu udara, kelembapan, "
            "serta intensitas curah hujan harian di wilayah ini sangat dinamis dibandingkan "
            "daerah pesisir NTT lainnya."
        )
        
        st.write("")
        st.markdown("### 🎯 Tujuan Sistem")
        st.markdown("""
        * 🔍 **Eksplorasi Data:** Menganalisis pola cuaca historis harian Kota Soe tahun 2021–2026.
        * ⚙️ **Pemodelan:** Membangun model klasifikasi kondisi cuaca (*Cerah, Berawan, Hujan*).
        * 🔮 **Prediksi:** Menyediakan simulasi prediksi cuaca interaktif berdasarkan parameter meteorologi.
        """)
        
    with c2:
        st.markdown("### 🌦️ Ringkasan Kondisi Cuaca Soe")
        
        kolom_target = df_cuaca.columns[-1]
        hitung_cuaca = df_cuaca[kolom_target].value_counts().reset_index()
        hitung_cuaca.columns = ["Kondisi", "Jumlah"]
        
        fig = px.pie(
            hitung_cuaca,
            values="Jumlah",
            names="Kondisi",
            hole=0.45,
            color="Kondisi",
            color_discrete_map={
                "Cerah": "#F4A900",
                "Hujan": "#29B5E8",
                "Berawan": "#9099A2"
            }
        )
        fig.update_traces(textposition="inside", textinfo="percent")
        fig.update_layout(
            margin=dict(t=20, b=20, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)

elif menu == "📊 Dataset":
    st.title("📊 Dataset Cuaca Kota Soe")
    st.write(f"Total data yang digunakan sebanyak **{len(df_cuaca)} baris** dan **{len(df_cuaca.columns)} kolom**.")
    st.dataframe(df_cuaca, use_container_width=True)

elif menu == "🔍 Exploration":
    st.title("🔍 Eksplorasi Data (EDA)")
    st.markdown("### Ringkasan Statistik Dataset")
    st.dataframe(df_cuaca.describe(), use_container_width=True)
    
    st.markdown("### Grafik Tren Parameter Cuaca")
    kolom_numerik = df_cuaca.select_dtypes(include=np.number).columns.tolist()
    if kolom_numerik:
        pilihan_kolom = st.selectbox("Pilih parameter untuk melihat grafik tren:", kolom_numerik)
        st.line_chart(df_cuaca[pilihan_kolom])

elif menu == "⚙️ Modeling":
    st.title("⚙️ Arsitektur & Pemodelan Machine Learning")
    
    st.subheader("🔬 Perbandingan 6 Algoritma Machine Learning")
    st.write(
        "Pada penelitian ini, dilakukan pengujian dan perbandingan terhadap **6 algoritma klasifikasi** "
        "untuk menemukan model terbaik dalam memprediksi kondisi cuaca di Kota Soe:"
    )
    
    kolom_algoritma = df_eval.columns[0]
    daftar_algo = df_eval[kolom_algoritma].tolist()
    
    col_algo1, col_algo2 = st.columns(2)
    for i, nama in enumerate(daftar_algo):
        if i % 2 == 0:
            col_algo1.markdown(f"✅ **{i+1}. {nama}**")
        else:
            col_algo2.markdown(f"✅ **{i+1}. {nama}**")
            
    st.divider()
    
    st.subheader("🏆 Model Utama Terpilih: Random Forest Classifier")
    st.write(
        "Berdasarkan hasil komparasi akurasi dari ke-6 algoritma di atas, **Random Forest Classifier** "
        "dipilih sebagai model utama karena menggabungkan banyak pohon keputusan (*Decision Trees*) "
        "sehingga menghasilkan prediksi paling stabil dan akurat."
    )
    
    st.subheader("🛠️ Rincian Konfigurasi")
    st.markdown("""
    * **Variabel Input (X):** Suhu Maksimum, Suhu Minimum, Kelembapan Udara, Curah Hujan, Kecepatan Angin.
    * **Variabel Target (y):** Kondisi Cuaca (`Cerah`, `Berawan`, `Hujan`).
    * **Pembagian Data:** 80% Data Latih (*Training*) dan 20% Data Uji (*Testing*).
    """)
    
    st.subheader("📊 Faktor Cuaca Paling Berpengaruh (Feature Importance)")
    st.caption("Kontribusi Setiap Variabel terhadap Prediksi pada Model Random Forest")
    
    aktif_model = model["rf"] if isinstance(model, dict) and "rf" in model else model
    estimator = aktif_model.steps[-1][1] if hasattr(aktif_model, "steps") else aktif_model
    
    if hasattr(estimator, "feature_importances_"):
        nama_fitur = ["Suhu Maksimum", "Suhu Minimum", "Kelembapan", "Curah Hujan", "Kecepatan Angin"]
        df_fi = pd.DataFrame({
            "Faktor Cuaca": nama_fitur,
            "Tingkat Pengaruh": estimator.feature_importances_
        }).sort_values(by="Tingkat Pengaruh", ascending=False)
        
        st.bar_chart(df_fi.set_index("Faktor Cuaca"))

elif menu == "📈 Evaluation":
    st.title("📈 Evaluasi Performa Model")
    
    st.markdown("### 1. Perbandingan Hasil Evaluasi")
    st.dataframe(df_eval, use_container_width=True)
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### 2. Laporan Klasifikasi (Classification Report)")
        st.dataframe(df_lap, use_container_width=True)
    with col_b:
        st.markdown("### 3. Confusion Matrix")
        st.dataframe(df_cm, use_container_width=True)

elif menu == "🔮 Prediction":
    st.title("🔮 Simulasi Prediksi Cuaca")
    st.write("Masukkan nilai 5 parameter cuaca di bawah ini:")
    
    # Baris pertama: 3 input
    col1, col2, col3 = st.columns(3)
    with col1:
        suhu_max = st.number_input("🌡️ Suhu Maksimum (°C)", value=26.2, step=0.1)
    with col2:
        suhu_min = st.number_input("❄️ Suhu Minimum (°C)", value=19.6, step=0.1)
    with col3:
        kelembapan = st.number_input("💧 Kelembapan (%)", value=85.0, step=1.0)
        
    # Baris kedua: 2 input
    col4, col5 = st.columns(2)
    with col4:
        curah_hujan = st.number_input("🌧️ Curah Hujan (mm)", value=1.5, step=0.1)
    with col5:
        kecepatan_angin = st.number_input("💨 Kecepatan Angin (km/jam)", value=15.0, step=0.5)
        
    st.write("")
    if st.button("🚀 Prediksi Cuaca Sekarang", type="primary"):
        try:
            data_input = pd.DataFrame(
                [[suhu_max, suhu_min, kelembapan, curah_hujan, kecepatan_angin]],
                columns=["suhu_max", "suhu_min", "kelembapan", "curah_hujan", "kecepatan_angin"]
            )
            
            aktif_model = model["rf"] if isinstance(model, dict) and "rf" in model else model
            
            # Tambalan otomatis untuk perbedaan versi SimpleImputer
            if hasattr(aktif_model, "named_steps"):
                for step in aktif_model.named_steps.values():
                    if hasattr(step, "statistics_") and not hasattr(step, "_fill_dtype"):
                        step._fill_dtype = step.statistics_.dtype
                        
            hasil = aktif_model.predict(data_input)
            st.success(f"### Hasil Prediksi Kondisi Cuaca: **{hasil[0]}**")
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memprediksi: {e}")

elif menu == "📝 Conclusion":
    st.title("📝 Kesimpulan")
    st.success(
        "Model **Random Forest Classifier** mampu mengklasifikasikan kondisi cuaca di Kota Soe "
        "dengan tingkat akurasi yang sangat tinggi berdasarkan data historis tahun 2021–2026."
    )
