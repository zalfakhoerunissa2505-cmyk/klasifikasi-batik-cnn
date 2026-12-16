import streamlit as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import urllib.request
import os
import pandas as pd

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #FFE6F0 0%, #FFF5FA 50%, #FFFFFF 100%);
}
h1 { color: #C2185B !important; }
h2 { color: #E91E63 !important; }
h3 { color: #D81B60 !important; }
hr { border: 1px solid #FFB6C1 !important; }
.block-container {
    max-width: 1100px !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "batik_cnn_model.h5"
MODEL_URL = "https://github.com/zalfakhoerunissa2505-cmyk/klasifikasi-batik-cnn/releases/download/MODEL-CNN-BATIK/batik_cnn_model.h5"

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

@st.cache_resource
def load_my_model():
    return load_model(MODEL_PATH)

model = load_my_model()

CLASS_NAMES = ['Kawung', 'Mega_Mendung', 'Parang', 'Truntum']
DESKRIPSI = {
    'Kawung': "Motif Kawung berbentuk seperti buah kawung (kelapa) atau lonjong yang tersusun rapi. Melambangkan kesempurnaan, kesucian, dan umur panjang.",
    'Mega_Mendung': "Motif Mega Mendung berasal dari Cirebon. Bentuknya menyerupai awan bergelombang dengan gradasi warna biru. Melambangkan kesabaran dan ketenangan.",
    'Parang': "Motif Parang berbentuk garis miring menyerupai ombak atau bilah keris. Melambangkan kekuatan, keteguhan, dan semangat juang.",
    'Truntum': "Motif Truntum berbentuk bintang kecil yang tersebar di atas kain. Melambangkan cinta yang tumbuh kembali dan kesetiaan."
}

tab1, tab2, tab3, tab4 = st.tabs(["Selamat Datang", "Identitas", "Klasifikasi Batik", "Sebaran Motif"])

with tab1:
    st.title("Klasifikasi Motif Batik CNN")
    st.write("Aplikasi ini digunakan untuk mengetahui suatu gambar batik termasuk ke dalam motif Kawung, Mega Mendung, Parang, atau Truntum.")
    st.divider()
    st.markdown("""
    **Fungsi aplikasi:**
    - Mengenali motif batik dari gambar yang diunggah.
    - Menampilkan tingkat keyakinan model terhadap hasil prediksi.
    - Memberi keterangan singkat tentang motif yang terdeteksi.
    - Menampilkan data pemakaian motif batik berdasarkan kategori acara.
    """)
    st.divider()
    st.write("Pilih menu **Klasifikasi Batik** untuk mencoba prediksi, atau menu **Sebaran Motif** untuk melihat grafik pemakaian.")

with tab2:
    st.title("Identitas")
    st.divider()
    st.markdown("""
    - **Nama:** Zalfa Khoerunissa
    - **NIM:** 2603101
    - **Kelas:** Fisika-1A
    - **Mata Kuliah:** Algoritma dan Pemrograman
    - **Dosen Pengampu:** Dr. Selly Feranie, M.Si; Lathifa Nur Ramdhania, M.Sc
    - **Universitas:** Universitas Pendidikan Indonesia
    """)

with tab3:
    st.title("Klasifikasi Batik")
    uploaded = st.file_uploader("Unggah gambar batik", type=["jpg", "jpeg", "png"])
    if uploaded:
        try:
            img = Image.open(uploaded).convert("RGB").resize((224, 224))
            
            import base64
            from io import BytesIO
            buf = BytesIO()
            img.save(buf, format="JPEG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            st.markdown(
                f'<img src="data:image/jpeg;base64,{b64}" width="300" />',
                unsafe_allow_html=True
            )
            
            arr = np.array(img) / 255.0
            arr = np.expand_dims(arr, axis=0)
            preds = model.predict(arr)[0]
            hasil = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
            teratas = max(hasil, key=hasil.get)
            confidence = hasil[teratas]

            st.subheader("Hasil Prediksi")
            for nama, nilai in sorted(hasil.items(), key=lambda x: -x[1]):
                st.progress(nilai, text=f"{nama}: {nilai*100:.1f}%")

            if confidence < 0.70:
                st.warning("Motif tidak dikenali sebagai batik Kawung/Mega Mendung/Parang/Truntum. Kemungkinan ini adalah motif batik lain atau bukan gambar batik.")
            else:
                st.success(f"**Motif terdeteksi: {teratas}** (confidence {confidence*100:.1f}%)")
                st.write(DESKRIPSI[teratas])
        except Exception as e:
            st.error(f"Gagal memproses gambar: {e}")
with tab4:
    st.title("Analisis Pemakaian Motif Batik Indonesia")
    st.write("Data simulasi frekuensi pemakaian motif batik berdasarkan kategori acara.")

    kawung = {
        'Kerja & Kantor': 1450,
        'Seragam Instansi': 950,
        'Acara Resmi': 720,
        'Kasual & Harian': 410,
        'Pernikahan & Adat': 320,
    }

    mega_mendung = {
        'Kerja & Kantor': 890,
        'Seragam Instansi': 640,
        'Acara Resmi': 530,
        'Kasual & Harian': 1850,
        'Pernikahan & Adat': 280,
    }

    parang = {
        'Kerja & Kantor': 610,
        'Seragam Instansi': 420,
        'Acara Resmi': 1480,
        'Kasual & Harian': 210,
        'Pernikahan & Adat': 1390,
    }

    truntum = {
        'Kerja & Kantor': 340,
        'Seragam Instansi': 250,
        'Acara Resmi': 860,
        'Kasual & Harian': 190,
        'Pernikahan & Adat': 1720,
    }

    df_pemakaian = pd.DataFrame({
        'Kawung': kawung,
        'Mega Mendung': mega_mendung,
        'Parang': parang,
        'Truntum': truntum,
    })

    mode = st.radio(
        'Pilih Mode Tampilan Grafik:',
        [
            'Batang Bertumpuk (Stacked)',
            'Batang Berdampingan (Grouped)',
            'Grafik Area (Tren)',
        ],
    )

    import altair as alt

    df_long = df_pemakaian.reset_index().melt(id_vars='index', var_name='Motif', value_name='Jumlah')
    df_long = df_long.rename(columns={'index': 'Kategori Acara'})

    if mode == 'Batang Bertumpuk (Stacked)':
        chart = alt.Chart(df_long).mark_bar().encode(
            x=alt.X('Kategori Acara:N', title='Jenis Batik'),
            y=alt.Y('Jumlah:Q', title='Jumlah Pemakaian'),
            color='Motif:N'
        )
    elif mode == 'Batang Berdampingan (Grouped)':
        chart = alt.Chart(df_long).mark_bar().encode(
            x=alt.X('Kategori Acara:N', title='Jenis Batik'),
            y=alt.Y('Jumlah:Q', title='Jumlah Pemakaian'),
            color='Motif:N',
            xOffset='Motif:N'
        )
    else:
        chart = alt.Chart(df_long).mark_area().encode(
            x=alt.X('Kategori Acara:N', title='Jenis Batik'),
            y=alt.Y('Jumlah:Q', title='Jumlah Pemakaian'),
            color='Motif:N'
        )

    st.altair_chart(chart, use_container_width=True)

    with st.expander('Lihat Rincian Angka Pemakaian'):
        st.dataframe(df_pemakaian, use_container_width=True)
