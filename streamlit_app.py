import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import urllib.request
import os
import pandas as pd

st.set_page_config(page_title="Klasifikasi Motif Batik CNN", layout="wide")
st.markdown("""
<style>
h1 { color: #0B3D91 !important; }
h2 { color: #1E90FF !important; }
h3 { color: #4169E1 !important; }
p, li, label { color: #1a1a1a !important; }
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

menu = st.sidebar.radio("Menu", ["Selamat Datang", "Identitas", "Klasifikasi Batik", "Sebaran Motif"])

if menu == "Selamat Datang":
    st.title("Klasifikasi Motif Batik CNN")
    st.write(
        "Selamat datang di aplikasi klasifikasi motif batik berbasis CNN. "
        "Aplikasi ini dapat mengenali 4 motif batik: Kawung, Mega Mendung, Parang, dan Truntum."
    )
    st.write("Silakan pilih menu di sidebar untuk mulai menggunakan aplikasi.")

elif menu == "Identitas":
    st.markdown("""
    <div style="background: linear-gradient(135deg, #EAF3FF, #FFFFFF);
                padding: 24px; border-radius: 16px;
                border: 2px solid #1E90FF; box-shadow: 0 4px 12px rgba(0,0,0,0.1);">
        <h1 style="color:#0B3D91; margin-bottom: 4px;">👋 Halo, saya Zalfa!</h1>
        <p style="color:#1E90FF; font-size:18px; margin-top:0;">
            Mahasiswa Fisika yang sedang belajar Algoritma dan Pemrograman 🧪💻
        </p>
        <hr style="border: 1px solid #1E90FF;">
        <ul style="color:#1a1a1a; font-size:16px; line-height:1.8;">
            <li>🎓 <b>Nama:</b> Zalfa Khoerunissa</li>
            <li>🆔 <b>NIM:</b> 2603101</li>
            <li>🏫 <b>Kelas:</b> Fisika-1A</li>
            <li>📚 <b>Mata Kuliah:</b> Algoritma dan Pemrograman</li>
            <li>👩‍🏫 <b>Dosen Pengampu:</b> Dr. Selly Feranie, M.Si; Lathifa Nur Ramdhania, M.Sc</li>
            <li>🏛️ <b>Universitas:</b> Universitas Pendidikan Indonesia</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    st.title("Identitas")
    st.markdown("""
    - **Nama:** Zalfa Khoerunissa
    - **NIM:** 2603101
    - **Kelas:** Fisika-1A
    - **Mata Kuliah:** Algoritma dan Pemrograman
    - **Dosen Pengampu:** Dr. Selly Feranie, M.Si; Lathifa Nur Ramdhania, M.Sc
    - **Universitas:** Universitas Pendidikan Indonesia
    """)

elif menu == "Klasifikasi Batik":
    st.title("Klasifikasi Batik")
    uploaded = st.file_uploader("Unggah gambar batik", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB").resize((224, 224))
        st.image(img, caption="Gambar yang diunggah", width=300)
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

elif menu == "Sebaran Motif":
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

    if mode == 'Batang Bertumpuk (Stacked)':
        st.bar_chart(df_pemakaian, stack=True)
    elif mode == 'Batang Berdampingan (Grouped)':
        st.bar_chart(df_pemakaian, stack=False)
    else:
        st.area_chart(df_pemakaian)

    with st.expander('Lihat Rincian Angka Pemakaian'):
        st.dataframe(df_pemakaian, use_container_width=True)
