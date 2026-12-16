import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import urllib.request
import os

st.set_page_config(page_title="Klasifikasi Motif Batik CNN", layout="wide")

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

menu = st.sidebar.radio("Menu", ["Selamat Datang", "Coba CNN", "Sebaran Motif"])

if menu == "Selamat Datang":
    st.title("Klasifikasi Motif Batik CNN")
    st.write("Aplikasi ini menggunakan CNN untuk mengklasifikasikan motif batik ke dalam 4 kategori: Kawung, Mega Mendung, Parang, dan Truntum.")
    st.markdown("""
    ### Identitas
    - **Nama:** Zalfa Khoerunissa
    - **NIM:** 2603101
    - **Kelas:** Fisika-1A
    - **Mata Kuliah:** Algoritma dan Pemrograman
    - **Dosen Pengampu:** Dr. Selly Feranie, M.Si; Lathifa Nur Ramdhania, M.Sc
    - **Universitas:** Universitas Pendidikan Indonesia
    """)

elif menu == "Coba CNN":
    st.title("Coba CNN")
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
    st.title("Sebaran Motif Batik di Indonesia")
    st.caption("Data sebaran berdasarkan wilayah asal motif batik.")
    
    data = {
        "Kawung": 3,          # Jawa Tengah, Yogyakarta, Surakarta
        "Mega Mendung": 1,    # Cirebon, Jawa Barat
        "Parang": 2,          # Yogyakarta, Surakarta
        "Truntum": 1          # Kasunanan Surakarta
    }
    
    st.bar_chart(data)
    
    st.markdown("""
    **Keterangan wilayah:**
    - **Kawung:** Jawa Tengah, Yogyakarta, Surakarta
    - **Mega Mendung:** Cirebon, Jawa Barat
    - **Parang:** Yogyakarta, Surakarta
    - **Truntum:** Kasunanan Surakarta
    """)
