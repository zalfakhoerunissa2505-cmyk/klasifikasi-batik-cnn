import streamlit as st
import numpy as np
import pandas as pd
import altair as alt
from tensorflow.keras.models import load_model
from PIL import Image
import urllib.request
import os
import base64
from io import BytesIO

st.set_page_config(
    page_title="Klasifikasi Motif Batik",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Poppins:wght@400;500;600&display=swap');

:root {
    color-scheme: light !important;
}
html, body, [class*="css"], .stApp, .main, .block-container {
    background-color: #FDF8F0 !important;
    color: #2B1B0E !important;
    font-family: 'Poppins', sans-serif !important;
    color-scheme: light !important;
}
h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #3E2415 !important;
    font-weight: 700 !important;
}
p, li, span, label, div, .stMarkdown, .stText {
    color: #2B1B0E !important;
}
.stApp {
    background-color: #FDF8F0 !important;
    background-image:
        repeating-linear-gradient(
            45deg,
            rgba(201,166,107,0.06) 0px,
            rgba(201,166,107,0.06) 2px,
            transparent 2px,
            transparent 12px
        ),
        linear-gradient(135deg, #FDF8F0 0%, #F5EBDC 100%) !important;
}
hr {
    border: 1px solid #D9C7A8 !important;
}
.block-container {
    max-width: 1200px !important;
    padding: 2.5rem 2rem 2rem 2rem !important;
}

/* Navigasi tombol */
div[role="radiogroup"] {
    flex-direction: row !important;
    justify-content: center !important;
    gap: 12px !important;
    flex-wrap: wrap !important;
    border-bottom: none !important;
    padding-bottom: 0 !important;
    margin-bottom: 24px !important;
}
div[role="radiogroup"] label {
    background: #EADBC4 !important;
    border: 2px solid #8B5E3C !important;
    border-radius: 10px !important;
    padding: 12px 20px !important;
    color: #3E2415 !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    cursor: pointer !important;
    box-shadow: 0 3px 0 #C9A66B !important;
    transition: all 0.15s ease !important;
}
div[role="radiogroup"] label:hover {
    background: #F5EBDC !important;
    transform: translateY(-2px);
    box-shadow: 0 5px 0 #C9A66B !important;
}
div[role="radiogroup"] label[data-checked="true"] {
    background: #8B5E3C !important;
    color: #FFF8EC !important;
    border-color: #3E2415 !important;
    box-shadow: 0 3px 0 #3E2415 !important;
    transform: translateY(1px);
}
div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* Paksa input, select, expander, tabel tetap terang */
input, textarea, select, .stSelectbox, .stMultiSelect, .stFileUploader,
.stExpander, .stDataFrame, .stTable {
    background-color: #FFFDF8 !important;
    color: #2B1B0E !important;
    border-color: #D9C7A8 !important;
}
.stExpander summary {
    color: #3E2415 !important;
    font-weight: 600 !important;
}

.card {
    background: #FFFDF8 !important;
    border: 1px solid #E3D4B8 !important;
    border-radius: 8px !important;
    padding: 16px 20px !important;
    margin-bottom: 12px !important;
    box-shadow: 0 1px 3px rgba(90,62,43,0.06) !important;
}
.label {
    color: #6B4A2E !important;
    font-size: 13px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
    margin-bottom: 2px !important;
    font-weight: 600 !important;
}
.value {
    color: #2B1B0E !important;
    font-size: 16px !important;
    font-weight: 500 !important;
    margin-bottom: 12px !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex; align-items:center; justify-content:space-between;
            background:#F5EBDC; padding:16px 24px; border-radius:10px;
            border:1px solid #E3D4B8; margin-bottom:16px;">
    <div>
        <div style="font-family:'Playfair Display',serif; font-size:24px;
                    font-weight:700; color:#3E2415;">Klasifikasi Motif Batik</div>
        <div style="font-size:13px; color:#6B4A2E;">Universitas Pendidikan Indonesia</div>
    </div>
    <div style="font-size:13px; color:#6B4A2E;">Algoritma dan Pemrograman</div>
</div>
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
    'Kawung': {
        'asal': "Jawa Tengah, Yogyakarta, Surakarta",
        'ciri': "Bentuk lonjong seperti buah kawung (kelapa) tersusun rapi",
        'makna': "Kesempurnaan, kesucian, dan umur panjang"
    },
    'Mega_Mendung': {
        'asal': "Cirebon, Jawa Barat",
        'ciri': "Awan bergelombang dengan gradasi warna biru",
        'makna': "Kesabaran, ketenangan, dan kemampuan mengendalikan emosi"
    },
    'Parang': {
        'asal': "Yogyakarta, Surakarta",
        'ciri': "Garis miring menyerupai ombak atau bilah keris",
        'makna': "Kekuatan, keteguhan, dan semangat juang"
    },
    'Truntum': {
        'asal': "Kasunanan Surakarta, Jawa Tengah",
        'ciri': "Bintang kecil tersebar di atas kain",
        'makna': "Cinta yang tumbuh kembali dan kesetiaan"
    }
}

SEBARAN = {
    'Kerja & Kantor': {'Kawung': 1450, 'Mega Mendung': 890, 'Parang': 610, 'Truntum': 340},
    'Seragam Instansi': {'Kawung': 950, 'Mega Mendung': 640, 'Parang': 420, 'Truntum': 250},
    'Acara Resmi': {'Kawung': 720, 'Mega Mendung': 530, 'Parang': 1480, 'Truntum': 860},
    'Kasual & Harian': {'Kawung': 410, 'Mega Mendung': 1850, 'Parang': 210, 'Truntum': 190},
    'Pernikahan & Adat': {'Kawung': 320, 'Mega Mendung': 280, 'Parang': 1390, 'Truntum': 1720},
}

if "menu" not in st.session_state:
    st.session_state.menu = "Beranda"

def pindah_ke_klasifikasi():
    st.session_state.menu = "Klasifikasi Batik"

menu = st.radio(
    "Navigasi",
    ["Beranda", "Identitas", "Klasifikasi Batik", "Sebaran Motif", "Kamus Batik", "Tips Mengenali", "Tentang Aplikasi"],
    horizontal=True,
    label_visibility="collapsed",
    key="menu"
)

if menu == "Beranda":
    st.title("Klasifikasi Motif Batik dengan CNN")
    st.write(
        "Aplikasi ini mengenali empat motif batik Indonesia menggunakan model "
        "Convolutional Neural Network (CNN). Unggah gambar batik untuk melihat "
        "hasil klasifikasi beserta keterangan motifnya."
    )
    st.divider()
    st.subheader("Motif yang Didukung")
    st.markdown("""
    - **Kawung** — Jawa Tengah, Yogyakarta, Surakarta
    - **Mega Mendung** — Cirebon, Jawa Barat
    - **Parang** — Yogyakarta, Surakarta
    - **Truntum** — Kasunanan Surakarta
    """)
    st.divider()

    with st.expander("Tentang Batik & UNESCO"):
        st.write(
            "Batik Indonesia diakui UNESCO sebagai Warisan Budaya Takbenda "
            "pada 2 Oktober 2009. Pengakuan ini mencakup proses membatik, "
            "motif, serta nilai filosofis yang diwariskan dari generasi ke "
            "generasi. Tanggal 2 Oktober kemudian ditetapkan sebagai Hari "
            "Batik Nasional."
        )
        st.write(
            "Motif batik tidak hanya berfungsi sebagai hiasan, tetapi juga "
            "mengandung makna simbolis yang berkaitan dengan status sosial, "
            "lingkungan, dan nilai kehidupan masyarakat Jawa."
        )

    st.button("Buka Klasifikasi Batik", on_click=pindah_ke_klasifikasi)

elif menu == "Identitas":
    st.title("Identitas")
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="card">
            <h3 style="color:#3E2415;">Profil</h3>
            <div class="label">Nama</div><div class="value">Zalfa Khoerunissa</div>
            <div class="label">NIM</div><div class="value">2603101</div>
            <div class="label">Kelas</div><div class="value">Fisika-1A</div>
            <div class="label">Program Studi</div><div class="value">Fisika</div>
            <div class="label">Mata Kuliah</div><div class="value">Algoritma dan Pemrograman</div>
            <div class="label">Dosen Pengampu</div>
            <div class="value">Dr. Selly Feranie, M.Si; Lathifa Nur Ramdhania, M.Sc</div>
            <div class="label">Universitas</div>
            <div class="value">Universitas Pendidikan Indonesia</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card">
            <h3 style="color:#3E2415;">Spesifikasi Model</h3>
            <div class="label">Arsitektur</div>
            <div class="value">CNN — 3 blok Conv2D + MaxPooling, Dense 128, Dense 4</div>
            <div class="label">Input</div><div class="value">Citra 224 × 224 piksel, RGB</div>
            <div class="label">Jumlah Kelas</div><div class="value">4 motif</div>
            <div class="label">Data Latih</div><div class="value">1.440 gambar</div>
            <div class="label">Data Validasi</div><div class="value">359 gambar</div>
        </div>
        """, unsafe_allow_html=True)

elif menu == "Klasifikasi Batik":
    st.title("Klasifikasi Batik")
    uploaded = st.file_uploader("Unggah gambar batik", type=["jpg", "jpeg", "png"])
    if uploaded:
        try:
            img = Image.open(uploaded).convert("RGB").resize((224, 224))
            buf = BytesIO()
            img.save(buf, format="JPEG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            st.markdown(
                f'<img src="data:image/jpeg;base64,{b64}" width="280" '
                f'style="border-radius:8px; border:1px solid #D9C7A8;" />',
                unsafe_allow_html=True
            )
            arr = np.array(img) / 255.0
            arr = np.expand_dims(arr, axis=0)
            preds = model.predict(arr)[0]
            hasil = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
            teratas = max(hasil, key=hasil.get)
            confidence = hasil[teratas]

            if confidence < 0.70:
                st.warning(
                    "Motif tidak dikenali sebagai batik Kawung/Mega Mendung/Parang/Truntum. "
                    "Kemungkinan ini adalah motif batik lain atau bukan gambar batik."
                )
            else:
                st.subheader("Hasil Prediksi")
                st.success(f"**Motif terdeteksi: {teratas}**")

                df_prob = pd.DataFrame({
                    "Motif": list(hasil.keys()),
                    "Skor": [v for v in hasil.values()]
                })
                chart_prob = alt.Chart(df_prob).mark_bar().encode(
                    x=alt.X("Motif:N", title="Motif"),
                    y=alt.Y("Skor:Q", title="Skor Probabilitas"),
                    color=alt.Color("Motif:N", legend=None),
                    tooltip=["Motif", alt.Tooltip("Skor:Q", format=".2f")]
                )
                st.altair_chart(chart_prob, use_container_width=True)

                info = DESKRIPSI[teratas]
                st.markdown(f"""
                <div class="card">
                    <h3 style="color:#3E2415; margin-top:0;">Tentang Motif {teratas}</h3>
                    <div class="label">Asal Daerah</div><div class="value">{info['asal']}</div>
                    <div class="label">Ciri Visual</div><div class="value">{info['ciri']}</div>
                    <div class="label">Makna Filosofi</div><div class="value">{info['makna']}</div>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Gagal memproses gambar: {e}")

elif menu == "Sebaran Motif":
    st.title("Sebaran Pemakaian Motif Batik")
    st.write("Data simulasi frekuensi pemakaian motif batik berdasarkan kategori acara.")
    df = pd.DataFrame(SEBARAN).T
    df.index.name = "Kategori Acara"
    df_long = df.reset_index().melt(
        id_vars="Kategori Acara", var_name="Motif", value_name="Jumlah"
    )
    kategori_pilihan = st.multiselect(
        "Filter Kategori Acara:",
        options=df.index.tolist(),
        default=df.index.tolist()
    )
    if kategori_pilihan:
        df_filter = df_long[df_long["Kategori Acara"].isin(kategori_pilihan)]
        mode = st.radio(
            "Pilih Mode Tampilan Grafik:",
            ["Batang Bertumpuk (Stacked)", "Batang Berdampingan (Grouped)", "Grafik Area (Tren)"]
        )
        base = alt.Chart(df_filter).encode(
            x=alt.X("Kategori Acara:N", title="Kategori Acara"),
            y=alt.Y("Jumlah:Q", title="Jumlah Pemakaian"),
            color=alt.Color("Motif:N", title="Jenis Batik"),
            tooltip=["Kategori Acara", "Motif", "Jumlah"]
        )
        if mode == "Batang Bertumpuk (Stacked)":
            chart = base.mark_bar()
        elif mode == "Batang Berdampingan (Grouped)":
            chart = base.mark_bar().encode(xOffset="Motif:N")
        else:
            chart = base.mark_area()
        st.altair_chart(chart, use_container_width=True)
        with st.expander("Lihat Rincian Angka Pemakaian"):
            st.dataframe(df_filter, use_container_width=True)
    else:
        st.info("Pilih minimal satu kategori acara untuk menampilkan grafik.")

elif menu == "Kamus Batik":
    st.title("Kamus Batik")
    st.write("Glosarium istilah batik: alat, bahan, proses, dan motif.")
    st.divider()

    st.subheader("Alat & Bahan")
    st.markdown("""
    <div class="card">
        <div class="label">Canting</div>
        <div class="value">Alat untuk menggambar motif batik tulis dengan lilin malam.</div>
        <div class="label">Cap</div>
        <div class="value">Alat berbentuk stempel untuk membuat motif batik cap.</div>
        <div class="label">Malam</div>
        <div class="value">Lilin panas yang digunakan untuk menggambar motif pada kain.</div>
        <div class="label">Soga</div>
        <div class="value">Kayu yang menghasilkan warna coklat khas batik Jawa.</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Proses")
    st.markdown("""
    <div class="card">
        <div class="label">Tulis</div>
        <div class="value">Batik yang dibuat dengan canting, bukan cap.</div>
        <div class="label">Nglorod</div>
        <div class="value">Proses melelehkan lilin malam dengan air panas setelah pewarnaan.</div>
        <div class="label">Wedel</div>
        <div class="value">Kain batik yang sudah selesai diwarnai dan siap dipakai.</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Motif")
    st.markdown("""
    <div class="card">
        <div class="label">Kawung</div>
        <div class="value">Motif berbentuk buah kawung, melambangkan kesempurnaan.</div>
        <div class="label">Mega Mendung</div>
        <div class="value">Motif awan bergelombang dari Cirebon.</div>
        <div class="label">Parang</div>
        <div class="value">Motif garis miring menyerupai ombak atau bilah keris.</div>
        <div class="label">Truntum</div>
        <div class="value">Motif bintang kecil, melambangkan cinta yang tumbuh kembali.</div>
    </div>
    """, unsafe_allow_html=True)

elif menu == "Tips Mengenali":
    st.title("Tips Mengenali Motif")
    st.write("Ciri visual yang membantu membedakan empat motif batik.")
    st.divider()

    tips = [
        ("Kawung", "Perhatikan bentuk lonjong seperti buah kelapa yang tersusun rapi dan simetris. Biasanya berwarna coklat atau biru tua."),
        ("Mega Mendung", "Cari awan bergelombang dengan gradasi warna biru. Garisnya melengkung lembut, bukan miring tajam."),
        ("Parang", "Perhatikan garis miring diagonal yang menyerupai ombak atau bilah keris. Polanya berulang dan tegas."),
        ("Truntum", "Cari bintang kecil yang tersebar merata di atas kain. Ukurannya kecil dan jaraknya teratur."),
    ]

    for nama, isi in tips:
        st.markdown(f"""
        <div class="card">
            <h3 style="color:#3E2415; margin-top:0;">{nama}</h3>
            <div class="value">{isi}</div>
        </div>
        """, unsafe_allow_html=True)

elif menu == "Tentang Aplikasi":
    st.title("Tentang Aplikasi")
    st.write("Informasi singkat tentang aplikasi klasifikasi motif batik.")
    st.divider()

    st.subheader("Tujuan")
    st.write(
        "Aplikasi ini dibuat untuk membantu mengenali motif batik Indonesia "
        "menggunakan model Convolutional Neural Network (CNN). Pengguna dapat "
        "mengunggah gambar batik dan melihat hasil klasifikasi beserta "
        "keterangan motifnya."
    )

    st.subheader("Fitur")
    st.markdown("""
    - Klasifikasi motif batik (Kawung, Mega Mendung, Parang, Truntum)
    - Grafik skor probabilitas tiap motif
    - Keterangan asal daerah, ciri visual, dan makna filosofi
    - Data pemakaian motif berdasarkan kategori acara
    - Kamus istilah batik dan tips mengenali motif
    """)

    st.subheader("Teknologi")
    st.markdown("""
    - Model: CNN (3 blok Conv2D + MaxPooling, Dense 128, Dense 4)
    - Input: citra 224 × 224 piksel, RGB
    - Framework: TensorFlow/Keras
    - Antarmuka: Streamlit
    """)

    st.subheader("Catatan")
    st.write(
        "Data pemakaian motif pada menu Sebaran Motif bersifat simulasi. "
        "Hasil klasifikasi bergantung pada kualitas gambar yang diunggah."
    )
