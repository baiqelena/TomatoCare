
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import torch
import open_clip

from PIL import Image
from datetime import datetime


# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="TomatoCare - AI Plant Doctor",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. KONFIGURASI MOBILECLIP2
# =====================================================

CLIP_MIN_SCORE = 0.20
CLIP_MIN_MARGIN = 0.005

POSITIVE_PROMPTS = [
    "a close up photograph of a tomato plant leaf",
    "a photograph of a tomato leaf attached to a tomato plant",
    "a healthy green tomato leaf",
    "a diseased tomato leaf with visible symptoms",
    "a tomato plant foliage showing leaf disease",
    "a compound leaf from a tomato plant",
    "a tomato leaf with yellow and brown disease spots",
    "a real photograph of Solanum lycopersicum leaves"
]

NEGATIVE_PROMPTS = [
    "a photograph of a person",
    "a photograph of an animal",
    "a photograph of a vehicle",
    "a photograph of a building",
    "a photograph of food",
    "a photograph of a flower",
    "a photograph of grass",
    "a photograph of a landscape",
    "a photograph of a tree trunk",
    "a photograph of an artificial plastic leaf",
    "a photograph of a non-plant object"
]


# =====================================================
# 3. CSS / DESAIN
# =====================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background-color: #f5f9f4;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #123d2a 0%,
        #1b593b 100%
    );
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    color: #174d32;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    color: #6b8171;
    font-size: 15px;
    margin-bottom: 25px;
}

.hero {
    background: linear-gradient(
        135deg,
        #174d32,
        #398653
    );
    color: white;
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
}

.hero p {
    color: #e5f4e8;
    font-size: 16px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #e3eee4;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #20583a;
}

.info-card p {
    color: #607365;
}

.result-card {
    background: white;
    border-left: 6px solid #31965a;
    padding: 24px;
    border-radius: 15px;
    margin-top: 15px;
}

div.stButton > button {
    background-color: #23834c;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 24px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #17653a;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. INFORMASI 10 KELAS PENYAKIT
# =====================================================

disease_info = {

    "bacterial_spot": {
        "name": "Bacterial Spot",
        "description": (
            "Penyakit bercak bakteri yang ditandai "
            "dengan bercak kecil gelap pada daun."
        ),
        "cause": "Infeksi bakteri pada tanaman tomat.",
        "treatment": [
            "Buang bagian tanaman yang terinfeksi.",
            "Hindari membasahi daun saat penyiraman.",
            "Jaga kebersihan lingkungan tanaman.",
            "Gunakan benih yang sehat."
        ]
    },

    "early_blight": {
        "name": "Early Blight",
        "description": (
            "Penyakit hawar awal yang ditandai bercak "
            "cokelat dengan pola lingkaran konsentris."
        ),
        "cause": "Infeksi jamur Alternaria.",
        "treatment": [
            "Pangkas daun yang terinfeksi.",
            "Hindari penyiraman dari atas tanaman.",
            "Jaga jarak tanam agar sirkulasi udara baik.",
            "Gunakan fungisida sesuai petunjuk."
        ]
    },

    "healthy": {
        "name": "Healthy Leaf",
        "description": (
            "Daun tomat terlihat sehat tanpa gejala "
            "penyakit yang terdeteksi."
        ),
        "cause": "Tidak ditemukan indikasi penyakit oleh model.",
        "treatment": [
            "Pertahankan penyiraman secara teratur.",
            "Pastikan tanaman mendapat sinar matahari.",
            "Lakukan pemupukan sesuai kebutuhan.",
            "Pantau kondisi daun secara berkala."
        ]
    },

    "late_blight": {
        "name": "Late Blight",
        "description": (
            "Penyakit hawar daun yang dapat menyebabkan "
            "bercak gelap dan kerusakan jaringan daun."
        ),
        "cause": "Infeksi Phytophthora infestans.",
        "treatment": [
            "Pisahkan tanaman yang menunjukkan gejala.",
            "Buang bagian tanaman yang terinfeksi.",
            "Kurangi kelembapan berlebih.",
            "Gunakan fungisida sesuai rekomendasi."
        ]
    },

    "leaf_mold": {
        "name": "Leaf Mold",
        "description": (
            "Penyakit kapang daun yang sering muncul "
            "dalam kondisi lingkungan lembap."
        ),
        "cause": "Infeksi jamur Passalora fulva.",
        "treatment": [
            "Tingkatkan sirkulasi udara.",
            "Kurangi kelembapan di sekitar tanaman.",
            "Buang daun yang terinfeksi.",
            "Hindari penyiraman pada permukaan daun."
        ]
    },

    "septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "description": (
            "Bercak daun septoria berupa bintik kecil "
            "dengan pusat berwarna terang."
        ),
        "cause": "Infeksi jamur Septoria lycopersici.",
        "treatment": [
            "Buang daun yang terinfeksi.",
            "Bersihkan sisa tanaman.",
            "Hindari percikan air ke daun.",
            "Jaga jarak antar tanaman."
        ]
    },

    "spider_mites_two_spotted_spider_mite": {
        "name": "Spider Mites",
        "description": (
            "Serangan tungau yang dapat menyebabkan "
            "bintik-bintik kuning pada daun."
        ),
        "cause": "Serangan tungau Tetranychus urticae.",
        "treatment": [
            "Periksa bagian bawah daun.",
            "Pisahkan tanaman yang terserang berat.",
            "Kendalikan tungau dengan metode yang sesuai.",
            "Pantau populasi tungau secara berkala."
        ]
    },

    "target_spot": {
        "name": "Target Spot",
        "description": (
            "Penyakit bercak target yang ditandai "
            "dengan bercak cokelat pada daun."
        ),
        "cause": "Infeksi jamur Corynespora cassiicola.",
        "treatment": [
            "Buang daun yang terinfeksi.",
            "Jaga sirkulasi udara.",
            "Hindari kelembapan berlebih.",
            "Gunakan fungisida sesuai petunjuk."
        ]
    },

    "tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus",
        "description": (
            "Infeksi virus yang dapat menyebabkan "
            "pola mosaik pada permukaan daun."
        ),
        "cause": "Infeksi Tomato mosaic virus.",
        "treatment": [
            "Singkirkan tanaman yang terinfeksi.",
            "Bersihkan alat pertanian.",
            "Hindari kontak dengan tanaman sehat.",
            "Gunakan benih yang sehat."
        ]
    },

    "tomato_yellow_leaf_curl_virus": {
        "name": "Tomato Yellow Leaf Curl Virus",
        "description": (
            "Penyakit virus yang dapat menyebabkan "
            "daun menguning dan menggulung."
        ),
        "cause": "Infeksi Tomato yellow leaf curl virus.",
        "treatment": [
            "Kendalikan populasi kutu kebul.",
            "Singkirkan tanaman yang terinfeksi.",
            "Gunakan bibit yang sehat.",
            "Pantau penyebaran penyakit."
        ]
    }
}


# =====================================================
# 5. LOAD MOBILENETV2
# =====================================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "best_tomato_model.keras",
        compile=False
    )

    return model


# =====================================================
# 6. LOAD CLASS NAMES
# =====================================================

@st.cache_data
def load_class_names():

    with open(
        "class_names.json",
        "r",
        encoding="utf-8"
    ) as file:

        class_names = json.load(file)

    return class_names


# =====================================================
# 7. LOAD MOBILECLIP2 DAN FITUR TEKS
# =====================================================

@st.cache_resource
def load_clip_model():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, _, preprocess = open_clip.create_model_and_transforms(
        "MobileCLIP2-S0",
        pretrained="dfndr2b"
    )

    tokenizer = open_clip.get_tokenizer(
        "MobileCLIP2-S0"
    )

    model = model.to(device)
    model.eval()

    with torch.no_grad():

        positive_tokens = tokenizer(
            POSITIVE_PROMPTS
        ).to(device)

        negative_tokens = tokenizer(
            NEGATIVE_PROMPTS
        ).to(device)

        positive_features = model.encode_text(
            positive_tokens
        )

        negative_features = model.encode_text(
            negative_tokens
        )

        positive_features = (
            positive_features /
            positive_features.norm(
                dim=-1,
                keepdim=True
            )
        )

        negative_features = (
            negative_features /
            negative_features.norm(
                dim=-1,
                keepdim=True
            )
        )

    return (
        model,
        preprocess,
        device,
        positive_features,
        negative_features
    )


# =====================================================
# 8. VALIDASI DAUN TOMAT DENGAN MOBILECLIP2
# =====================================================

def validate_tomato_leaf(image):

    (
        model,
        preprocess,
        device,
        positive_features,
        negative_features
    ) = load_clip_model()

    image_tensor = preprocess(
        image.convert("RGB")
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        image_features = model.encode_image(
            image_tensor
        )

        image_features = (
            image_features /
            image_features.norm(
                dim=-1,
                keepdim=True
            )
        )

        positive_scores = (
            image_features @ positive_features.T
        )[0]

        negative_scores = (
            image_features @ negative_features.T
        )[0]

        # Rata-rata skor kelompok positif dan negatif
        positive_score = float(
            positive_scores.mean().item()
        )

        negative_score = float(
            negative_scores.mean().item()
        )

        # Skor tertinggi digunakan untuk diagnostik
        positive_index = int(
            positive_scores.argmax().item()
        )

        negative_index = int(
            negative_scores.argmax().item()
        )

        best_positive_prompt = (
            POSITIVE_PROMPTS[positive_index]
        )

        best_negative_prompt = (
            NEGATIVE_PROMPTS[negative_index]
        )

        margin = (
            positive_score - negative_score
        )

    is_tomato_leaf = (
        positive_score >= CLIP_MIN_SCORE
        and margin >= CLIP_MIN_MARGIN
    )

    return (
        is_tomato_leaf,
        positive_score,
        negative_score,
        margin,
        best_positive_prompt,
        best_negative_prompt
    )


# =====================================================
# 9. KLASIFIKASI MOBILENETV2
# =====================================================

def predict_disease(image, model, class_names):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    confidence = float(
        predictions[0][predicted_index]
    )

    predicted_class = class_names[
        predicted_index
    ]

    return (
        predicted_class,
        confidence,
        predictions[0]
    )


# =====================================================
# 10. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "page" not in st.session_state:
    st.session_state.page = "Beranda"


# =====================================================
# 11. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center;padding:20px 5px;">
            <div style="font-size:55px;">🍅</div>
            <h2 style="color:white;margin:0;">
                TomatoCare
            </h2>
            <p style="color:#cce5d3;">
                AI Plant Doctor
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    pages = [
        "Beranda",
        "Deteksi Penyakit",
        "Riwayat Deteksi",
        "Tentang"
    ]

    selected_page = st.radio(
        "MENU UTAMA",
        pages,
        index=pages.index(
            st.session_state.page
        )
    )

    st.session_state.page = selected_page

    st.markdown("---")

    st.caption("TomatoCare AI System")
    st.caption("MobileCLIP2 + MobileNetV2")


# =====================================================
# 12. BERANDA
# =====================================================

if st.session_state.page == "Beranda":

    st.markdown(
        """
        <div class="hero">
            <h1>🍅 TomatoCare</h1>
            <p>
                Sistem deteksi penyakit daun tomat
                berbasis Artificial Intelligence.
            </p>
            <p>
                Kenali kondisi daun tomat dengan
                bantuan MobileCLIP2 dan MobileNetV2.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-title">Selamat Datang!</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="subtitle">
            Asisten digital untuk membantu mengenali
            penyakit pada tanaman tomat.
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="info-card">
                <h3>🔍 Deteksi Penyakit</h3>
                <p>
                    Unggah foto daun tomat untuk
                    mendapatkan prediksi kondisi daun.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="info-card">
                <h3>🤖 Artificial Intelligence</h3>
                <p>
                    MobileCLIP2 memvalidasi jenis gambar,
                    sedangkan MobileNetV2 memprediksi kelas.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        """
        <div class="info-card">
            <h3>🌱 10 Kelas Klasifikasi</h3>
            <p>
                Sistem mendukung 10 kelas, termasuk
                daun sehat dan sembilan kategori
                penyakit atau gangguan tanaman tomat.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "Mulai Deteksi Sekarang",
        width="stretch"
    ):

        st.session_state.page = "Deteksi Penyakit"
        st.rerun()


# =====================================================
# 13. DETEKSI PENYAKIT
# =====================================================

elif st.session_state.page == "Deteksi Penyakit":

    st.markdown(
        '<div class="main-title">Deteksi Penyakit Daun</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="subtitle">
            Unggah foto daun tomat untuk memulai analisis.
        </div>
        """,
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar daun tomat",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:

            st.image(
                image,
                caption="Foto yang diunggah",
                width="stretch"
            )

        with col2:

            st.markdown(
                """
                <div class="info-card">
                    <h3>📷 Informasi Gambar</h3>
                    <p>
                        Pastikan daun terlihat jelas,
                        memiliki pencahayaan cukup,
                        dan tidak terlalu buram.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        if st.button(
            "🔍 Analisis Sekarang",
            width="stretch"
        ):

            try:

                # -------------------------------------
                # VALIDASI MOBILECLIP2
                # -------------------------------------

                with st.spinner(
                    "MobileCLIP2 sedang memvalidasi gambar..."
                ):

                    (
                        is_valid,
                        positive_score,
                        negative_score,
                        margin,
                        best_positive_prompt,
                        best_negative_prompt
                    ) = validate_tomato_leaf(image)

                st.markdown("### Hasil Validasi MobileCLIP2")

                st.write(
                    f"Skor positif: {positive_score:.4f}"
                )

                st.write(
                    f"Skor negatif: {negative_score:.4f}"
                )

                st.write(
                    f"Margin: {margin:.4f}"
                )

                st.caption(
                    f"Ambang positif: {CLIP_MIN_SCORE} | "
                    f"Ambang margin: {CLIP_MIN_MARGIN}"
                )

                with st.expander(
                    "Lihat Diagnostik MobileCLIP2"
                ):

                    st.write(
                        "**Deskripsi positif paling cocok:**"
                    )

                    st.write(
                        best_positive_prompt
                    )

                    st.write(
                        "**Deskripsi negatif paling cocok:**"
                    )

                    st.write(
                        best_negative_prompt
                    )

                if not is_valid:

                    st.error(
                        "❌ Gambar belum lolos validasi "
                        "MobileCLIP2. Silakan periksa "
                        "hasil diagnostik."
                    )

                    st.warning(
                        "Klasifikasi MobileNetV2 dibatalkan "
                        "karena validasi gambar belum berhasil."
                    )

                else:

                    st.success(
                        "✅ Gambar lolos validasi MobileCLIP2."
                    )

                    # ---------------------------------
                    # KLASIFIKASI MOBILENETV2
                    # ---------------------------------

                    with st.spinner(
                        "MobileNetV2 sedang menganalisis penyakit..."
                    ):

                        model = load_model()

                        class_names = load_class_names()

                        (
                            predicted_class,
                            confidence,
                            all_predictions
                        ) = predict_disease(
                            image,
                            model,
                            class_names
                        )

                    info = disease_info.get(
                        predicted_class,
                        {
                            "name": predicted_class,
                            "description": (
                                "Informasi penyakit belum tersedia."
                            ),
                            "cause": "Belum diketahui.",
                            "treatment": [
                                "Lakukan pemeriksaan lebih lanjut."
                            ]
                        }
                    )

                    st.markdown(
                        '<div class="result-card">',
                        unsafe_allow_html=True
                    )

                    st.subheader(
                        "🌿 Hasil Deteksi"
                    )

                    st.markdown(
                        f"### {info['name']}"
                    )

                    st.write(
                        info["description"]
                    )

                    st.metric(
                        "Tingkat Keyakinan Model",
                        f"{confidence * 100:.2f}%"
                    )

                    st.markdown(
                        "</div>",
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        "### 🔬 Informasi Penyakit"
                    )

                    st.write(
                        "**Penyebab:**",
                        info["cause"]
                    )

                    st.markdown(
                        "### 💡 Rekomendasi Penanganan"
                    )

                    for treatment in info["treatment"]:

                        st.markdown(
                            f"- {treatment}"
                        )

                    st.info(
                        "Hasil ini merupakan prediksi model AI "
                        "dan bukan diagnosis laboratorium. "
                        "Periksa kondisi tanaman secara langsung "
                        "sebelum melakukan tindakan pengendalian."
                    )

                    # ---------------------------------
                    # SIMPAN RIWAYAT
                    # ---------------------------------

                    st.session_state.history.insert(
                        0,
                        {
                            "date": datetime.now().strftime(
                                "%d-%m-%Y %H:%M:%S"
                            ),
                            "disease": info["name"],
                            "confidence": confidence * 100
                        }
                    )

            except Exception as error:

                st.error(
                    "Terjadi kesalahan saat proses analisis."
                )

                st.exception(error)


# =====================================================
# 14. RIWAYAT DETEKSI
# =====================================================

elif st.session_state.page == "Riwayat Deteksi":

    st.markdown(
        '<div class="main-title">Riwayat Deteksi</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="subtitle">
            Daftar hasil analisis selama sesi aplikasi ini.
        </div>
        """,
        unsafe_allow_html=True
    )

    if len(st.session_state.history) == 0:

        st.info(
            "Belum ada riwayat deteksi."
        )

    else:

        for index, item in enumerate(
            st.session_state.history,
            start=1
        ):

            with st.container(border=True):

                st.markdown(
                    f"**{index}. {item['disease']}**"
                )

                st.write(
                    f"Waktu: {item['date']}"
                )

                st.write(
                    f"Confidence: {item['confidence']:.2f}%"
                )

        if st.button(
            "Hapus Semua Riwayat",
            width="stretch"
        ):

            st.session_state.history = []

            st.success(
                "Riwayat berhasil dibersihkan."
            )

            st.rerun()


# =====================================================
# 15. TENTANG
# =====================================================

elif st.session_state.page == "Tentang":

    st.markdown(
        '<div class="main-title">Tentang TomatoCare</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="subtitle">
            Sistem pendeteksi penyakit daun tomat berbasis AI.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-card">
            <h3>🍅 TomatoCare</h3>
            <p>
                TomatoCare merupakan aplikasi berbasis
                Artificial Intelligence yang dirancang
                untuk membantu mengidentifikasi penyakit
                pada daun tanaman tomat melalui gambar.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Teknologi yang Digunakan")

    st.markdown("""
    - **Streamlit:** antarmuka aplikasi.
    - **MobileCLIP2:** validasi gambar daun tomat.
    - **MobileNetV2:** klasifikasi penyakit daun tomat.
    - **TensorFlow/Keras:** menjalankan model klasifikasi.
    - **PyTorch/OpenCLIP:** menjalankan MobileCLIP2.
    - **NumPy dan Pillow:** pemrosesan gambar.
    """)

    st.markdown("### Alur Sistem")

    st.markdown("""
    1. Pengguna mengunggah gambar.
    2. MobileCLIP2 memvalidasi gambar.
    3. Jika gambar lolos, MobileNetV2 melakukan klasifikasi.
    4. Aplikasi menampilkan hasil prediksi.
    5. Hasil prediksi disimpan dalam riwayat sesi.
    """)

    st.markdown("---")

    st.caption(
        "TomatoCare - AI Plant Doctor | UAS Project"
    )
