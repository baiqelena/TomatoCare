
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import torch
import open_clip

from PIL import Image
from datetime import datetime


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="TomatoCare - AI Plant Doctor",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# DESAIN CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #f5f9f6;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

.hero {
    background: linear-gradient(135deg, #14532d, #16a34a);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #dcfce7;
    font-size: 16px;
}

.section-title {
    color: #166534;
    font-size: 23px;
    font-weight: 750;
    margin-top: 15px;
}

.result-card {
    background: white;
    border: 1px solid #dcfce7;
    padding: 24px;
    border-radius: 18px;
    margin: 12px 0;
}

.small-note {
    color: #64748b;
    font-size: 13px;
}

div.stButton > button {
    background-color: #15803d;
    color: white;
    border-radius: 12px;
    border: none;
    min-height: 45px;
    font-weight: 700;
}

div.stButton > button:hover {
    background-color: #166534;
    color: white;
    border: none;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# INFORMASI PENYAKIT
# ==========================================

disease_info = {
    "bacterial_spot": {
        "name": "Bacterial Spot",
        "description": "Penyakit bercak bakteri yang menyebabkan munculnya bercak kecil gelap pada daun dan dapat memengaruhi pertumbuhan tanaman.",
        "tips": [
            "Gunakan benih dan bibit yang sehat.",
            "Hindari menyiram daun secara langsung.",
            "Buang bagian tanaman yang terinfeksi.",
            "Jaga kebersihan alat pertanian."
        ]
    },

    "early_blight": {
        "name": "Early Blight",
        "description": "Penyakit hawar awal yang ditandai bercak cokelat dengan pola lingkaran konsentris seperti target.",
        "tips": [
            "Pangkas daun yang terinfeksi.",
            "Hindari kelembapan berlebihan.",
            "Berikan jarak tanam yang cukup.",
            "Lakukan rotasi tanaman."
        ]
    },

    "healthy": {
        "name": "Healthy Leaf",
        "description": "Daun terdeteksi dalam kategori sehat berdasarkan prediksi model AI.",
        "tips": [
            "Pertahankan penyiraman yang teratur.",
            "Berikan nutrisi sesuai kebutuhan tanaman.",
            "Pastikan tanaman mendapat sinar matahari cukup.",
            "Periksa kondisi daun secara berkala."
        ]
    },

    "late_blight": {
        "name": "Late Blight",
        "description": "Penyakit hawar lanjut yang dapat menyebabkan bercak basah kecokelatan dan kerusakan jaringan daun.",
        "tips": [
            "Pisahkan tanaman yang menunjukkan gejala.",
            "Buang bagian tanaman yang terinfeksi.",
            "Kurangi kelembapan di sekitar tanaman.",
            "Konsultasikan penggunaan fungisida yang sesuai."
        ]
    },

    "leaf_mold": {
        "name": "Leaf Mold",
        "description": "Penyakit kapang daun yang sering berkembang pada kondisi lingkungan lembap.",
        "tips": [
            "Tingkatkan sirkulasi udara.",
            "Hindari penyiraman berlebihan.",
            "Buang daun yang terinfeksi.",
            "Jaga jarak antar tanaman."
        ]
    },

    "septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "description": "Penyakit bercak daun yang ditandai bintik-bintik kecil dengan bagian tengah berwarna terang.",
        "tips": [
            "Buang daun yang terinfeksi.",
            "Hindari menyiram dari atas tanaman.",
            "Bersihkan sisa tanaman.",
            "Lakukan rotasi tanaman."
        ]
    },

    "spider_mites_two_spotted_spider_mite": {
        "name": "Spider Mites",
        "description": "Serangan tungau laba-laba yang dapat menyebabkan bintik kekuningan dan kerusakan permukaan daun.",
        "tips": [
            "Periksa bagian bawah daun.",
            "Pisahkan tanaman yang terserang berat.",
            "Jaga kondisi tanaman agar tidak stres.",
            "Gunakan pengendalian tungau yang sesuai."
        ]
    },

    "target_spot": {
        "name": "Target Spot",
        "description": "Penyakit bercak target yang dapat menimbulkan bercak cokelat dengan pola melingkar pada daun.",
        "tips": [
            "Pangkas daun yang terinfeksi.",
            "Tingkatkan sirkulasi udara.",
            "Hindari kelembapan berlebihan.",
            "Jaga kebersihan area tanaman."
        ]
    },

    "tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus",
        "description": "Infeksi virus mosaik tomat yang dapat menyebabkan pola warna belang atau mosaik pada daun.",
        "tips": [
            "Cabut tanaman yang terkonfirmasi terinfeksi.",
            "Bersihkan tangan dan alat pertanian.",
            "Gunakan bibit yang sehat.",
            "Kendalikan gulma di sekitar tanaman."
        ]
    },

    "tomato_yellow_leaf_curl_virus": {
        "name": "Tomato Yellow Leaf Curl Virus",
        "description": "Penyakit virus yang dapat menyebabkan daun menguning, menggulung, dan pertumbuhan tanaman terhambat.",
        "tips": [
            "Pantau keberadaan kutu kebul.",
            "Gunakan bibit sehat.",
            "Kendalikan gulma inang.",
            "Pisahkan tanaman yang terinfeksi."
        ]
    }
}


# ==========================================
# LOAD MOBILENETV2
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "best_tomato_model.keras",
        compile=False
    )


@st.cache_data
def load_classes():
    with open("class_names.json", "r") as f:
        return json.load(f)


# ==========================================
# MOBILECLIP2 - VALIDASI GAMBAR
# ==========================================

CLIP_MIN_SCORE = 0.20
CLIP_MIN_MARGIN = 0.015


@st.cache_resource
def load_clip_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _, preprocess = open_clip.create_model_and_transforms(
        "MobileCLIP2-S0",
        pretrained="dfndr2b"
    )

    tokenizer = open_clip.get_tokenizer(
        "MobileCLIP2-S0"
    )

    model = model.to(device)
    model.eval()

    positive_prompts = [
        "a photo of a tomato leaf",
        "a close-up photo of a healthy tomato plant leaf",
        "a photo of a diseased tomato leaf",
        "a photo of tomato foliage showing leaf disease",
        "a single tomato leaf photographed outdoors"
    ]

    negative_prompts = [
        "a photo of a person",
        "a photo of an animal",
        "a photo of a vehicle",
        "a photo of a building",
        "a photo of food",
        "a photo of a flower",
        "a photo of grass",
        "a photo of a tree leaf",
        "a photo of a pepper plant leaf",
        "a photo of a potato plant leaf",
        "a photo of an object",
        "a photo of a landscape"
    ]

    with torch.no_grad():

        positive_tokens = tokenizer(
            positive_prompts
        ).to(device)

        negative_tokens = tokenizer(
            negative_prompts
        ).to(device)

        positive_features = model.encode_text(
            positive_tokens
        )

        negative_features = model.encode_text(
            negative_tokens
        )

        positive_features = positive_features / positive_features.norm(
            dim=-1,
            keepdim=True
        )

        negative_features = negative_features / negative_features.norm(
            dim=-1,
            keepdim=True
        )

    return (
        model,
        preprocess,
        device,
        positive_features,
        negative_features
    )


# ==========================================
# FUNGSI VALIDASI DAUN TOMAT
# ==========================================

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

        image_features = image_features / image_features.norm(
            dim=-1,
            keepdim=True
        )

        positive_scores = (
            image_features @ positive_features.T
        )[0]

        negative_scores = (
            image_features @ negative_features.T
        )[0]

        positive_score = float(
            positive_scores.max().item()
        )

        negative_score = float(
            negative_scores.max().item()
        )

        margin = positive_score - negative_score

    is_tomato_leaf = (
        positive_score >= CLIP_MIN_SCORE
        and margin >= CLIP_MIN_MARGIN
    )

    return (
        is_tomato_leaf,
        positive_score,
        negative_score,
        margin
    )


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "navigate_detection" not in st.session_state:
    st.session_state.navigate_detection = False


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🍅 TomatoCare")

    st.caption("AI Plant Disease Detection")

    page = st.radio(
        "Menu Navigasi",
        [
            "🏠 Beranda",
            "🔬 Deteksi Penyakit",
            "📋 Riwayat Deteksi",
            "ℹ️ Tentang"
        ]
    )

    st.divider()

    st.markdown("### 🌱 TomatoCare AI")

    st.caption(
        "Membantu mengenali penyakit daun tanaman tomat "
        "menggunakan kecerdasan buatan."
    )


# ==========================================
# BERANDA
# ==========================================

if page == "🏠 Beranda":

    st.markdown("""
    <div class="hero">
        <h1>🍅 TomatoCare</h1>
        <p>Smart Tomato Plant Disease Detection</p>
        <p>
        Kenali kondisi daun tomat dengan bantuan
        teknologi Artificial Intelligence.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Selamat Datang!</div>',
        unsafe_allow_html=True
    )

    st.write(
        "TomatoCare membantu pengguna mengenali "
        "kemungkinan penyakit daun tomat melalui "
        "analisis gambar menggunakan model AI."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🔬")
        st.markdown("**AI Detection**")
        st.caption("Analisis gambar daun tomat.")

    with col2:
        st.markdown("### 🌿")
        st.markdown("**Disease Information**")
        st.caption("Informasi dan penjelasan penyakit.")

    with col3:
        st.markdown("### 📊")
        st.markdown("**Detection History**")
        st.caption("Melihat riwayat hasil deteksi.")

    st.divider()

    st.markdown("### 🚀 Mulai Deteksi")

    st.write(
        "Unggah gambar daun tomat untuk memulai analisis."
    )

    if st.button(
        "Mulai Deteksi Sekarang",
        width="stretch"
    ):
        st.session_state.navigate_detection = True
        st.rerun()


# ==========================================
# DETEKSI PENYAKIT
# ==========================================

elif page == "🔬 Deteksi Penyakit" or st.session_state.get(
    "navigate_detection", False
):

    st.session_state.navigate_detection = False

    st.markdown(
        '<div class="section-title">'
        '🔬 Deteksi Penyakit Daun Tomat'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Unggah foto daun tomat dengan pencahayaan "
        "yang baik agar hasil analisis lebih optimal."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar daun tomat",
        type=["jpg", "jpeg", "png"],
        key="tomato_uploader"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

        except Exception:
            st.error("File gambar tidak dapat dibaca.")
            st.stop()

        st.image(
            image,
            caption="Gambar yang diunggah",
            width="stretch"
        )

        if st.button(
            "🔍 Analisis Sekarang",
            width="stretch"
        ):

            try:

                # ----------------------------------
                # TAHAP 1: VALIDASI MOBILECLIP2
                # ----------------------------------

                with st.spinner(
                    "MobileCLIP2 sedang memvalidasi gambar..."
                ):

                    (
                        is_valid,
                        positive_score,
                        negative_score,
                        margin
                    ) = validate_tomato_leaf(image)

                if not is_valid:

                    st.error(
                        "❌ Gambar tidak terdeteksi sebagai "
                        "daun tomat. Silakan unggah foto "
                        "daun tanaman tomat yang jelas."
                    )

                   st.caption(
                        f"Skor positif: {positive_score:.4f} | "
                        f"Skor negatif: {negative_score:.4f} | "
                        f"Margin: {margin:.4f}"
                    )
                    
                    st.caption(
                        f"Ambang positif: {CLIP_MIN_SCORE} | "
                        f"Ambang margin: {CLIP_MIN_MARGIN}"
                    )

                    st.info(
                        "Proses klasifikasi penyakit dibatalkan "
                        "karena validasi gambar tidak berhasil."
                    )

                else:

                    st.success(
                        "✅ Gambar lolos validasi MobileCLIP2."
                    )

                    # ----------------------------------
                    # TAHAP 2: KLASIFIKASI MOBILENETV2
                    # ----------------------------------

                    with st.spinner(
                        "MobileNetV2 sedang mendeteksi penyakit..."
                    ):

                        model = load_model()

                        class_names = load_classes()

                        resized_image = image.resize(
                            (224, 224)
                        )

                        image_array = np.array(
                            resized_image,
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

                        probabilities = predictions[0]

                        predicted_index = int(
                            np.argmax(probabilities)
                        )

                        predicted_class = class_names[
                            predicted_index
                        ]

                        confidence = float(
                            probabilities[predicted_index]
                        ) * 100

                    # ----------------------------------
                    # TAHAP 3: INFORMASI HASIL
                    # ----------------------------------

                    info = disease_info.get(
                        predicted_class,
                        {
                            "name": predicted_class,
                            "description": "Informasi belum tersedia.",
                            "tips": []
                        }
                    )

                    result = {
                        "class": predicted_class,
                        "name": info["name"],
                        "confidence": confidence,
                        "date": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        )
                    }

                    st.session_state.last_result = result

                    st.session_state.history.insert(
                        0,
                        result.copy()
                    )

                    # ----------------------------------
                    # TAMPILKAN HASIL
                    # ----------------------------------

                    st.divider()

                    st.markdown("## 📊 Hasil Analisis")

                    if predicted_class == "healthy":

                        st.success(
                            "🌿 Daun terdeteksi dalam kategori sehat."
                        )

                    else:

                        st.warning(
                            "⚠️ Model mendeteksi kemungkinan penyakit."
                        )

                    st.markdown(
                        f"### {info['name']}"
                    )

                    st.metric(
                        "Tingkat Kepercayaan Model",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        min(
                            max(confidence / 100, 0.0),
                            1.0
                        )
                    )

                    st.markdown("### 📝 Penjelasan")

                    st.write(
                        info["description"]
                    )

                    st.markdown("### 💡 Tips Penanganan")

                    for tip in info["tips"]:
                        st.markdown(f"- {tip}")

                    st.caption(
                        "Hasil merupakan prediksi model AI, "
                        "bukan diagnosis profesional. "
                        "Periksa kondisi tanaman secara langsung "
                        "sebelum mengambil tindakan."
                    )

            except Exception as e:

                st.error(
                    "Terjadi kesalahan saat melakukan deteksi."
                )

                st.exception(e)


# ==========================================
# RIWAYAT DETEKSI
# ==========================================

elif page == "📋 Riwayat Deteksi":

    st.markdown(
        '<div class="section-title">'
        '📋 Riwayat Deteksi'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Daftar hasil analisis selama sesi aplikasi."
    )

    if st.session_state.history:

        if st.button("🗑️ Hapus Riwayat"):

            st.session_state.history = []

            st.rerun()

        for i, item in enumerate(
            st.session_state.history,
            start=1
        ):

            with st.expander(
                f"{i}. {item['name']} — {item['date']}"
            ):

                st.write(
                    f"**Kategori:** {item['class']}"
                )

                st.write(
                    f"**Kepercayaan:** "
                    f"{item['confidence']:.2f}%"
                )

    else:

        st.info(
            "Belum ada riwayat deteksi. "
            "Silakan lakukan analisis terlebih dahulu."
        )


# ==========================================
# TENTANG APLIKASI
# ==========================================

elif page == "ℹ️ Tentang":

    st.markdown(
        '<div class="section-title">'
        'ℹ️ Tentang TomatoCare'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("""
    **TomatoCare** merupakan aplikasi berbasis
    Artificial Intelligence untuk membantu mengenali
    penyakit pada daun tanaman tomat.

    Aplikasi ini menggunakan dua model AI:

    - MobileCLIP2 untuk validasi gambar daun tomat.
    - MobileNetV2 untuk klasifikasi 10 kategori kondisi daun.

    ### Fitur Utama

    - Validasi gambar sebelum klasifikasi.
    - Deteksi penyakit daun tomat.
    - Klasifikasi 10 kategori kondisi daun.
    - Informasi penjelasan penyakit.
    - Tips penanganan awal.
    - Riwayat hasil deteksi.

    ### Teknologi

    - Python
    - Streamlit
    - TensorFlow
    - Keras
    - PyTorch
    - OpenCLIP
    - MobileCLIP2
    - MobileNetV2
    - NumPy
    - Pillow

    ### Kategori Klasifikasi

    1. Bacterial Spot
    2. Early Blight
    3. Healthy
    4. Late Blight
    5. Leaf Mold
    6. Septoria Leaf Spot
    7. Spider Mites
    8. Target Spot
    9. Tomato Mosaic Virus
    10. Tomato Yellow Leaf Curl Virus
    """)

    st.divider()

    st.caption(
        "TomatoCare | AI-Based Tomato Leaf Disease Detection | UAS Project"
    )
