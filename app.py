
import streamlit as st
import tensorflow as tf
import numpy as np
import torch
import torch.nn.functional as F
import open_clip
import json

from PIL import Image, UnidentifiedImageError
from datetime import datetime


# ==================================================
# 1. KONFIGURASI APLIKASI
# ==================================================

st.set_page_config(
    page_title="TomatoCare - AI Plant Doctor",
    page_icon="🍅",
    layout="wide"
)

IMAGE_SIZE = (224, 224)

CONFIDENCE_THRESHOLD = 80.0

CLIP_MIN_SCORE = 0.20
CLIP_MIN_MARGIN = 0.015

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==================================================
# 2. DESAIN MODERN
# ==================================================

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
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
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
    font-size: 24px;
    font-weight: 750;
    margin: 20px 0 12px 0;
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
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. NAMA DAN INFORMASI PENYAKIT
# ==================================================

disease_info = {
    "bacterial_spot": {
        "name": "Bacterial Spot",
        "description": (
            "Penyakit bercak bakteri yang dapat "
            "menyebabkan bercak kecil gelap pada daun."
        ),
        "tips": [
            "Gunakan benih dan bibit yang sehat.",
            "Hindari penyiraman langsung pada daun.",
            "Buang bagian tanaman yang terinfeksi.",
            "Bersihkan alat pertanian secara teratur."
        ]
    },

    "early_blight": {
        "name": "Early Blight",
        "description": (
            "Hawar awal yang ditandai bercak cokelat "
            "dengan pola lingkaran konsentris."
        ),
        "tips": [
            "Pangkas daun yang terinfeksi.",
            "Hindari kelembapan berlebihan.",
            "Berikan jarak tanam yang cukup.",
            "Lakukan rotasi tanaman."
        ]
    },

    "healthy": {
        "name": "Daun Tomat Sehat",
        "description": (
            "Model mengklasifikasikan gambar ke dalam "
            "kategori daun tomat sehat."
        ),
        "tips": [
            "Pertahankan penyiraman secara teratur.",
            "Berikan nutrisi sesuai kebutuhan tanaman.",
            "Pastikan tanaman mendapat cahaya cukup.",
            "Periksa kondisi daun secara berkala."
        ]
    },

    "late_blight": {
        "name": "Late Blight",
        "description": (
            "Hawar lanjut yang dapat menyebabkan "
            "kerusakan jaringan daun dan bercak kecokelatan."
        ),
        "tips": [
            "Periksa dan pisahkan tanaman bergejala.",
            "Buang bagian tanaman yang terinfeksi.",
            "Kurangi kelembapan di sekitar tanaman.",
            "Konsultasikan pengendalian yang sesuai."
        ]
    },

    "leaf_mold": {
        "name": "Leaf Mold",
        "description": (
            "Kapang daun yang umumnya berkembang "
            "pada kondisi lingkungan lembap."
        ),
        "tips": [
            "Tingkatkan sirkulasi udara.",
            "Hindari penyiraman berlebihan.",
            "Buang daun yang terinfeksi.",
            "Jaga jarak antar tanaman."
        ]
    },

    "septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "description": (
            "Penyakit bercak daun yang dapat ditandai "
            "bintik kecil dengan bagian tengah lebih terang."
        ),
        "tips": [
            "Buang daun yang terinfeksi.",
            "Hindari penyiraman dari atas tanaman.",
            "Bersihkan sisa tanaman.",
            "Lakukan rotasi tanaman."
        ]
    },

    "spider_mites_two_spotted_spider_mite": {
        "name": "Spider Mites",
        "description": (
            "Serangan tungau yang dapat menyebabkan "
            "bintik kekuningan pada permukaan daun."
        ),
        "tips": [
            "Periksa bagian bawah daun.",
            "Pantau perkembangan serangan tungau.",
            "Jaga tanaman agar tidak mengalami stres.",
            "Gunakan pengendalian tungau yang sesuai."
        ]
    },

    "target_spot": {
        "name": "Target Spot",
        "description": (
            "Penyakit bercak target yang dapat "
            "menimbulkan bercak cokelat melingkar."
        ),
        "tips": [
            "Pangkas daun yang terinfeksi.",
            "Tingkatkan sirkulasi udara.",
            "Hindari kelembapan berlebihan.",
            "Jaga kebersihan area tanaman."
        ]
    },

    "tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus",
        "description": (
            "Penyakit virus mosaik yang dapat menyebabkan "
            "pola warna belang pada daun."
        ),
        "tips": [
            "Pisahkan tanaman yang diduga terinfeksi.",
            "Bersihkan tangan dan alat pertanian.",
            "Gunakan bibit yang sehat.",
            "Kendalikan gulma di sekitar tanaman."
        ]
    },

    "tomato_yellow_leaf_curl_virus": {
        "name": "Tomato Yellow Leaf Curl Virus",
        "description": (
            "Penyakit virus yang dapat menyebabkan "
            "daun menguning, menggulung, dan pertumbuhan "
            "tanaman terhambat."
        ),
        "tips": [
            "Pantau keberadaan kutu kebul.",
            "Gunakan bibit yang sehat.",
            "Kendalikan gulma inang.",
            "Pisahkan tanaman yang diduga terinfeksi."
        ]
    }
}


# ==================================================
# 4. DESKRIPSI VALIDASI MOBILECLIP2
# ==================================================

positive_prompts = [
    "a clear photograph of a tomato plant leaf",
    "a close-up photograph of a healthy tomato leaf",
    "a close-up photograph of a diseased tomato leaf",
    "a photograph showing tomato leaves on a tomato plant",
    "a photograph of a tomato leaf with disease symptoms"
]

negative_prompts = [
    "a photograph of a human person",
    "a photograph of an animal",
    "a photograph of a dog or cat",
    "a photograph of a car or vehicle",
    "a photograph of a building",
    "a photograph of food",
    "a photograph of a flower",
    "a photograph of grass",
    "a photograph of a landscape",
    "a photograph of a non-tomato plant leaf",
    "a photograph of a tree leaf",
    "a photograph of an object"
]


# ==================================================
# 5. MEMUAT MODEL KERAS
# ==================================================

@st.cache_resource(show_spinner="Memuat model MobileNetV2...")
def load_cnn_model():

    return tf.keras.models.load_model(
        "best_tomato_model.keras",
        compile=False
    )


# ==================================================
# 6. MEMUAT NAMA KELAS
# ==================================================

@st.cache_data
def load_class_names():

    with open(
        "class_names.json",
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ==================================================
# 7. MEMUAT MODEL MOBILECLIP2
# ==================================================

@st.cache_resource(show_spinner="Memuat model MobileCLIP2-S0...")
def load_clip_model():

    clip_model, _, clip_preprocess = (
        open_clip.create_model_and_transforms(
            "MobileCLIP2-S0",
            pretrained="dfndr2b"
        )
    )

    tokenizer = open_clip.get_tokenizer(
        "MobileCLIP2-S0"
    )

    clip_model = clip_model.to(DEVICE)
    clip_model.eval()

    with torch.inference_mode():

        positive_tokens = tokenizer(
            positive_prompts
        ).to(DEVICE)

        negative_tokens = tokenizer(
            negative_prompts
        ).to(DEVICE)

        positive_features = clip_model.encode_text(
            positive_tokens
        )

        negative_features = clip_model.encode_text(
            negative_tokens
        )

        positive_features = F.normalize(
            positive_features.float(),
            dim=-1
        )

        negative_features = F.normalize(
            negative_features.float(),
            dim=-1
        )

        positive_prototype = F.normalize(
            positive_features.mean(
                dim=0,
                keepdim=True
            ),
            dim=-1
        )

        negative_prototype = F.normalize(
            negative_features.mean(
                dim=0,
                keepdim=True
            ),
            dim=-1
        )

    return (
        clip_model,
        clip_preprocess,
        positive_prototype,
        negative_prototype
    )


# ==================================================
# 8. VALIDASI GAMBAR DENGAN MOBILECLIP2
# ==================================================

def validate_tomato_leaf(image):

    (
        clip_model,
        clip_preprocess,
        positive_prototype,
        negative_prototype
    ) = load_clip_model()

    clip_image = clip_preprocess(
        image
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        image_features = clip_model.encode_image(
            clip_image
        )

        image_features = F.normalize(
            image_features.float(),
            dim=-1
        )

        positive_score = (
            image_features @ positive_prototype.T
        ).item()

        negative_score = (
            image_features @ negative_prototype.T
        ).item()

        margin = positive_score - negative_score

    is_tomato = (
        positive_score >= CLIP_MIN_SCORE
        and margin >= CLIP_MIN_MARGIN
    )

    return (
        is_tomato,
        positive_score,
        negative_score,
        margin
    )


# ==================================================
# 9. PREPROCESSING MOBILENETV2
# ==================================================

def preprocess_image(image):

    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==================================================
# 10. PREDIKSI MOBILENETV2
# ==================================================

def predict_disease(image):

    model = load_cnn_model()
    class_names = load_class_names()

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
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

    return predicted_class, confidence


# ==================================================
# 11. SESSION STATE
# ==================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ==================================================
# 12. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 🍅 TomatoCare")

    st.caption("AI Plant Disease Detection")

    page = st.radio(
        "Navigasi",
        [
            "🏠 Beranda",
            "🔬 Deteksi Penyakit",
            "📋 Riwayat Deteksi",
            "ℹ️ Tentang"
        ]
    )

    st.divider()

    st.caption("Teknologi AI")
    st.write("• MobileNetV2")
    st.write("• MobileCLIP2-S0")
    st.write("• TensorFlow & PyTorch")


# ==================================================
# 13. BERANDA
# ==================================================

if page == "🏠 Beranda":

    st.markdown("""
    <div class="hero">
        <h1>🍅 TomatoCare</h1>
        <p><b>Smart Tomato Plant Disease Detection</b></p>
        <p>
        Kenali kemungkinan penyakit daun tomat
        menggunakan teknologi Artificial Intelligence.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Selamat Datang!</div>',
        unsafe_allow_html=True
    )

    st.write(
        "TomatoCare merupakan aplikasi pendeteksi "
        "kemungkinan penyakit daun tomat melalui "
        "analisis gambar menggunakan dua model AI."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🔍")
        st.markdown("**Validasi Gambar**")
        st.caption(
            "MobileCLIP2 memeriksa apakah gambar "
            "menyerupai daun tomat."
        )

    with col2:
        st.markdown("### 🧠")
        st.markdown("**Klasifikasi Penyakit**")
        st.caption(
            "MobileNetV2 mengklasifikasikan "
            "gambar ke dalam 10 kelas."
        )

    with col3:
        st.markdown("### 📊")
        st.markdown("**Riwayat Deteksi**")
        st.caption(
            "Lihat kembali hasil analisis sebelumnya."
        )

    st.divider()

    st.markdown("### 🌱 Mulai Pemeriksaan")

    st.write(
        "Pilih menu Deteksi Penyakit untuk "
        "mengunggah foto daun tomat."
    )

    st.info(
        "Gunakan foto daun yang jelas, tidak buram, "
        "dan memiliki pencahayaan yang cukup."
    )


# ==================================================
# 14. DETEKSI PENYAKIT
# ==================================================

elif page == "🔬 Deteksi Penyakit":

    st.markdown(
        '<div class="section-title">🔬 Deteksi Penyakit Daun Tomat</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Unggah foto daun tomat untuk menjalankan "
        "validasi MobileCLIP2 dan klasifikasi MobileNetV2."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar daun tomat",
        type=["jpg", "jpeg", "png"],
        key="tomato_uploader"
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                image,
                caption="Foto yang diunggah",
                width="stretch"
            )

            if st.button(
                "🔍 Mulai Analisis",
                width="stretch"
            ):

                with st.spinner(
                    "Memeriksa gambar dengan MobileCLIP2..."
                ):

                    (
                        is_tomato,
                        positive_score,
                        negative_score,
                        margin
                    ) = validate_tomato_leaf(image)

                if not is_tomato:

                    st.error(
                        "Gambar tidak lolos validasi "
                        "sebagai daun tomat."
                    )

                    st.warning(
                        "Silakan unggah foto daun tomat "
                        "yang lebih jelas."
                    )

                    st.write(
                        f"Skor daun tomat: {positive_score:.4f}"
                    )

                    st.write(
                        f"Skor bukan daun tomat: {negative_score:.4f}"
                    )

                    st.write(
                        f"Margin: {margin:.4f}"
                    )

                else:

                    st.success(
                        "Gambar lolos validasi MobileCLIP2."
                    )

                    with st.spinner(
                        "MobileNetV2 sedang mengklasifikasikan gambar..."
                    ):

                        (
                            predicted_class,
                            confidence
                        ) = predict_disease(image)

                    st.divider()

                    st.markdown("## 📊 Hasil Analisis")

                    if confidence < CONFIDENCE_THRESHOLD:

                        st.warning(
                            "Gambar belum dapat diklasifikasikan "
                            "dengan tingkat keyakinan yang cukup."
                        )

                        st.metric(
                            "Confidence MobileNetV2",
                            f"{confidence:.2f}%"
                        )

                        st.info(
                            "Silakan gunakan foto daun tomat "
                            "yang lebih jelas."
                        )

                    else:

                        info = disease_info.get(
                            predicted_class,
                            {
                                "name": predicted_class.replace(
                                    "_", " "
                                ).title(),
                                "description": (
                                    "Informasi belum tersedia."
                                ),
                                "tips": []
                            }
                        )

                        result = {
                            "class": predicted_class,
                            "name": info["name"],
                            "confidence": confidence,
                            "date": datetime.now().strftime(
                                "%d-%m-%Y %H:%M:%S"
                            ),
                            "clip_score": positive_score,
                            "clip_negative": negative_score,
                            "clip_margin": margin
                        }

                        st.session_state.last_result = result

                        st.session_state.history.insert(
                            0,
                            result.copy()
                        )

                        if predicted_class == "healthy":

                            st.success(
                                "🌿 Model mengklasifikasikan "
                                "daun ke kategori sehat."
                            )

                        else:

                            st.warning(
                                "⚠️ Model mendeteksi kemungkinan "
                                "penyakit pada daun tomat."
                            )

                        st.markdown(
                            f"### {info['name']}"
                        )

                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric(
                                "Confidence MobileNetV2",
                                f"{confidence:.2f}%"
                            )

                        with col2:
                            st.metric(
                                "Skor Validasi MobileCLIP2",
                                f"{positive_score:.4f}"
                            )

                        st.progress(
                            min(
                                max(confidence / 100, 0.0),
                                1.0
                            )
                        )

                        st.markdown("### 📝 Penjelasan")
                        st.write(info["description"])

                        st.markdown("### 💡 Tips Penanganan")

                        for tip in info["tips"]:
                            st.markdown(f"- {tip}")

                        with st.expander(
                            "Detail pemeriksaan MobileCLIP2"
                        ):

                            st.write(
                                f"Skor positif: {positive_score:.4f}"
                            )

                            st.write(
                                f"Skor negatif: {negative_score:.4f}"
                            )

                            st.write(
                                f"Margin: {margin:.4f}"
                            )

                            st.write(
                                f"Ambang confidence: "
                                f"{CONFIDENCE_THRESHOLD:.2f}%"
                            )

                        st.caption(
                            "Hasil ini merupakan prediksi model AI, "
                            "bukan diagnosis profesional. "
                            "Ambang confidence tidak menjamin "
                            "akurasi klinis atau pertanian."
                        )

        except UnidentifiedImageError:

            st.error(
                "File yang diunggah bukan gambar yang valid."
            )

        except Exception as e:

            st.error(
                "Terjadi kesalahan saat memproses gambar."
            )

            st.exception(e)


# ==================================================
# 15. RIWAYAT DETEKSI
# ==================================================

elif page == "📋 Riwayat Deteksi":

    st.markdown(
        '<div class="section-title">📋 Riwayat Deteksi</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Daftar hasil analisis selama sesi aplikasi berlangsung."
    )

    if st.session_state.history:

        if st.button("🗑️ Hapus Semua Riwayat"):

            st.session_state.history = []
            st.session_state.last_result = None

            st.rerun()

        st.metric(
            "Jumlah Pemeriksaan",
            len(st.session_state.history)
        )

        for index, item in enumerate(
            st.session_state.history,
            start=1
        ):

            with st.expander(
                f"{index}. {item['name']} | {item['date']}"
            ):

                st.write(
                    f"**Kelas:** {item['class']}"
                )

                st.write(
                    f"**Confidence:** "
                    f"{item['confidence']:.2f}%"
                )

                st.write(
                    f"**Skor MobileCLIP2:** "
                    f"{item['clip_score']:.4f}"
                )

    else:

        st.info(
            "Belum ada riwayat deteksi. "
            "Silakan lakukan pemeriksaan terlebih dahulu."
        )


# ==================================================
# 16. TENTANG TOMATOCARE
# ==================================================

elif page == "ℹ️ Tentang":

    st.markdown(
        '<div class="section-title">ℹ️ Tentang TomatoCare</div>',
        unsafe_allow_html=True
    )

    st.write("""
    TomatoCare adalah aplikasi berbasis kecerdasan buatan
    untuk membantu mengenali kemungkinan penyakit
    pada daun tanaman tomat melalui analisis gambar.
    """)

    st.markdown("### Teknologi yang Digunakan")

    st.markdown("""
    - **MobileCLIP2-S0:** validasi gambar daun tomat.
    - **MobileNetV2:** klasifikasi 10 kategori daun tomat.
    - **TensorFlow dan Keras:** menjalankan model CNN.
    - **PyTorch dan OpenCLIP:** menjalankan model validasi.
    - **Streamlit:** antarmuka aplikasi.
    """)

    st.markdown("### Kategori Klasifikasi")

    for class_name in load_class_names():

        info = disease_info.get(class_name, {})

        st.markdown(
            f"- {info.get('name', class_name)}"
        )

    st.divider()

    st.caption(
        "TomatoCare | AI-Based Tomato Leaf Disease Detection | UAS Project"
    )
