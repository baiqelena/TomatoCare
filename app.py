
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import torch
import open_clip

from PIL import Image
from datetime import datetime


# =====================================================
# KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="TomatoCare - AI Plant Doctor",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# KONFIGURASI MODEL
# =====================================================

MODEL_PATH = "best_tomato_model.keras"
CLASS_PATH = "class_names.json"

# Ambang awal MobileCLIP2
CLIP_MIN_SCORE = 0.20
CLIP_MIN_MARGIN = 0.005

# Ambang kepercayaan MobileNetV2
CONFIDENCE_THRESHOLD = 80.0


# =====================================================
# PROMPT MOBILECLIP2
# =====================================================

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

# Hanya objek umum dan jenis tanaman lain.
# Prompt cabai dipisahkan agar dapat dibandingkan secara khusus.
NEGATIVE_PROMPTS = [
    "a photograph of a person",
    "a photograph of an animal",
    "a photograph of a vehicle",
    "a photograph of a building",
    "a photograph of food",
    "a photograph of a flower",
    "a photograph of grass",
    "a photograph of a landscape",
    "a photograph of a tree leaf",
    "a photograph of an artificial plastic leaf",
    "a photograph of a non-plant object"
]

CHILI_PROMPTS = [
    "a close up photograph of a chili pepper plant leaf",
    "a photograph of a green chili plant leaf",
    "a photograph of Capsicum annuum leaves",
    "a photograph of chili pepper foliage",
    "a photograph of a pepper plant with green leaves"
]


# =====================================================
# INFORMASI PENYAKIT
# =====================================================

disease_info = {
    "bacterial_spot": {
        "name": "Bacterial Spot",
        "description": (
            "Penyakit bercak bakteri yang menyebabkan munculnya "
            "bercak kecil berwarna cokelat atau hitam pada daun."
        ),
        "symptoms": [
            "Bercak kecil berwarna cokelat atau hitam.",
            "Bagian sekitar bercak dapat menguning.",
            "Daun dapat mengering dan gugur."
        ],
        "treatment": [
            "Buang daun yang terinfeksi parah.",
            "Hindari penyiraman langsung pada daun.",
            "Jaga kebersihan area tanaman.",
            "Gunakan bakterisida sesuai petunjuk dan rekomendasi setempat."
        ]
    },

    "early_blight": {
        "name": "Early Blight",
        "description": (
            "Penyakit hawar awal yang umumnya ditandai bercak "
            "cokelat dengan pola lingkaran menyerupai target."
        ),
        "symptoms": [
            "Bercak cokelat pada daun.",
            "Pola lingkaran konsentris pada bercak.",
            "Daun bagian bawah sering menunjukkan gejala lebih dahulu."
        ],
        "treatment": [
            "Pangkas daun yang terinfeksi.",
            "Hindari kelembapan berlebihan.",
            "Berikan jarak tanam yang cukup.",
            "Gunakan fungisida sesuai rekomendasi."
        ]
    },

    "healthy": {
        "name": "Healthy",
        "description": (
            "Daun tomat terdeteksi dalam kondisi sehat berdasarkan "
            "hasil prediksi model."
        ),
        "symptoms": [
            "Warna daun relatif hijau.",
            "Tidak terlihat bercak penyakit yang dominan.",
            "Tidak terlihat kerusakan berat pada daun."
        ],
        "treatment": [
            "Pertahankan penyiraman secara teratur.",
            "Pastikan tanaman memperoleh sinar matahari cukup.",
            "Berikan nutrisi sesuai kebutuhan tanaman.",
            "Periksa kondisi daun secara berkala."
        ]
    },

    "late_blight": {
        "name": "Late Blight",
        "description": (
            "Penyakit hawar daun yang dapat menyebabkan bercak "
            "basah berwarna cokelat hingga kehitaman dan kerusakan cepat."
        ),
        "symptoms": [
            "Bercak cokelat atau kehitaman.",
            "Bercak dapat terlihat seperti area basah.",
            "Kerusakan daun dapat berkembang dengan cepat."
        ],
        "treatment": [
            "Pisahkan tanaman yang menunjukkan gejala berat.",
            "Buang bagian tanaman yang terinfeksi.",
            "Hindari kelembapan tinggi pada daun.",
            "Gunakan fungisida sesuai rekomendasi."
        ]
    },

    "leaf_mold": {
        "name": "Leaf Mold",
        "description": (
            "Penyakit jamur yang umumnya berkembang pada kondisi "
            "lembap dan menyebabkan perubahan warna daun."
        ),
        "symptoms": [
            "Bercak kekuningan pada permukaan atas daun.",
            "Lapisan seperti beludru dapat terlihat di bawah daun.",
            "Daun dapat menggulung dan mengering."
        ],
        "treatment": [
            "Tingkatkan sirkulasi udara.",
            "Kurangi kelembapan berlebihan.",
            "Buang daun yang terinfeksi.",
            "Hindari penyiraman langsung pada daun."
        ]
    },

    "septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "description": (
            "Penyakit bercak daun Septoria yang ditandai bercak "
            "kecil dengan bagian tengah berwarna terang."
        ),
        "symptoms": [
            "Bercak kecil berbentuk bulat.",
            "Bagian tengah bercak berwarna abu-abu atau terang.",
            "Bercak memiliki tepi berwarna lebih gelap."
        ],
        "treatment": [
            "Buang daun yang terinfeksi.",
            "Bersihkan sisa tanaman di sekitar tanaman tomat.",
            "Hindari percikan air ke daun.",
            "Gunakan fungisida sesuai petunjuk."
        ]
    },

    "spider_mites_two_spotted_spider_mite": {
        "name": "Spider Mites",
        "description": (
            "Serangan tungau laba-laba yang dapat merusak jaringan "
            "daun dan menyebabkan perubahan warna."
        ),
        "symptoms": [
            "Bintik-bintik kecil kekuningan pada daun.",
            "Daun tampak kusam atau berbintik.",
            "Jaring halus dapat terlihat pada bagian bawah daun."
        ],
        "treatment": [
            "Periksa bagian bawah daun.",
            "Buang bagian yang terserang berat.",
            "Jaga kondisi tanaman agar tidak mengalami kekeringan.",
            "Gunakan pengendalian tungau yang sesuai."
        ]
    },

    "target_spot": {
        "name": "Target Spot",
        "description": (
            "Penyakit bercak target yang menimbulkan bercak "
            "cokelat dengan pola melingkar pada daun."
        ),
        "symptoms": [
            "Bercak cokelat pada permukaan daun.",
            "Pola lingkaran pada bagian bercak.",
            "Daun dapat menguning dan mengering."
        ],
        "treatment": [
            "Buang daun yang terinfeksi.",
            "Jaga sirkulasi udara tanaman.",
            "Hindari kondisi daun terlalu lembap.",
            "Gunakan fungisida sesuai rekomendasi."
        ]
    },

    "tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus",
        "description": (
            "Infeksi virus mosaik tomat yang dapat menyebabkan "
            "pola warna tidak merata pada daun."
        ),
        "symptoms": [
            "Pola hijau muda dan hijau tua seperti mosaik.",
            "Daun dapat mengalami perubahan bentuk.",
            "Pertumbuhan tanaman dapat terganggu."
        ],
        "treatment": [
            "Pisahkan tanaman yang diduga terinfeksi.",
            "Bersihkan alat berkebun sebelum digunakan kembali.",
            "Hindari memindahkan getah tanaman ke tanaman sehat.",
            "Kendalikan sumber infeksi dan tanaman inang."
        ]
    },

    "tomato_yellow_leaf_curl_virus": {
        "name": "Tomato Yellow Leaf Curl Virus",
        "description": (
            "Penyakit virus keriting daun kuning yang dapat "
            "menyebabkan daun menguning dan menggulung."
        ),
        "symptoms": [
            "Daun menguning.",
            "Daun menggulung ke atas.",
            "Ukuran daun dapat menjadi lebih kecil.",
            "Pertumbuhan tanaman menjadi terhambat."
        ],
        "treatment": [
            "Kendalikan populasi kutu kebul.",
            "Pisahkan tanaman yang terinfeksi.",
            "Bersihkan gulma yang menjadi inang virus.",
            "Gunakan bibit sehat dan lakukan pemantauan rutin."
        ]
    }
}


# =====================================================
# LOAD MODEL MOBILENETV2
# =====================================================

@st.cache_resource
def load_cnn_model():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(CLASS_PATH, "r") as file:
        class_names = json.load(file)

    return model, class_names


# =====================================================
# LOAD MODEL MOBILECLIP2
# =====================================================

@st.cache_resource
def load_clip_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _, preprocess = open_clip.create_model_and_transforms(
        "MobileCLIP2-S0",
        pretrained="dfndr2b"
    )

    tokenizer = open_clip.get_tokenizer("MobileCLIP2-S0")

    model = model.to(device)
    model.eval()

    # Encode prompt positif
    positive_tokens = tokenizer(
        POSITIVE_PROMPTS
    ).to(device)

    # Encode prompt negatif umum
    negative_tokens = tokenizer(
        NEGATIVE_PROMPTS
    ).to(device)

    # Encode prompt khusus cabai
    chili_tokens = tokenizer(
        CHILI_PROMPTS
    ).to(device)

    with torch.no_grad():

        positive_features = model.encode_text(
            positive_tokens
        )

        negative_features = model.encode_text(
            negative_tokens
        )

        chili_features = model.encode_text(
            chili_tokens
        )

        positive_features = positive_features / (
            positive_features.norm(
                dim=-1,
                keepdim=True
            )
        )

        negative_features = negative_features / (
            negative_features.norm(
                dim=-1,
                keepdim=True
            )
        )

        chili_features = chili_features / (
            chili_features.norm(
                dim=-1,
                keepdim=True
            )
        )

    return (
        model,
        preprocess,
        device,
        positive_features,
        negative_features,
        chili_features
    )


# =====================================================
# VALIDASI GAMBAR DENGAN MOBILECLIP2
# =====================================================

def validate_tomato_leaf(image):

    (
        model,
        preprocess,
        device,
        positive_features,
        negative_features,
        chili_features
    ) = load_clip_model()

    image_tensor = preprocess(
        image.convert("RGB")
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        image_features = model.encode_image(
            image_tensor
        )

        image_features = image_features / (
            image_features.norm(
                dim=-1,
                keepdim=True
            )
        )

        # Skor kemiripan prompt positif
        positive_scores = (
            image_features @ positive_features.T
        )[0]

        # Skor kemiripan objek negatif umum
        negative_scores = (
            image_features @ negative_features.T
        )[0]

        # Skor kemiripan khusus daun cabai
        chili_scores = (
            image_features @ chili_features.T
        )[0]

        positive_score = float(
            positive_scores.mean().item()
        )

        negative_score = float(
            negative_scores.mean().item()
        )

        chili_score = float(
            chili_scores.mean().item()
        )

        margin = positive_score - negative_score

        # Prompt dengan skor tertinggi untuk diagnostik
        positive_index = int(
            positive_scores.argmax().item()
        )

        negative_index = int(
            negative_scores.argmax().item()
        )

        chili_index = int(
            chili_scores.argmax().item()
        )

        best_positive_prompt = POSITIVE_PROMPTS[
            positive_index
        ]

        best_negative_prompt = NEGATIVE_PROMPTS[
            negative_index
        ]

        best_chili_prompt = CHILI_PROMPTS[
            chili_index
        ]

    # Keputusan awal validasi
    is_tomato_leaf = (
        positive_score >= CLIP_MIN_SCORE
        and margin >= CLIP_MIN_MARGIN
        and positive_score > chili_score
    )

    return (
        is_tomato_leaf,
        positive_score,
        negative_score,
        margin,
        chili_score,
        best_positive_prompt,
        best_negative_prompt,
        best_chili_prompt
    )


# =====================================================
# PREDIKSI MOBILENETV2
# =====================================================

def predict_disease(image):

    model, class_names = load_cnn_model()

    # PENTING:
    # Preprocessing dipertahankan:
    # Resize 224x224 dan float32 tanpa normalisasi tambahan.

    img = image.convert("RGB").resize((224, 224))

    img_array = np.array(
        img,
        dtype=np.float32
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    predictions = model.predict(
        img_array,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    confidence = float(
        predictions[0][predicted_index] * 100
    )

    predicted_class = class_names[
        predicted_index
    ]

    return predicted_class, confidence


# =====================================================
# CSS DESAIN
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5faf5;
}

[data-testid="stSidebar"] {
    background-color: #e6f4e7;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #1b5e20;
}

.subtitle {
    color: #55745a;
    font-size: 17px;
}

.hero {
    background: linear-gradient(
        135deg,
        #1b5e20,
        #43a047
    );
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
}

.hero p {
    color: #e8f5e9;
    font-size: 17px;
}

.section-title {
    color: #1b5e20;
    font-weight: 700;
}

.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #dcebdd;
    margin-bottom: 15px;
}

.result-card {
    background-color: #e8f5e9;
    padding: 22px;
    border-radius: 15px;
    border-left: 6px solid #2e7d32;
}

div.stButton > button {
    background-color: #2e7d32;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 22px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #1b5e20;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "page" not in st.session_state:
    st.session_state.page = "Beranda"


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        "<h1 style='color:#1b5e20;'>🍅 TomatoCare</h1>",
        unsafe_allow_html=True
    )

    st.caption("AI Plant Doctor")

    st.divider()

    page = st.radio(
        "Navigasi",
        [
            "Beranda",
            "Deteksi Penyakit",
            "Riwayat Deteksi",
            "Tentang"
        ],
        key="page"
    )

    st.divider()

    st.caption(
        "TomatoCare membantu mengenali kondisi daun tomat "
        "menggunakan teknologi AI."
    )


# =====================================================
# HALAMAN BERANDA
# =====================================================

if page == "Beranda":

    st.markdown("""
    <div class="hero">
        <h1>Selamat Datang di TomatoCare 🍅</h1>
        <p>
        AI Plant Doctor untuk membantu mengenali penyakit
        pada daun tanaman tomat.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<h2 class='section-title'>Kenali Kondisi Daun Tomat</h2>",
        unsafe_allow_html=True
    )

    st.write(
        "TomatoCare menggunakan dua model AI. "
        "MobileCLIP2 memeriksa kesesuaian gambar daun tomat, "
        "kemudian MobileNetV2 memprediksi kondisi atau penyakit daun."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h3>📷 Unggah Gambar</h3>
        <p>Masukkan foto daun tanaman yang ingin diperiksa.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
        <h3>🤖 Validasi AI</h3>
        <p>MobileCLIP2 membantu memeriksa apakah gambar sesuai dengan daun tomat.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
        <h3>🌱 Hasil Deteksi</h3>
        <p>MobileNetV2 memprediksi kelas kondisi daun tomat.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Mulai pemeriksaan melalui menu Deteksi Penyakit di sidebar."
    )


# =====================================================
# HALAMAN DETEKSI PENYAKIT
# =====================================================

elif page == "Deteksi Penyakit":

    st.markdown(
        "<h1 class='main-title'>🔬 Deteksi Penyakit Daun</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p class='subtitle'>Unggah foto daun untuk memulai pemeriksaan.</p>",
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar daun",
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
                caption="Gambar yang diunggah",
                use_container_width=True
            )

        with col2:

            st.markdown("### Informasi Gambar")

            st.write(
                f"Nama file: {uploaded_file.name}"
            )

            st.write(
                f"Ukuran gambar: {image.size[0]} × {image.size[1]}"
            )

        st.divider()

        if st.button(
            "🔍 Mulai Deteksi",
            use_container_width=True
        ):

            try:

                # -------------------------------------
                # TAHAP 1: VALIDASI MOBILECLIP2
                # -------------------------------------

                with st.spinner(
                    "MobileCLIP2 sedang memeriksa gambar..."
                ):

                    (
                        is_valid,
                        positive_score,
                        negative_score,
                        margin,
                        chili_score,
                        best_positive,
                        best_negative,
                        best_chili
                    ) = validate_tomato_leaf(image)

                st.subheader(
                    "Hasil Validasi MobileCLIP2"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Skor Daun Tomat",
                    f"{positive_score:.4f}"
                )

                col2.metric(
                    "Skor Objek Umum",
                    f"{negative_score:.4f}"
                )

                col3.metric(
                    "Skor Daun Cabai",
                    f"{chili_score:.4f}"
                )

                st.write(
                    f"Margin positif-negatif: **{margin:.4f}**"
                )

                with st.expander(
                    "Lihat detail pemeriksaan MobileCLIP2"
                ):

                    st.write(
                        "**Prompt positif terbaik:**",
                        best_positive
                    )

                    st.write(
                        "**Prompt negatif terbaik:**",
                        best_negative
                    )

                    st.write(
                        "**Prompt cabai terbaik:**",
                        best_chili
                    )

                # -------------------------------------
                # JIKA GAMBAR TIDAK LOLOS VALIDASI
                # -------------------------------------

                if not is_valid:

                    if chili_score >= positive_score:

                        st.error(
                            "Gambar lebih mirip daun cabai "
                            "daripada daun tomat menurut pemeriksaan awal AI."
                        )

                    elif positive_score < CLIP_MIN_SCORE:

                        st.error(
                            "Gambar belum memenuhi ambang "
                            "kemiripan daun tomat."
                        )

                    elif margin < CLIP_MIN_MARGIN:

                        st.error(
                            "Gambar belum dapat dipastikan sebagai "
                            "daun tomat. Perbedaan skor terlalu kecil."
                        )

                    else:

                        st.error(
                            "Gambar tidak lolos pemeriksaan daun tomat."
                        )

                    st.warning(
                        "Silakan unggah foto daun tomat yang jelas, "
                        "fokus, dan memiliki pencahayaan cukup."
                    )

                    st.stop()

                st.success(
                    "Validasi awal MobileCLIP2 berhasil. "
                    "Gambar akan dilanjutkan ke MobileNetV2."
                )

                # -------------------------------------
                # TAHAP 2: PREDIKSI MOBILENETV2
                # -------------------------------------

                with st.spinner(
                    "MobileNetV2 sedang mendeteksi kondisi daun..."
                ):

                    predicted_class, confidence = predict_disease(
                        image
                    )

                result = disease_info.get(
                    predicted_class
                )

                st.divider()

                st.subheader(
                    "🌱 Hasil Deteksi MobileNetV2"
                )

                if result is None:

                    st.error(
                        "Kelas hasil prediksi tidak ditemukan "
                        "dalam informasi penyakit."
                    )

                    st.stop()

                st.markdown(
                    f"""
                    <div class="result-card">
                        <h2 style="color:#1b5e20;">
                            {result['name']}
                        </h2>
                        <h3 style="color:#2e7d32;">
                            Tingkat Kepercayaan: {confidence:.2f}%
                        </h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(
                    min(confidence / 100, 1.0)
                )

                if confidence < CONFIDENCE_THRESHOLD:

                    st.warning(
                        "Kepercayaan prediksi masih di bawah "
                        f"{CONFIDENCE_THRESHOLD:.0f}%. "
                        "Hasil perlu diperiksa kembali secara manual."
                    )

                st.markdown("### 📝 Deskripsi")

                st.write(
                    result["description"]
                )

                st.markdown("### 🔎 Gejala")

                for symptom in result["symptoms"]:
                    st.write(f"• {symptom}")

                st.markdown("### 💡 Saran Penanganan")

                for treatment in result["treatment"]:
                    st.write(f"• {treatment}")

                st.caption(
                    "Hasil AI merupakan bantuan pemeriksaan awal, "
                    "bukan diagnosis pasti. Periksa kondisi tanaman "
                    "secara langsung sebelum melakukan penanganan."
                )

                # -------------------------------------
                # SIMPAN RIWAYAT
                # -------------------------------------

                history_item = {
                    "date": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    ),
                    "filename": uploaded_file.name,
                    "disease": result["name"],
                    "confidence": round(confidence, 2),
                    "clip_score": round(positive_score, 4),
                    "chili_score": round(chili_score, 4)
                }

                st.session_state.history.insert(
                    0,
                    history_item
                )

                st.success(
                    "Hasil deteksi berhasil ditambahkan ke riwayat."
                )

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat proses deteksi: {e}"
                )


# =====================================================
# HALAMAN RIWAYAT DETEKSI
# =====================================================

elif page == "Riwayat Deteksi":

    st.markdown(
        "<h1 class='main-title'>📋 Riwayat Deteksi</h1>",
        unsafe_allow_html=True
    )

    if len(st.session_state.history) == 0:

        st.info(
            "Belum ada riwayat deteksi. "
            "Silakan lakukan pemeriksaan terlebih dahulu."
        )

    else:

        st.write(
            f"Total pemeriksaan: **{len(st.session_state.history)}**"
        )

        for index, item in enumerate(
            st.session_state.history
        ):

            with st.expander(
                f"{item['date']} — {item['disease']}"
            ):

                st.write(
                    f"Nama file: {item['filename']}"
                )

                st.write(
                    f"Hasil: {item['disease']}"
                )

                st.write(
                    f"Kepercayaan MobileNetV2: "
                    f"{item['confidence']}%"
                )

                st.write(
                    f"Skor daun tomat MobileCLIP2: "
                    f"{item['clip_score']}"
                )

                st.write(
                    f"Skor daun cabai MobileCLIP2: "
                    f"{item['chili_score']}"
                )

        if st.button("🗑️ Hapus Semua Riwayat"):

            st.session_state.history = []

            st.rerun()


# =====================================================
# HALAMAN TENTANG
# =====================================================

elif page == "Tentang":

    st.markdown(
        "<h1 class='main-title'>ℹ️ Tentang TomatoCare</h1>",
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h2 style="color:#1b5e20;">TomatoCare - AI Plant Doctor 🍅</h2>
        <p>
        TomatoCare merupakan aplikasi berbasis kecerdasan buatan
        yang dirancang untuk membantu mengenali kondisi daun
        tanaman tomat melalui gambar.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Teknologi yang Digunakan")

    st.write(
        "**MobileCLIP2:** digunakan sebagai pemeriksaan awal "
        "kesesuaian gambar dengan daun tomat dan pembanding daun cabai."
    )

    st.write(
        "**MobileNetV2:** digunakan untuk mengklasifikasikan "
        "gambar ke dalam 10 kelas kondisi daun tomat."
    )

    st.write(
        "**TensorFlow dan Keras:** digunakan untuk menjalankan "
        "model klasifikasi."
    )

    st.write(
        "**Streamlit:** digunakan untuk membangun antarmuka aplikasi."
    )

    st.divider()

    st.markdown("### Kelas yang Dapat Dideteksi")

    for key, value in disease_info.items():

        st.write(f"• {value['name']}")

    st.divider()

    st.caption(
        "TomatoCare — AI Plant Doctor | Proyek UAS"
    )
