
import json
import streamlit as st
import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F
import open_clip

from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="TomatoCare",
    page_icon="🍅",
    layout="wide"
)

IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 80.0
CLIP_MIN_SCORE = 0.20
CLIP_MIN_MARGIN = 0.015

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

disease_names = {
    "bacterial_spot": "Bacterial Spot",
    "early_blight": "Early Blight",
    "healthy": "Daun Tomat Sehat",
    "late_blight": "Late Blight",
    "leaf_mold": "Leaf Mold",
    "septoria_leaf_spot": "Septoria Leaf Spot",
    "spider_mites_two_spotted_spider_mite": "Spider Mites",
    "target_spot": "Target Spot",
    "tomato_mosaic_virus": "Tomato Mosaic Virus",
    "tomato_yellow_leaf_curl_virus": "Tomato Yellow Leaf Curl Virus"
}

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


@st.cache_resource
def load_models():
    model = tf.keras.models.load_model("best_tomato_model.keras")

    with open("class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    clip_model, _, clip_preprocess = (
        open_clip.create_model_and_transforms(
            "MobileCLIP2-S0",
            pretrained="dfndr2b"
        )
    )

    tokenizer = open_clip.get_tokenizer("MobileCLIP2-S0")

    clip_model = clip_model.to(DEVICE)
    clip_model.eval()

    with torch.no_grad():
        pos_tokens = tokenizer(positive_prompts).to(DEVICE)
        neg_tokens = tokenizer(negative_prompts).to(DEVICE)

        pos_features = F.normalize(
            clip_model.encode_text(pos_tokens).float(),
            dim=-1
        )
        neg_features = F.normalize(
            clip_model.encode_text(neg_tokens).float(),
            dim=-1
        )

        pos_prototype = F.normalize(
            pos_features.mean(dim=0, keepdim=True),
            dim=-1
        )
        neg_prototype = F.normalize(
            neg_features.mean(dim=0, keepdim=True),
            dim=-1
        )

    return (
        model, class_names, clip_model, clip_preprocess,
        pos_prototype, neg_prototype
    )


def predict_image(image, models):
    (
        model, class_names, clip_model, clip_preprocess,
        pos_prototype, neg_prototype
    ) = models

    clip_image = clip_preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        image_features = F.normalize(
            clip_model.encode_image(clip_image).float(),
            dim=-1
        )

        positive_score = (
            image_features @ pos_prototype.T
        ).item()

        negative_score = (
            image_features @ neg_prototype.T
        ).item()

    margin = positive_score - negative_score

    if not (
        positive_score >= CLIP_MIN_SCORE
        and margin >= CLIP_MIN_MARGIN
    ):
        return None, None, "not_tomato"

    image_array = np.array(
        image.resize(IMAGE_SIZE),
        dtype=np.float32
    )

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)

    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_index] * 100)

    if confidence < CONFIDENCE_THRESHOLD:
        return None, confidence, "low_confidence"

    predicted_class = class_names[predicted_index]

    display_name = disease_names.get(
        predicted_class,
        predicted_class.replace("_", " ").title()
    )

    return display_name, confidence, "success"


# TAMPILAN
st.markdown("""
<style>
.main {
    background-color: #f5f8f4;
}
.hero {
    background: linear-gradient(120deg, #164d32, #2d8754);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 { color: white; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🍃 TomatoCare 🍅</h1>
    <p>Sistem Deteksi Penyakit Daun Tomat Berbasis Artificial Intelligence</p>
    <p>Identifikasi kondisi daun tomat menggunakan MobileNetV2 dan MobileCLIP2.</p>
</div>
""", unsafe_allow_html=True)

st.header("🔍 Deteksi Penyakit Daun Tomat")
st.write("Unggah foto daun tomat untuk memulai proses identifikasi.")

uploaded_file = st.file_uploader(
    "Pilih gambar daun tomat",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    if uploaded_file.size > 10 * 1024 * 1024:
        st.error("Ukuran gambar maksimal 10 MB.")
    else:
        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Gambar yang diunggah",
                use_container_width="stretch"
            )

            if st.button("🔍 Deteksi Penyakit Sekarang"):
                with st.spinner("Sedang memuat model dan menganalisis gambar..."):
                    models = load_models()
                    name, confidence, status = predict_image(image, models)

                if status == "not_tomato":
                    st.error(
                        "Gambar tidak terdeteksi sebagai daun tomat. "
                        "Silakan unggah foto daun tanaman tomat."
                    )

                elif status == "low_confidence":
                    st.warning(
                        f"Confidence hanya {confidence:.2f}%. "
                        "Silakan unggah foto daun tomat yang lebih jelas."
                    )

                else:
                    st.success("Analisis berhasil!")
                    st.subheader(f"Hasil: {name}")
                    st.metric("Tingkat Confidence", f"{confidence:.2f}%")
                    st.progress(min(confidence / 100, 1.0))

                    st.info(
                        "Hasil merupakan prediksi model AI dan bukan "
                        "pengganti pemeriksaan langsung oleh ahli pertanian."
                    )

        except UnidentifiedImageError:
            st.error("File yang diunggah bukan gambar yang valid.")

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")

st.divider()
st.subheader("Tentang Sistem")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🧠 Deep Learning")
    st.write("Menggunakan Convolutional Neural Network.")

with col2:
    st.markdown("### ⚡ MobileNetV2")
    st.write("Model klasifikasi 10 kelas kondisi daun tomat.")

with col3:
    st.markdown("### 🌿 MobileCLIP2")
    st.write("Memeriksa kesesuaian gambar dengan daun tomat.")

st.caption("TomatoCare — Proyek Sistem Deteksi Penyakit Tanaman Tomat | 2026")
