
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Konfigurasi halaman
st.set_page_config(
    page_title="TomatoCare",
    page_icon="🍅",
    layout="centered"
)

# Judul aplikasi
st.title("🍅 TomatoCare")
st.subheader("Deteksi Penyakit Daun Tomat dengan AI")

st.write(
    "Unggah foto daun tomat untuk mengetahui "
    "kondisi kesehatan dan kemungkinan penyakitnya."
)

# Memuat model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "best_tomato_model.keras",
        compile=False
    )

@st.cache_data
def load_classes():
    with open("class_names.json", "r") as file:
        return json.load(file)

# Informasi kelas
class_descriptions = {
    "bacterial_spot": "Bercak bakteri",
    "early_blight": "Hawar awal",
    "healthy": "Daun sehat",
    "late_blight": "Hawar lanjut",
    "leaf_mold": "Kapang daun",
    "septoria_leaf_spot": "Bercak daun Septoria",
    "spider_mites_two_spotted_spider_mite": "Tungau laba-laba",
    "target_spot": "Bercak target",
    "tomato_mosaic_virus": "Virus mosaik tomat",
    "tomato_yellow_leaf_curl_virus": "Virus keriting kuning daun tomat"
}

# Unggah gambar
uploaded_file = st.file_uploader(
    "Pilih foto daun tomat",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Foto daun tomat",
        width="stretch"
    )

    if st.button("🔍 Deteksi Penyakit", width="stretch"):

        try:
            with st.spinner("AI sedang menganalisis gambar..."):

                model = load_model()
                class_names = load_classes()

                # Persiapan gambar
                image_resized = image.resize((224, 224))

                image_array = np.array(
                    image_resized,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # Prediksi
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

            st.divider()
            st.subheader("Hasil Deteksi")

            st.write(
                "**Kondisi daun:**",
                class_descriptions.get(
                    predicted_class,
                    predicted_class
                )
            )

            st.metric(
                "Tingkat Kepercayaan AI",
                f"{confidence:.2f}%"
            )

            if confidence >= 80:
                st.success("Hasil prediksi memiliki tingkat kepercayaan tinggi.")
            else:
                st.warning(
                    "Tingkat kepercayaan rendah. "
                    "Silakan unggah foto yang lebih jelas."
                )

            st.caption(
                "Hasil ini merupakan prediksi model AI, "
                "bukan diagnosis profesional."
            )

        except Exception as e:
            st.error("Terjadi kesalahan saat melakukan deteksi.")
            st.exception(e)

st.divider()

st.subheader("Tentang TomatoCare")
st.write(
    "TomatoCare merupakan aplikasi berbasis kecerdasan buatan "
    "untuk membantu mengenali penyakit pada daun tanaman tomat."
)

st.caption("TomatoCare | Proyek UAS")
