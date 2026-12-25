
import os
import json
import uuid

import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F
import open_clip

from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, url_for


# ==================================================
# 1. KONFIGURASI APLIKASI
# ==================================================

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

IMAGE_SIZE = (224, 224)

# Ambang batas confidence MobileNetV2
CONFIDENCE_THRESHOLD = 80.0

# Ambang batas pemeriksaan MobileCLIP2.
# Nilai ini masih perlu dikalibrasi menggunakan dataset pengujian.
CLIP_MIN_SCORE = 0.20
CLIP_MIN_MARGIN = 0.015

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Perangkat:", DEVICE)


# ==================================================
# 2. MEMUAT MODEL MOBILENETV2
# ==================================================

print("\nMemuat model CNN MobileNetV2...")

try:
    model = tf.keras.models.load_model("best_tomato_model.keras")

    print("MobileNetV2 berhasil dimuat!")

except Exception as e:
    raise RuntimeError(
        f"Gagal memuat model MobileNetV2: {e}"
    )


# ==================================================
# 3. MEMUAT NAMA KELAS
# ==================================================

try:
    with open("class_names.json", "r", encoding="utf-8") as file:
        class_names = json.load(file)

    print("Daftar kelas berhasil dimuat!")
    print("Kelas:", class_names)

except Exception as e:
    raise RuntimeError(
        f"Gagal memuat class_names.json: {e}"
    )


# ==================================================
# 4. NAMA PENYAKIT
# ==================================================

disease_names = {
    "bacterial_spot": "Bacterial Spot",
    "early_blight": "Early Blight",
    "healthy": "Daun Tomat Sehat",
    "late_blight": "Late Blight",
    "leaf_mold": "Leaf Mold",
    "septoria_leaf_spot": "Septoria Leaf Spot",
    "spider_mites_two_spotted_spider_mite":
        "Spider Mites",
    "target_spot": "Target Spot",
    "tomato_mosaic_virus": "Tomato Mosaic Virus",
    "tomato_yellow_leaf_curl_virus":
        "Tomato Yellow Leaf Curl Virus"
}


# ==================================================
# 5. MEMUAT MODEL MOBILECLIP2-S0
# ==================================================

print("\nMemuat model MobileCLIP2-S0...")

try:
    clip_model, _, clip_preprocess = (
        open_clip.create_model_and_transforms(
            "MobileCLIP2-S0",
            pretrained="dfndr2b"
        )
    )

    clip_tokenizer = open_clip.get_tokenizer(
        "MobileCLIP2-S0"
    )

    clip_model = clip_model.to(DEVICE)
    clip_model.eval()

    print("MobileCLIP2-S0 berhasil dimuat!")

except Exception as e:
    raise RuntimeError(
        f"Gagal memuat MobileCLIP2-S0: {e}"
    )


# ==================================================
# 6. DESKRIPSI GAMBAR UNTUK MOBILECLIP2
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
# 7. MEMBUAT REPRESENTASI TEKS
# ==================================================

print("\nMenyiapkan deskripsi MobileCLIP2...")

try:

    with torch.no_grad():

        positive_tokens = clip_tokenizer(
            positive_prompts
        ).to(DEVICE)

        negative_tokens = clip_tokenizer(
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

        # Membuat satu representasi untuk setiap kelompok
        positive_prototype = F.normalize(
            positive_features.mean(dim=0, keepdim=True),
            dim=-1
        )

        negative_prototype = F.normalize(
            negative_features.mean(dim=0, keepdim=True),
            dim=-1
        )

    print("Validasi MobileCLIP2 siap digunakan!")

except Exception as e:
    raise RuntimeError(
        f"Gagal menyiapkan deskripsi MobileCLIP2: {e}"
    )


# ==================================================
# 8. FUNGSI VALIDASI GAMBAR
# ==================================================

def validate_tomato_leaf(image):

    try:

        # Preprocessing gambar sesuai MobileCLIP2
        clip_image = clip_preprocess(image).unsqueeze(0)
        clip_image = clip_image.to(DEVICE)

        with torch.no_grad():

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

        print("\nHasil pemeriksaan MobileCLIP2:")
        print("Skor daun tomat:", round(positive_score, 4))
        print("Skor bukan daun tomat:", round(negative_score, 4))
        print("Margin:", round(margin, 4))

        is_tomato_leaf = (
            positive_score >= CLIP_MIN_SCORE
            and margin >= CLIP_MIN_MARGIN
        )

        return is_tomato_leaf, positive_score, negative_score

    except Exception as e:
        print("Error validasi MobileCLIP2:", e)
        raise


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
# 10. HALAMAN UTAMA
# ==================================================

@app.route("/")
def index():

    return render_template("index.html")


# ==================================================
# 11. PROSES PREDIKSI
# ==================================================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return render_template(
            "index.html",
            message="Silakan pilih gambar terlebih dahulu."
        )

    file = request.files["image"]

    if file.filename == "":

        return render_template(
            "index.html",
            message="Belum ada gambar yang dipilih."
        )

    uploaded_image = None

    try:

        # Membuka gambar
        image = Image.open(file.stream).convert("RGB")

        # Menyimpan gambar
        filename = str(uuid.uuid4()) + ".jpg"

        image_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        image.save(image_path, format="JPEG")

        uploaded_image = url_for(
            "static",
            filename="uploads/" + filename
        )

        # ------------------------------------------
        # TAHAP 1: VALIDASI MOBILECLIP2
        # ------------------------------------------

        is_tomato, positive_score, negative_score = (
            validate_tomato_leaf(image)
        )

        if not is_tomato:

            return render_template(
                "index.html",
                is_not_tomato=True,
                message=(
                    "Gambar yang diunggah tidak terdeteksi "
                    "sebagai daun tomat. Silakan unggah "
                    "foto daun tanaman tomat."
                ),
                uploaded_image=uploaded_image
            )

        # ------------------------------------------
        # TAHAP 2: PREDIKSI MOBILENETV2
        # ------------------------------------------

        processed_image = preprocess_image(image)

        predictions = model.predict(
            processed_image,
            verbose=0
        )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        predicted_class = class_names[predicted_index]

        display_name = disease_names.get(
            predicted_class,
            predicted_class.replace("_", " ").title()
        )

        print("\nHasil prediksi MobileNetV2:")
        print("Kelas:", predicted_class)
        print("Confidence:", round(confidence, 2), "%")

        # ------------------------------------------
        # TAHAP 3: CEK CONFIDENCE
        # ------------------------------------------

        if confidence < CONFIDENCE_THRESHOLD:

            return render_template(
                "index.html",
                is_not_tomato=True,
                message=(
                    "Gambar belum dapat diklasifikasikan "
                    "dengan tingkat keyakinan yang cukup. "
                    "Silakan unggah foto daun tomat yang "
                    "lebih jelas."
                ),
                uploaded_image=uploaded_image,
                confidence=round(confidence, 2)
            )

        # ------------------------------------------
        # TAHAP 4: TAMPILKAN HASIL
        # ------------------------------------------

        return render_template(
            "index.html",
            prediction=predicted_class,
            display_name=display_name,
            confidence=round(confidence, 2),
            uploaded_image=uploaded_image,
            is_not_tomato=False
        )

    except UnidentifiedImageError:

        return render_template(
            "index.html",
            is_not_tomato=True,
            message="File yang diunggah bukan gambar yang valid.",
            uploaded_image=uploaded_image
        )

    except Exception as e:

        print("Terjadi kesalahan:", str(e))

        return render_template(
            "index.html",
            message=f"Terjadi kesalahan saat memproses gambar: {str(e)}",
            uploaded_image=uploaded_image
        )


# ==================================================
# 12. BATAS UKURAN FILE
# ==================================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        message="Ukuran gambar terlalu besar. Maksimal 10 MB."
    ), 413


# ==================================================
# 13. MENJALANKAN FLASK
# ==================================================

if __name__ == "__main__":

    print("\n====================================")
    print("TomatoCare siap dijalankan!")
    print("Buka: http://127.0.0.1:5000")
    print("====================================\n")

    # Debug reloader dimatikan agar kedua model
    # tidak dimuat dua kali.
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
