import csv
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from threading import Lock
from time import perf_counter

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_PATH = Path(__file__).resolve().with_name("best.pt")
CSV_FIELDS = ("Kelas", "Confidence", "x1", "y1", "x2", "y2")


@st.cache_resource
def load_model(path, model_version):
    from ultralytics import YOLO

    model = YOLO(path)
    if model.task != "detect":
        raise ValueError("Checkpoint harus berasal dari model deteksi objek.")
    return model, Lock()


def read_image(data):
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("Gunakan gambar dengan resolusi maksimal 20 megapiksel.")
        oriented = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", oriented.size, "white")
        return Image.alpha_composite(background, oriented).convert("RGB")


def predict(image, confidence, image_size):
    model, lock = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    with lock:
        started = perf_counter()
        result = model.predict(
            source=image, conf=confidence, imgsz=image_size, device="cpu", verbose=False
        )[0]
        elapsed = perf_counter() - started

    rows = []
    if result.boxes is not None:
        for x1, y1, x2, y2, score, class_id in result.boxes.data.cpu().tolist():
            rows.append(dict(zip(CSV_FIELDS, (
                result.names[int(class_id)], round(score, 4),
                round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)
            ))))

    annotated = Image.fromarray(result.plot()[..., ::-1])
    output = BytesIO()
    annotated.save(output, format="PNG")
    return rows, output.getvalue(), elapsed


def to_csv(rows):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


st.set_page_config(page_title="Deteksi Aksara Madura", layout="wide")
st.title("Deteksi Aksara Madura")
st.caption(
    "YOLOv8s mendeteksi aksara satu per satu pada gambar huruf, kata, atau kalimat."
)

if not MODEL_PATH.is_file():
    st.error("Letakkan best.pt hasil training di folder yang sama dengan file aplikasi.")
    st.stop()

upload = st.file_uploader("Unggah gambar uji", type=["jpg", "jpeg", "png", "webp"])
if upload is None:
    st.session_state.pop("detection", None)
    st.stop()

data = upload.getvalue()
image_id = sha256(data).hexdigest()
try:
    original = read_image(data)
except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
    st.error(f"Gambar tidak dapat dibuka. {error}")
    st.stop()

with st.form("inference"):
    settings_left, settings_right = st.columns(2)
    confidence = settings_left.slider("Ambang confidence", 0.05, 0.95, 0.25, 0.05)
    image_size = settings_right.selectbox("Ukuran input model (piksel)", [640, 960, 1280])
    submitted = st.form_submit_button("Deteksi aksara", type="primary")

if submitted:
    st.session_state.pop("detection", None)
    with st.spinner("Mendeteksi aksara pada gambar…"):
        try:
            rows, png, elapsed = predict(original, confidence, image_size)
        except Exception as error:
            st.error("Deteksi gagal. Periksa checkpoint dan versi dependensi.")
            with st.expander("Detail kesalahan"):
                st.code(f"{type(error).__name__}: {error}")
        else:
            st.session_state["detection"] = (
                image_id, rows, png, elapsed, confidence, image_size
            )

result = st.session_state.get("detection")
if result is None or result[0] != image_id:
    st.image(original, caption="Gambar asli")
    st.stop()

_, rows, png, elapsed, used_conf, used_size = result
left, right = st.columns(2)
left.image(original, caption="Gambar asli")
right.image(png, caption="Hasil deteksi")
st.caption(f"Confidence ≥ {used_conf:.2f} · Ukuran input {used_size} px · Inferensi {elapsed:.2f} detik")

if rows:
    st.subheader(f"Aksara terdeteksi ({len(rows)})")
    st.dataframe(rows, hide_index=True)
else:
    st.info("Tidak ada aksara yang terdeteksi pada pengaturan ini.")

download_image, download_csv = st.columns(2)
download_image.download_button("Unduh hasil PNG", png, "hasil_deteksi.png", "image/png")
download_csv.download_button("Unduh hasil CSV", to_csv(rows), "hasil_deteksi.csv", "text/csv")
