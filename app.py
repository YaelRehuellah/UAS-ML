import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from ml_engine import (
    SUPPORTED_ALGORITHMS,
    SUPPORTED_EXTENSIONS,
    evaluate_dataset,
    load_dataset,
    predict_image,
    train_and_save,
)

# Konfigurasi Path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.joblib")

st.set_page_config(
    page_title="Identifikasi Tulisan Tangan & Tanda Tangan",
    layout="wide",
)

ALGO_LABELS = {
    "svm": "SVM (RBF Kernel)",
    "rf": "Random Forest",
    "mlp": "Deep Learning (MLP)",
}

# Membaca metadata model yang tersimpan tanpa mengubah backend.
def get_model_info() -> dict | None:

    if not os.path.exists(MODEL_PATH):
        return None
    try:
        artifact = joblib.load(MODEL_PATH)
        return {
            "algorithm": artifact.get("algorithm", "-"),
            "classes": artifact.get("classes", []),
            "sample_counts": artifact.get("sample_counts", {}),
            "feature_dim": artifact.get("feature_dim", 137),
        }
    except Exception:
        return None

# Menghitung jumlah file gambar per pemilik di folder dataset/.
def get_dataset_summary() -> dict[str, int]:

    if not os.path.isdir(DATASET_DIR):
        return {}
    counts: dict[str, int] = {}
    for owner in sorted(os.listdir(DATASET_DIR)):
        owner_dir = os.path.join(DATASET_DIR, owner)
        if not os.path.isdir(owner_dir):
            continue
        files = [
            f for f in os.listdir(owner_dir)
            if f.lower().endswith(SUPPORTED_EXTENSIONS)
        ]
        if files:
            counts[owner] = len(files)
    return counts


# SIDEBAR: STATUS MODEL & DATASET 
with st.sidebar:
    st.header("Status Sistem")
    model_info = get_model_info()
    dataset_counts = get_dataset_summary()

    if model_info:
        algo_code = model_info["algorithm"]
        st.success("Model Aktif & Siap Digunakan")
        st.markdown(f"**Algoritma:** {ALGO_LABELS.get(algo_code, algo_code.upper())}")
        st.markdown(f"**Jumlah Kelas:** {len(model_info['classes'])} pemilik")
        st.markdown(f"**Dimensi Fitur:** {model_info['feature_dim']} fitur")
    else:
        st.warning("Model belum ditemukan. Silakan latih model terlebih dahulu di tab **Dataset & Training**.")

    st.divider()
    st.subheader("Ringkasan Dataset")
    if dataset_counts:
        df_counts = pd.DataFrame(
            list(dataset_counts.items()), columns=["Pemilik", "Jumlah Sampel"]
        )
        st.dataframe(df_counts, use_container_width=True, hide_index=True)
    else:
        st.info("Folder `dataset/` masih kosong.")


# HEADER UTAMA 
st.title("Identifikasi Pemilik Tulisan Tangan & Tanda Tangan")
st.caption("Ekstraksi Fitur Independen Teks (Orientasi Goresan, Run-Length, & Tekstur GLCM)")

tab_predict, tab_train, tab_eval = st.tabs(
    ["1. Prediksi Gambar", "2. Dataset & Training", "3. Evaluasi Model"]
)

# TAB 1: PREDIKSI GAMBAR

with tab_predict:
    st.subheader("Uji Identifikasi Tulisan Tangan / Tanda Tangan")

    input_mode = st.radio(
        "Sumber Gambar Uji:",
        ["Upload Gambar Baru", "Pilih dari Folder Uji Proyek (test_images / tes_images2)"],
        horizontal=True,
    )

    images_to_predict: list[tuple[str, bytes | str]] = []

    if input_mode == "Upload Gambar Baru":
        uploaded_files = st.file_uploader(
            "Unggah satu atau beberapa gambar tulisan tangan / tanda tangan",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
        )
        if uploaded_files:
            for uf in uploaded_files:
                images_to_predict.append((uf.name, uf.getvalue()))
    else:
        available_folders = [
            d for d in ("test_images", "tes_images2")
            if os.path.isdir(os.path.join(BASE_DIR, d))
        ]
        if available_folders:
            selected_folder = st.selectbox("Pilih Folder:", available_folders)
            folder_path = os.path.join(BASE_DIR, selected_folder)
            test_files = [
                f for f in sorted(os.listdir(folder_path))
                if f.lower().endswith(SUPPORTED_EXTENSIONS)
            ]
            selected_files = st.multiselect(
                "Pilih Gambar Uji:",
                options=test_files,
                default=test_files[:1] if test_files else [],
            )
            for fname in selected_files:
                images_to_predict.append((fname, os.path.join(folder_path, fname)))
        else:
            st.info("Folder `test_images` atau `tes_images2` tidak ditemukan.")

    if images_to_predict:
        if not os.path.exists(MODEL_PATH):
            st.error("Model belum tersedia. Latih model terlebih dahulu di tab **Dataset & Training**.")
        else:
            for idx, (img_name, img_src) in enumerate(images_to_predict):
                st.divider()
                st.markdown(f"#### Hasil Analisis: `{img_name}`")

                try:
                    result = predict_image(img_src, MODEL_PATH)

                    col_img, col_res = st.columns([1.1, 1.2])

                    with col_img:
                        st.markdown("**Gambar Asli**")
                        st.image(img_src, use_container_width=True)

                        st.markdown("**Hasil Preprocessing (Binarisasi & Pembersihan Garis)**")
                        # Balik warna agar tinta terlihat hitam di atas latar putih
                        preview_uint8 = ((1.0 - result.preprocessed_preview) * 255).astype(np.uint8)
                        st.image(
                            Image.fromarray(preview_uint8),
                            caption=f"Ukuran normalisasi: {preview_uint8.shape[1]}x{preview_uint8.shape[0]} px",
                            use_container_width=True,
                        )

                    with col_res:
                        m1, m2 = st.columns(2)
                        m1.metric("Pemilik Terdeteksi", result.predicted_name)
                        m2.metric("Tingkat Keyakinan", f"{result.confidence:.2f}%")

                        st.markdown("**Distribusi Probabilitas Tiap Kelas**")
                        df_scores = pd.DataFrame(result.scores)
                        df_scores.columns = ["Pemilik", "Probabilitas (%)"]

                        chart_df = df_scores.set_index("Pemilik")
                        st.bar_chart(chart_df)
                        st.dataframe(df_scores, use_container_width=True, hide_index=True)

                except Exception as e:
                    st.error(f"Gagal memproses `{img_name}`: {e}")


# TAB 2: DATASET & TRAINING MODEL

with tab_train:
    col_add, col_train = st.columns(2)

    with col_add:
        st.subheader("Tambah Sampel ke Dataset")
        existing_owners = list(dataset_counts.keys())
        owner_mode = st.radio(
            "Tujuan Pemilik:",
            ["Pemilik yang Sudah Ada", "Buat Pemilik Baru"],
            horizontal=True,
        )

        if owner_mode == "Pemilik yang Sudah Ada" and existing_owners:
            target_owner = st.selectbox("Pilih Nama Pemilik:", existing_owners)
        else:
            raw_name = st.text_input("Masukkan Nama Pemilik Baru:", placeholder="Contoh: Budi")
            target_owner = re.sub(r"[^a-zA-Z0-9_\- ]", "", raw_name).strip()

        new_samples = st.file_uploader(
            "Unggah Gambar Sampel Latih",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            key="uploader_train",
        )

        if st.button("Simpan ke Dataset", use_container_width=True):
            if not target_owner:
                st.warning("Nama pemilik tidak boleh kosong.")
            elif not new_samples:
                st.warning("Pilih minimal 1 gambar terlebih dahulu.")
            else:
                save_dir = os.path.join(DATASET_DIR, target_owner)
                os.makedirs(save_dir, exist_ok=True)
                for uf in new_samples:
                    out_path = os.path.join(save_dir, uf.name)
                    with open(out_path, "wb") as f:
                        f.write(uf.getbuffer())
                st.success(f"Berhasil menyimpan {len(new_samples)} gambar ke `dataset/{target_owner}/`.")
                st.rerun()

    with col_train:
        st.subheader("Latih Ulang Model")
        st.write("Pilih algoritma klasifikasi untuk melatih ulang seluruh data di folder `dataset/`:")

        selected_algo = st.selectbox(
            "Algoritma Klasifikasi:",
            options=list(SUPPORTED_ALGORITHMS),
            format_func=lambda x: ALGO_LABELS.get(x, x.upper()),
        )

        if st.button("Mulai Training Model", type="primary", use_container_width=True):
            with st.spinner("Mengekstrak fitur gambar & melatih model..."):
                try:
                    summary = train_and_save(
                        DATASET_DIR, MODEL_PATH, algorithm=selected_algo
                    )
                    st.success("Training selesai dan model berhasil disimpan!")
                    st.json(summary)
                except Exception as e:
                    st.error(f"Training gagal: {e}")

# TAB 3: EVALUASI & PERBANDINGAN MODEL

with tab_eval:
    st.subheader("Evaluasi Stratified K-Fold Cross Validation")
    st.write(
        "Membandingkan performa **SVM**, **Random Forest**, dan **Deep Learning (MLP)** "
        "menggunakan pipeline bebas *data leakage* (`StandardScaler` di dalam setiap fold)."
    )

    n_splits = st.slider("Jumlah Fold (K):", min_value=2, max_value=10, value=5)

    if st.button("Jalankan Evaluasi Semua Algoritma", type="primary"):
        with st.spinner("Menjalankan Stratified K-Fold Cross Validation..."):
            try:
                preloaded = load_dataset(DATASET_DIR)
                eval_res = evaluate_dataset(DATASET_DIR, n_splits=n_splits, preloaded=preloaded)

                st.success(f"Evaluasi selesai menggunakan **{eval_res['splits']}-Fold Cross Validation**.")

                rows = []
                for algo_code, metrics in eval_res["models"].items():
                    rows.append({
                        "Algoritma": ALGO_LABELS.get(algo_code, algo_code.upper()),
                        "Accuracy (%)": round(metrics["accuracy"] * 100, 2),
                        "Precision (%)": round(metrics["precision"] * 100, 2),
                        "Recall (%)": round(metrics["recall"] * 100, 2),
                        "F1-Score (%)": round(metrics["f1_score"] * 100, 2),
                    })

                df_eval = pd.DataFrame(rows)
                st.dataframe(df_eval, use_container_width=True, hide_index=True)

                st.markdown("#### Confusion Matrix per Algoritma")
                classes = eval_res["classes"]
                cm_cols = st.columns(len(SUPPORTED_ALGORITHMS))

                for col, algo_code in zip(cm_cols, SUPPORTED_ALGORITHMS):
                    with col:
                        st.markdown(f"**{ALGO_LABELS.get(algo_code, algo_code.upper())}**")
                        cm = np.array(eval_res["models"][algo_code]["confusion_matrix"])
                        df_cm = pd.DataFrame(
                            cm,
                            index=[f"Aktual: {c}" for c in classes],
                            columns=[f"Pred: {c}" for c in classes],
                        )
                        st.dataframe(df_cm, use_container_width=True)

            except Exception as e:
                st.error(f"Evaluasi gagal: {e}")