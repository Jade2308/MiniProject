import os
import re
import sys

# Avoid OpenMP runtime conflicts on Windows when importing torch/sklearn together.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st
import torch

import src.model as src_model
import src.recs as recs
from src.dataset import load_data, process_data


RESULTS_DIR = os.path.join("artifacts", "ml100k_vs_ml1m")


def normalize_title(title: str) -> str:
    text = (title or "").lower().strip()
    return re.sub(r"\(\d{4}\)", "", text).strip()


@st.cache_data
def load_movies_for_demo():
    ratings_df, movies_df = load_data("data", dataset="ml-1m")
    _, _, _, movie2idx, user2idx = process_data(ratings_df, max_seq_len=50)
    idx2movie = {v: k for k, v in movie2idx.items()}
    movies_df = movies_df.copy()
    movies_df["normalized_title"] = movies_df["title"].apply(normalize_title)
    return ratings_df, movies_df, movie2idx, user2idx, idx2movie


@st.cache_data
def load_result_images(result_dir: str = RESULTS_DIR):
    images = []
    if os.path.exists(result_dir):
        for name in sorted(os.listdir(result_dir)):
            path = os.path.join(result_dir, name)
            if os.path.isfile(path) and name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                images.append(path)
    return images


def sort_images_for_presentation(image_paths):
    preferred = [
        "architecture_comparison.png",
        "optimizer_comparison.png",
        "best_summary_comparison.png",
        "arch_loss_curves.png",
        "opt_loss_curves.png",
        "architecture_metrics_comparison_table.png",
        "optimizer_metrics_comparison_table.png",
        "best_summary_comparison_table.png",
    ]
    rank = {name: i for i, name in enumerate(preferred)}
    return sorted(image_paths, key=lambda p: (rank.get(os.path.basename(p), 10_000), os.path.basename(p).lower()))


@st.cache_data
def load_content_based_assets():
    movies_df, ratings_df = recs.load_ml1m()
    sim, id_to_idx = recs.build_genre_similarity(movies_df)
    return movies_df, ratings_df, sim, id_to_idx


def load_trained_model(cache_file=os.path.join("artifacts", "cache", "training_cache.pt")):
    # Backward compatibility for checkpoints created before `model.py` moved to `src/`.
    sys.modules.setdefault("model", src_model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.exists(cache_file):
        return None

    try:
        cache = torch.load(cache_file, map_location=device, weights_only=False)
    except Exception:
        return None

    results_opt = cache.get("results_opt") if isinstance(cache, dict) else None
    if results_opt:
        best_model = None
        best_score = -1.0
        for value in results_opt.values():
            score = value.get("hr10", -1)
            score = -1 if score is None else score
            if score > best_score:
                best_score = score
                best_model = value.get("model")
        if best_model is not None:
            return best_model

    results_arch = cache.get("results_arch") if isinstance(cache, dict) else None
    if results_arch:
        for value in results_arch.values():
            if "model" in value:
                return value["model"]

    return None


def predict_next_movie_with_model(input_titles, model, movies_df, movie2idx, idx2movie):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model is None:
        return None

    movie_indices = []
    for title in input_titles:
        norm_title = normalize_title(title)
        match = movies_df[movies_df["normalized_title"].str.contains(norm_title, regex=False, na=False)]
        if not match.empty:
            movie_id = match.iloc[0]["movie_id"]
            if movie_id in movie2idx:
                movie_indices.append(movie2idx[movie_id])

    if not movie_indices:
        return None

    seq = torch.tensor([movie_indices], dtype=torch.long).to(device)
    user = torch.tensor([0], dtype=torch.long).to(device)
    lengths = torch.tensor([len(movie_indices)], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        probs = model.predict(user, seq, lengths)

    probs = probs.cpu().numpy()[0]
    probs[0] = -float("inf")
    for idx in movie_indices:
        if idx < len(probs):
            probs[idx] = -float("inf")

    pred_idx = int(probs.argmax())
    pred_mid = idx2movie.get(pred_idx)
    if pred_mid is None:
        return None

    match = movies_df[movies_df["movie_id"] == pred_mid]
    if match.empty:
        return None
    return match.iloc[0]["title"]


def render_history(history):
    st.markdown("**Lịch sử hiện tại:**")
    if history:
        st.markdown("\n".join([f"- {item}" for item in history]))
    else:
        st.markdown("_(Trống)_")


def render_recommendation_demo(movies_df, movie2idx, idx2movie):
    st.header("🍿 Demo tương tác")
    st.caption("Nhập lịch sử xem phim để mô hình sequence hoặc fallback theo genres đưa ra đề xuất.")

    if "history" not in st.session_state:
        st.session_state.history = []

    query = st.text_input("Gõ để tìm phim (VD: Toy Story)")
    all_titles = movies_df["title"].dropna().unique().tolist()
    if query:
        q = query.strip().lower()
        starts = [title for title in all_titles if title.lower().startswith(q)]
        contains = [title for title in all_titles if q in title.lower() and not title.lower().startswith(q)]
        suggestions = (starts + contains)[:30]
    else:
        suggestions = all_titles[:30]

    selected_title = st.selectbox("Gợi ý", suggestions)

    col1, col2, col3 = st.columns(3)
    with col1:
        add_clicked = st.button("Thêm vào lịch sử", use_container_width=True)
    with col2:
        clear_clicked = st.button("Làm mới lịch sử", use_container_width=True)
    with col3:
        predict_clicked = st.button("Đề xuất phim tiếp theo", use_container_width=True)

    if add_clicked and selected_title:
        st.session_state.history.append(selected_title)

    if clear_clicked:
        st.session_state.history = []

    recs_movies, _, sim, id_to_idx = load_content_based_assets()
    trained_model = load_trained_model()

    if predict_clicked:
        if not st.session_state.history:
            st.warning("Vui lòng thêm ít nhất 1 phim vào lịch sử trước khi dự đoán!")
        else:
            predicted_title = None
            if trained_model is not None:
                predicted_title = predict_next_movie_with_model(
                    st.session_state.history,
                    trained_model,
                    movies_df,
                    movie2idx,
                    idx2movie,
                )

            if predicted_title:
                st.success(f"--> ĐỀ XUẤT: {predicted_title}")
            else:
                st.info("Dùng fallback content-based theo genres.")
                last_title = st.session_state.history[-1]
                movie_row = recs_movies[recs_movies["Title"] == last_title]
                if not movie_row.empty:
                    recs_df = recs.recommend_similar(int(movie_row.iloc[0]["MovieID"]), recs_movies, sim, id_to_idx, top_n=10)
                    if not recs_df.empty:
                        st.text(recs_df.to_string(index=False))

    render_history(st.session_state.history)


def render_result_assets():
    st.header("📊 Hình ảnh so sánh")
    st.caption("All images in `artifacts/ml100k_vs_ml1m` are shown on this page.")

    images = sort_images_for_presentation(load_result_images())
    if images:
        for image_path in images:
            title = os.path.splitext(os.path.basename(image_path))[0].replace("_", " ").title()
            st.subheader(title)
            st.image(image_path, use_container_width=True)
    else:
        st.info("No images found in the artifacts folder.")


def main():
    st.set_page_config(page_title="Movie Recommender Demo", layout="wide")
    st.title("Movie Recommender — ML-1M Demo + Comparison Assets")

    ratings_df, movies_df, movie2idx, user2idx, idx2movie = load_movies_for_demo()

    left, right = st.columns([1.1, 1])
    with left:
        render_recommendation_demo(movies_df, movie2idx, idx2movie)
    with right:
        st.header("Thông tin nhanh")
        st.metric("Số phim", len(movies_df))
        st.metric("Số user", len(user2idx))
        st.metric("Số rating", len(ratings_df))
        st.markdown(
            """
            - Demo dùng ML-1M như trong notebook.
            - Sequence model is loaded when `artifacts/cache/training_cache.pt` exists.
            - Nếu không, app tự fallback sang content-based theo genres.
            """
        )

    st.divider()
    render_result_assets()


if __name__ == "__main__":
    main()
