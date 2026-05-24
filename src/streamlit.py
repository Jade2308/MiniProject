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
        "preview.png",
        "architecture_comparison.png",
        "optimizer_comparison.png",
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


def apply_ui_styles():
    st.markdown(
        """
        <style>
        div[data-baseweb="select"] > div {
            min-height: 116px !important;
            align-items: flex-start !important;
            padding-top: 10px !important;
            padding-bottom: 10px !important;
        }
        div[data-baseweb="tag"] {
            max-width: 100% !important;
            height: auto !important;
        }
        div[data-baseweb="tag"] > div {
            max-width: none !important;
        }
        div[data-baseweb="tag"] *,
        div[data-baseweb="tag"] span {
            max-width: none !important;
            overflow: visible !important;
            text-overflow: clip !important;
            white-space: normal !important;
            word-break: break-word !important;
        }
        div[data-testid="stMetric"] {
            padding: 0.6rem 0.8rem;
            border: 1px solid rgba(250, 250, 250, 0.12);
            border-radius: 0.6rem;
            background: rgba(255, 255, 255, 0.02);
            margin-bottom: 0.55rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_trained_model(cache_file=os.path.join("artifacts", "models", "sequence_model_ml1m.pt")):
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


def predict_next_movies_with_model(input_titles, model, movies_df, movie2idx, idx2movie, top_k=5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model is None:
        return []

    movie_indices = []
    for title in input_titles:
        norm_title = normalize_title(title)
        match = movies_df[movies_df["normalized_title"].str.contains(norm_title, regex=False, na=False)]
        if not match.empty:
            movie_id = match.iloc[0]["movie_id"]
            if movie_id in movie2idx:
                movie_indices.append(movie2idx[movie_id])

    if not movie_indices:
        return []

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

    ranked_indices = probs.argsort()[::-1]
    recommendations = []
    seen_titles = set(input_titles)

    for pred_idx in ranked_indices:
        pred_mid = idx2movie.get(int(pred_idx))
        if pred_mid is None:
            continue
        match = movies_df[movies_df["movie_id"] == pred_mid]
        if match.empty:
            continue
        title = match.iloc[0]["title"]
        if title in seen_titles or title in recommendations:
            continue
        recommendations.append(title)
        if len(recommendations) >= int(top_k):
            break

    return recommendations


def render_recommendation_demo(movies_df, movie2idx, idx2movie):
    if "history" not in st.session_state:
        st.session_state.history = []
    if "rec_count" not in st.session_state:
        st.session_state.rec_count = 5

    all_titles = movies_df["title"].dropna().unique().tolist()
    with st.form("recommendation_form", clear_on_submit=False, border=False):
        st.multiselect(
            "Select movies",
            options=all_titles,
            key="history",
            placeholder="Search and select movies",
        )
        st.slider(
            "Number of recommendations",
            min_value=1,
            max_value=10,
            step=1,
            key="rec_count",
        )
        predict_clicked = st.form_submit_button("Recommend next movies", use_container_width=True)

    selected_history = st.session_state.history
    rec_count = st.session_state.rec_count

    recs_movies, _, sim, id_to_idx = load_content_based_assets()
    trained_model = load_trained_model()

    if predict_clicked:
        if not selected_history:
            st.warning("Please add at least one movie to history before predicting.")
        else:
            predicted_titles = []
            result_source = "sequence model"
            if trained_model is not None:
                predicted_titles = predict_next_movies_with_model(
                    selected_history,
                    trained_model,
                    movies_df,
                    movie2idx,
                    idx2movie,
                    top_k=rec_count,
                )

            if not predicted_titles:
                result_source = "genre fallback"
                last_title = selected_history[-1]
                movie_row = recs_movies[recs_movies["Title"] == last_title]
                if not movie_row.empty:
                    recs_df = recs.recommend_similar(
                        int(movie_row.iloc[0]["MovieID"]),
                        recs_movies,
                        sim,
                        id_to_idx,
                        top_n=rec_count,
                    )
                    if not recs_df.empty:
                        predicted_titles = recs_df["Title"].head(rec_count).tolist()
                    else:
                        st.warning("No fallback recommendations found for the selected history.")
                else:
                    st.warning("No fallback recommendations found for the selected history.")

            if predicted_titles:
                st.markdown(f"**Recommendations** ({result_source})")
                st.markdown("\n".join([f"{i + 1}. {title}" for i, title in enumerate(predicted_titles)]))


def render_result_assets():
    st.header("Comparison Images")

    images = sort_images_for_presentation(load_result_images())
    if images:
        for image_path in images:
            title = os.path.splitext(os.path.basename(image_path))[0].replace("_", " ").title()
            st.subheader(title)
            st.image(image_path, width="stretch")
    else:
        st.info("No images found in the artifacts folder.")


def main():
    st.set_page_config(page_title="Movie Recommender Demo", layout="wide")
    apply_ui_styles()
    st.title("🎬 Movie Recommender")

    ratings_df, movies_df, movie2idx, user2idx, idx2movie = load_movies_for_demo()

    left, right = st.columns([1.7, 0.6])
    with left:
        render_recommendation_demo(movies_df, movie2idx, idx2movie)
    with right:
        st.metric("🎞 Movies", len(movies_df))
        st.metric("👥 Users", len(user2idx))
        st.metric("⭐ Ratings", len(ratings_df))

    st.divider()
    render_result_assets()


if __name__ == "__main__":
    main()

