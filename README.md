# 🎬 Movie Recommender DL

Movie Recommender DL predicts the next movie a user is likely to watch from chronological history.
It includes model training, evaluation, visualization, and a Streamlit demo.

![Preview](preview.png)

## ✨ Key Features

- Sequence-based next-item recommendation.
- Architecture comparison: `RNN`, `LSTM`, `GRU`.
- Optimizer tuning: `SGD` and `Adam` with multiple learning rates.
- Evaluation metrics: `Top-1 Accuracy` and `HR@10`.
- Streamlit UI with searchable multi-select history input.
- Fallback content-based recommendation when sequence inference is unavailable.

## 🧰 Tech Stack

- Python
- PyTorch
- Pandas
- NumPy
- Matplotlib
- Streamlit
- Jupyter Notebook

## ⚙️ Setup

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## ▶️ Run

Start the CLI menu:

```bash
python main.py
```

Run modules directly:

```bash
python -m src.visuals
python -m src.recs
python -m streamlit run src/streamlit.py
```

## 🧪 Training Flow

1. Load MovieLens data (`ML-1M` or `ML-100K`).
2. Sort interactions by timestamp per user.
3. Build sequence-target training samples.
4. Train recurrent model with OOM-safe batch fallback.
5. Evaluate on held-out test interactions.
6. Save caches, metrics, and visual artifacts.

## 📦 Artifacts

- Training cache files:
  - `artifacts/models/sequence_model_ml1m.pt`
  - `artifacts/models/sequence_model_ml100k.pt`
- Comparison charts and tables:
  - `artifacts/ml100k_vs_ml1m/`

## 🧠 Streamlit Demo

- Select multiple watched movies from a searchable field.
- Click once to recommend the next movie.
- Sequence model is used when cache exists.
- Genre-similarity fallback is used otherwise.

## 🔁 Reproducibility

Use seed `42` for stable experiment behavior across runs.
Apply the seed to Python, NumPy, and PyTorch (plus CUDA when available).

## 📓 Notebook

Use the combined pipeline notebook:

- `Movie Recommendation System Pipeline.ipynb`

## 📝 Notes

- Legacy checkpoint loading is supported with `src.*` imports.
- Regenerate visuals with `python -m src.visuals` when needed.
- Cache files are intentionally tracked in git.

