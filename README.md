# Movie Recommendation System (Deep Learning)

## 1. Project Summary
This project implements a next-item movie recommendation pipeline using sequence modeling.
The core goal is to predict the next movie a user is likely to watch from chronological history.
It supports architecture comparison (RNN, LSTM, GRU), optimizer tuning (SGD, Adam), and demo apps.

## 2. Key Features
- Sequential recommendation from implicit interaction order.
- Per-user chronological split for train, validation, and test.
- Padding-aware recurrent training with packed sequences.
- Evaluation using Top-1 Accuracy and Hit Ratio@10.
- Streamlit interface for recommendation demo.
- Result visual generation for ML-100K vs ML-1M comparison.

## 3. Tech Stack
- Python
- PyTorch
- Pandas
- NumPy
- Matplotlib
- Streamlit
- Jupyter / ipywidgets
- scikit-learn

## 4. Project Layout
```text
.
|-- main.py
|-- requirements.txt
|-- README.md
|-- src/
|   |-- streamlit.py
|   |-- dataset.py
|   |-- model.py
|   |-- train.py
|   |-- evaluate.py
|   |-- recs.py
|   `-- visuals.py
|-- data/
|   |-- ml-1m/
|   `-- ml-100k/
|-- artifacts/
|   |-- cache/
|   |   |-- training_cache.pt
|   |   `-- training_cache_ml100k.pt
|   `-- ml100k_vs_ml1m/
|-- Report_and_Demo.ipynb
`-- Report_and_Demo_ml100k.ipynb
```

## 5. Environment Setup (`.venv`)
### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. How to Run
Launch the root CLI menu:
```bash
python main.py
```

CLI options:
1. Generate comparison visuals (`python -m src.visuals`)
2. Run content-based smoke test (`python -m src.recs`)
3. Launch Streamlit app (`python -m streamlit run src/streamlit.py`)
4. Run option 1 and 2
5. Exit

## 7. Data and Task Definition
- Dataset: MovieLens (ML-1M and ML-100K currently available in this repo).
- Input signal: ordered user interactions.
- Prediction target: next movie item ID.
- Ratings may be loaded but are not used as regression targets.

## 8. Data Pipeline Requirements
- Split interactions per user by timestamp: 80% train, 10% validation, 10% test.
- Avoid leakage: build sequences independently inside each split.
- Build samples as sliding windows of `(input_sequence, target_movie)`.
- Truncate sequence length to at most 50 (left truncation).
- Keep consistent movie/user indexing for training and inference.
- Use `collate_fn` with right padding (`padding_value=0`) and true sequence lengths.

## 9. Model Design
`SequenceRecommender` uses:
- User embedding.
- Movie embedding (`padding_idx=0`).
- Concatenation of user + movie embedding at each timestep.
- Configurable recurrent backbone (`rnn`, `lstm`, `gru`).
- Packed sequence processing with `enforce_sorted=False`.
- Last valid hidden state extraction from true sequence lengths.
- Dense classification head over movie vocabulary.

Forward path returns raw logits.
Predict path applies softmax for inference probabilities.

## 10. Training Protocol
- Device: CUDA when available, otherwise CPU.
- Loss: `CrossEntropyLoss` over raw logits.
- OOM fallback in training loop:
  - Start with batch size 256.
  - On CUDA OOM, clear cache and halve batch size.
  - Retry until minimum safe threshold.
- Optimizer experiments: SGD and Adam.
- Learning-rate tuning should include at least three values (for example `1e-2`, `1e-3`, `1e-4`).
- Track training loss and validation loss per epoch.

## 11. Evaluation Protocol
Required test metrics:
- Top-1 Accuracy
- Hit Ratio@10

Required comparisons:
- Architecture comparison (RNN vs LSTM vs GRU)
- Optimizer comparison on the selected best architecture

Expected outputs:
- Comparison tables (metrics + key hyperparameters)
- Curves and summary visuals under `artifacts/ml100k_vs_ml1m/`

## 12. Reports and Demo
The notebooks contain end-to-end orchestration:
- Data loading and preprocessing
- Training and tuning experiments
- Evaluation summaries
- Interactive recommendation examples

The Streamlit app in `src/streamlit.py` provides:
- Search-driven history input
- Sequence-model prediction when checkpoint is available
- Content-based fallback when sequence model is unavailable
- Inline display of saved comparison charts

## 13. Reproducibility Guidance
For controlled experiments, fix global seed to `42` in your runtime:
- `random.seed(42)`
- `numpy.random.seed(42)`
- `torch.manual_seed(42)`
- `torch.cuda.manual_seed_all(42)` when CUDA is used

Also prefer deterministic settings when strict reproducibility is needed.

## 14. Notes
- Checkpoint files:
  - `artifacts/cache/training_cache.pt`
  - `artifacts/cache/training_cache_ml100k.pt`
- Legacy checkpoint loading is supported after module refactor to `src/`.
- Regenerate plots any time with:
  ```bash
  python -m src.visuals
  ```

## 15. Done Checklist
- [x] Python source organized under `src/`
- [x] Root CLI entry point (`main.py`)
- [x] One consolidated Markdown documentation file (`README.md`)
- [x] Unpinned dependency list in `requirements.txt`
- [x] Output folder naming aligned to `artifacts/ml100k_vs_ml1m`
