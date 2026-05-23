# Movie Recommender DL

## Tổng quan
Project gợi ý phim bằng sequence model (RNN/LSTM/GRU), có thêm demo Streamlit và script tạo biểu đồ so sánh ML-100K vs ML-1M.

## Cấu trúc mới
- `main.py`: CLI menu ở thư mục gốc để chạy các tác vụ chính.
- `src/`: toàn bộ mã Python của project.
- `results/ml100k_vs_ml1m/`: ảnh + CSV so sánh (đổi từ `exports/comparison_ml100k_vs_ml1m`).
- `data/`: dữ liệu MovieLens.
- `Report_and_Demo.ipynb`, `Report_and_Demo_ml100k.ipynb`: notebook demo/phân tích.

## Setup với `.venv`
Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Cách chạy
Chạy menu CLI:

```bash
python main.py
```

Menu hiện có:
1. Generate comparison visuals (`src/generate_comparison_visuals.py`)
2. Content-based recommender smoke test (`src/recs.py`)
3. Launch Streamlit app (`src/streamlit_app.py`)
4. Run all (1 + 2)

## Ghi chú
- File cache: `training_cache.pt`, `training_cache_ml100k.pt`.
- Nếu muốn tạo lại toàn bộ biểu đồ, chạy menu option 1 hoặc:

```bash
python -m src.generate_comparison_visuals
```
