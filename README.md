# Hour Detective

Predicts `hours_spent` for software projects using a 5-model ensemble (LightGBM, HistGradientBoosting, Ridge, CatBoost, and XGBoost) trained on `data/train.csv` in log-space (`log1p`) and clipped to `[0.0, 140.7]`.

## Usage

Place `test.csv` in the repository root alongside `predict.py` and run:

```bash
python predict.py
