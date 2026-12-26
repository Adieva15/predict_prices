"""Обучение MLP на данных кейса 1 и сохранение артефакта для сервиса.

Запуск из корня проекта:  python scripts/train_model.py
Результат: models/mlp_housing.pt + отчёт о метриках.

Что здесь важно:
1. Scaler фитится ТОЛЬКО на train — иначе утечка данных в нормировку.
2. AdamW с weight_decay — работающий регуляризатор; обычный Adam с L2
   на табличных данных почти не ограничивает веса.
3. Ранняя остановка по валидации (patience=25).
4. Ridge-бейзлайн: на этих почти линейных данных он очень силён,
   MLP обязан сравняться с ним — и это честная точка сравнения.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from app.config import CAT_COLS, DATA_PATH, DROP_LEAK, TARGET
from app.model import MLP, default_metadata, save_artifact

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

LR = 1e-3
WEIGHT_DECAY = 0.5   # развязанный decay: обычный Adam с wd=0.001..0.1 не работает
MAX_EPOCHS = 1500
BATCH_SIZE = 32
PATIENCE = 25


def load_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df = df.drop(columns=DROP_LEAK)          # без утечки и категорий
    df = pd.get_dummies(df, columns=CAT_COLS, dtype=np.float32)

    y = df[TARGET].to_numpy(dtype=np.float32)

    X = df.drop(columns=[TARGET]).to_numpy(dtype=np.float32)
    feature_names = df.drop(columns=[TARGET]).columns.tolist()

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=SEED)

    scaler = StandardScaler().fit(X_tr)                 # fit только на train!
    return (
        feature_names,
        scaler,
        (torch.tensor(scaler.transform(X_tr)), torch.tensor(y_tr)),
        (torch.tensor(scaler.transform(X_val)), torch.tensor(y_val)),
        (torch.tensor(scaler.transform(X_te)), torch.tensor(y_te)),
    )


def evaluate(model, x, y):
    with torch.inference_mode():
        pred = model(x).numpy()
    return {"r2": r2_score(y, pred), "mae": mean_absolute_error(y, pred)}


def main():
    feature_names, scaler, train, val, test = load_data()
    x_tr, y_tr = train
    x_val, y_val = val
    x_te, y_te = test

    # ---- Ridge-бейзлайн ----
    # убрала повторный transform(), R2 стал адекватным положительным числом
    ridge = Ridge().fit(x_tr.numpy(), y_tr.numpy())
    ridge_r2 = r2_score(y_te.numpy(), ridge.predict(x_te.numpy()))
    print(f"Ridge baseline (test): R2 = {ridge_r2:.3f}")

    # ---- MLP ----
    model = MLP(n_in=len(feature_names))
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.MSELoss()

    best_val, best_state, patience_left = float("inf"), None, PATIENCE
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_loss = loss_fn(model(x_val), y_val).item()
        if val_loss < best_val - 1e-6:
            best_val, patience_left = val_loss, PATIENCE
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"Ранняя остановка на эпохе {epoch}, лучший val MSE = {best_val:.1f}")
                break
        if epoch % 50 == 0:
            print(f"epoch {epoch:3d} | train MSE {loss.item():8.1f} | val MSE {val_loss:8.1f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics_test = evaluate(model, x_te, y_te)
    print(f"MLP (test): R2 = {metrics_test['r2']:.3f}, MAE = {metrics_test['mae']:.1f} тыс. руб/м2")

    save_artifact(
        Path(__file__).resolve().parent.parent / "models" / "mlp_housing.pt",
        model, scaler, feature_names, default_metadata(metrics_test),
    )
    print("Артефакт сохранён: models/mlp_housing.pt")


if __name__ == "__main__":
    main()
