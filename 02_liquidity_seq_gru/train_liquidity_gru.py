"""
Projet 02 - Multivariate Liquidity Cashflow Forecasting (ALM / Tresorerie, M MAD)
Architecture : PyTorch 2-Layer GRU + Known Future Calendar + Joint Pinball Loss + CQR
Baselines    : Seasonal Naive (lag 5 business days), Lag Ridge, XGBoost Quantile
Discipline   : Causal forward-fill imputation, strict temporal split (no shuffling),
               Random-Shuffle Window Leakage diagnostic, probabilistic metrics
               (Pinball Loss, PICP_80, MPIW_80, Winkler_80), MLflow tracking.
"""

from __future__ import annotations

import copy
import os
import random
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Config & Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
SEQ_LEN = 20  # 20 business days (~4 weeks)
QUANTILES = [0.10, 0.50, 0.90]
ALPHA = 0.20  # Target coverage = 80% for [P10, P90]

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROC_DIR = PROJECT_DIR / "data" / "processed"
OUT_DIR = PROJECT_DIR / "outputs"
for d in (RAW_DIR, PROC_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

TRACKING_URI = "sqlite:///" + (ROOT_DIR / "mlflow.db").resolve().as_posix()
EXPERIMENT_NAME = "02_liquidity_seq_gru"

BASE_NUM_COLS = [
    "net_cashflow_m_mad",
    "deposit_inflow_m_mad",
    "loan_disbursement_m_mad",
    "interbank_rate_pct",
    "reserve_surplus_m_mad",
    "fx_flow_m_mad",
]
CAL_COLS = [
    "dow_sin",
    "dow_cos",
    "dom_sin",
    "dom_cos",
    "doy_sin",
    "doy_cos",
    "is_eom_window",
    "is_tax_window",
]
SEQ_COLS = BASE_NUM_COLS + [
    "dow_sin",
    "dow_cos",
    "dom_sin",
    "dom_cos",
    "is_eom_window",
    "is_tax_window",
]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# 1. Synthetic Moroccan Bank Treasury Daily Cashflow Generator (Business Days)
# ---------------------------------------------------------------------------
def generate_raw_liquidity_data() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2019-01-01", "2026-11-30")
    n = len(dates)

    dow = dates.day_of_week.to_numpy()
    dom = dates.day.to_numpy()
    doy = dates.day_of_year.to_numpy()
    years_float = dates.year.to_numpy() + (doy - 1) / 365.25

    is_eom = ((dom >= 25) | (dom <= 3)).astype(np.float32)
    is_tax = ((dom >= 14) & (dom <= 20)).astype(np.float32)

    # Weekly clearing pattern (Friday withdrawals, Monday rebound)
    dow_effect = np.array([18.0, 4.0, -3.0, -6.0, -24.0])[dow]
    # Annual seasonality (summer cash demand, year-end squeeze)
    annual_effect = -14.0 * np.sin(2.0 * np.pi * (doy - 120) / 365.25) - 18.0 * np.exp(
        -0.5 * ((doy - 355) / 14.0) ** 2
    )
    # Stylized Bank Al-Maghrib policy rate regime
    base_rate = np.where(
        years_float < 2020.4, 2.25,
        np.where(
            years_float < 2022.75, 1.50,
            np.where(
                years_float < 2023.25, 2.50,
                np.where(
                    years_float < 2024.50, 3.00,
                    np.where(years_float < 2025.25, 2.75, 2.25),
                ),
            ),
        ),
    )

    net_cf = np.zeros(n, dtype=np.float64)
    interbank_rate = np.zeros(n, dtype=np.float64)
    reserve_surplus = np.zeros(n, dtype=np.float64)
    fx_flow = np.zeros(n, dtype=np.float64)
    sigma_state = np.zeros(n, dtype=np.float64)
    shock_prev = 0.0
    sigma_state[0] = 22.0
    reserve_surplus[0] = 120.0
    interbank_rate[0] = base_rate[0]

    for t in range(n):
        # Volatility clustering (high variance during EOM, stress shocks & mild 2026 drift)
        macro_stress = 1.0 if ((2020.2 <= years_float[t] <= 2020.6) or (2023.0 <= years_float[t] <= 2023.6)) else 0.0
        vol_drift = 1.15 if years_float[t] >= 2026.0 else 1.0
        if t > 0:
            sigma_state[t] = np.clip(
                10.0 + 0.68 * sigma_state[t - 1] + 0.16 * abs(shock_prev) + 12.0 * is_eom[t] + 10.0 * macro_stress,
                14.0,
                95.0,
            ) * (0.98 + 0.02 * vol_drift)

        fx_flow[t] = rng.normal(0.0, 28.0) + (18.0 if (is_eom[t] == 1 and t % 4 == 0) else 0.0)

        if t > 0:
            reserve_surplus[t] = (
                0.86 * reserve_surplus[t - 1]
                + 0.14 * (140.0 - 55.0 * (base_rate[t] - 2.0) - 45.0 * macro_stress)
                + 0.25 * net_cf[t - 1]
                + rng.normal(0.0, 14.0)
            )
            spread = 0.08 * macro_stress - 0.0012 * (reserve_surplus[t - 1] - 120.0) + 0.05 * is_eom[t]
            interbank_rate[t] = np.clip(base_rate[t] + spread + rng.normal(0.0, 0.025), 1.25, 4.20)

        y_lag1 = net_cf[t - 1] if t >= 1 else 0.0
        y_lag2 = net_cf[t - 2] if t >= 2 else 0.0
        y_lag5 = net_cf[t - 5] if t >= 5 else 0.0
        lag5_mean = float(np.mean(net_cf[max(0, t - 5) : t])) if t > 0 else 0.0
        rate_prev = interbank_rate[t - 1] if t > 0 else base_rate[t]
        res_prev = reserve_surplus[t - 1] if t > 0 else 120.0
        fx_prev = fx_flow[t - 1] if t > 0 else 0.0

        # Non-linear liquidity dynamics: EOM payroll drain, tax wave, rate/reserve regime
        eom_effect = -68.0 * is_eom[t] * (1.0 + 0.35 * max(0.0, rate_prev - 2.2))
        tax_effect = -36.0 * is_tax[t]
        regime_nl = -12.0 * np.tanh((res_prev - 80.0) / 70.0) + 0.28 * fx_prev - 18.0 * macro_stress
        rebound_nl = -0.35 * lag5_mean if lag5_mean < -35.0 else -0.08 * lag5_mean

        mu_t = (
            dow_effect[t]
            + annual_effect[t]
            + eom_effect
            + tax_effect
            + 0.36 * y_lag1
            - 0.20 * y_lag2
            + 0.16 * y_lag5
            + rebound_nl
            + regime_nl
        )
        eps = rng.normal(0.0, 1.0)
        shock_prev = sigma_state[t] * eps
        net_cf[t] = mu_t + shock_prev

    # Realistic gross flows summing up loosely to net cashflow
    loan_disb = np.clip(180.0 - 0.55 * net_cf + 25.0 * is_eom + rng.normal(0.0, 18.0, size=n), 60.0, 420.0)
    dep_inflow = np.clip(loan_disb + net_cf + rng.normal(0.0, 8.0, size=n), 40.0, 500.0)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "net_cashflow_m_mad": np.round(net_cf, 2),
        "deposit_inflow_m_mad": np.round(dep_inflow, 2),
        "loan_disbursement_m_mad": np.round(loan_disb, 2),
        "interbank_rate_pct": np.round(interbank_rate, 3),
        "reserve_surplus_m_mad": np.round(reserve_surplus, 2),
        "fx_flow_m_mad": np.round(fx_flow, 2),
    })

    # Inject missing values in exogenous feeds (~2.5%) - must use causal ffill!
    for col in ("interbank_rate_pct", "deposit_inflow_m_mad", "fx_flow_m_mad"):
        miss_mask = rng.random(n) < 0.025
        miss_mask[0] = False
        df.loc[miss_mask, col] = np.nan

    # Inject duplicate dates & scramble order to test strict sorting + dedup
    dup_idx = rng.choice(n, size=15, replace=False)
    df_raw = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    df_raw = df_raw.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df_raw


def clean_and_add_calendar(df_raw: pd.DataFrame, train_end_date: pd.Timestamp | None = None) -> pd.DataFrame:
    df = df_raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    # STRICT causal imputation: forward-fill only (NEVER backward-fill future rates!)
    df[BASE_NUM_COLS] = df[BASE_NUM_COLS].ffill()
    if train_end_date is not None:
        tr_medians = df.loc[df["date"] <= train_end_date, BASE_NUM_COLS].median()
    else:
        tr_medians = df[BASE_NUM_COLS].median()
    df[BASE_NUM_COLS] = df[BASE_NUM_COLS].fillna(tr_medians)

    dow = df["date"].dt.day_of_week.to_numpy(dtype=np.float32)
    dom = df["date"].dt.day.to_numpy(dtype=np.float32)
    doy = df["date"].dt.day_of_year.to_numpy(dtype=np.float32)

    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    df["dom_sin"] = np.sin(2.0 * np.pi * (dom - 1.0) / 31.0)
    df["dom_cos"] = np.cos(2.0 * np.pi * (dom - 1.0) / 31.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    df["is_eom_window"] = ((dom >= 25) | (dom <= 3)).astype(np.float32)
    df["is_tax_window"] = ((dom >= 14) & (dom <= 20)).astype(np.float32)
    return df


# ---------------------------------------------------------------------------
# 2. Causal Sequence & Tabular Lag Builders
# ---------------------------------------------------------------------------
def build_windows(df: pd.DataFrame, seq_len: int = SEQ_LEN):
    seq_arr = df[SEQ_COLS].to_numpy(dtype=np.float32)
    cal_arr = df[CAL_COLS].to_numpy(dtype=np.float32)
    y_arr = df["net_cashflow_m_mad"].to_numpy(dtype=np.float32)
    dates = df["date"].to_numpy()
    is_eom = df["is_eom_window"].to_numpy(dtype=np.int64)

    y_hist_cols = [
        "net_cashflow_m_mad", "deposit_inflow_m_mad", "loan_disbursement_m_mad",
        "interbank_rate_pct", "reserve_surplus_m_mad", "fx_flow_m_mad",
    ]
    raw_exog = df[y_hist_cols].to_numpy(dtype=np.float32)

    x_seq_list, x_cal_list, x_tab_list, y_list, d_list, naive5_list, eom_list = [], [], [], [], [], [], []
    for t in range(seq_len, len(df)):
        hist_y = y_arr[t - seq_len : t]
        lags = [y_arr[t - k] for k in (1, 2, 3, 4, 5, 10, 15, 20)]
        roll_stats = [
            float(np.mean(hist_y[-5:])),
            float(np.std(hist_y[-5:])),
            float(np.mean(hist_y)),
            float(np.std(hist_y)),
            float(np.mean(np.abs(hist_y[-5:]))),
            float(np.max(np.abs(hist_y[-10:]))),
        ]
        last_exog = raw_exog[t - 1, 1:].tolist()
        mean5_exog = np.mean(raw_exog[t - 5 : t, 1:], axis=0).tolist()
        cal_t = cal_arr[t].tolist()

        x_seq_list.append(seq_arr[t - seq_len : t])
        x_cal_list.append(cal_arr[t])
        x_tab_list.append(lags + roll_stats + last_exog + mean5_exog + cal_t)
        y_list.append(y_arr[t])
        d_list.append(dates[t])
        naive5_list.append(y_arr[t - 5])
        eom_list.append(is_eom[t])

    return (
        np.stack(x_seq_list),
        np.stack(x_cal_list),
        np.asarray(x_tab_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(d_list),
        np.asarray(naive5_list, dtype=np.float32),
        np.asarray(eom_list, dtype=np.int64),
    )


def apply_seq_scaler(x_seq: np.ndarray, scaler: RobustScaler) -> np.ndarray:
    n, s, f = x_seq.shape
    return scaler.transform(x_seq.reshape(-1, f)).reshape(n, s, f).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Probabilistic & Point Forecast Metrics
# ---------------------------------------------------------------------------
def enforce_quantile_order(preds_q: np.ndarray) -> np.ndarray:
    return np.sort(preds_q, axis=1)


def pinball_loss_np(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def winkler_score_np(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = ALPHA) -> float:
    width = hi - lo
    below = np.maximum(lo - y_true, 0.0)
    above = np.maximum(y_true - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def cqr_adjust(
    p_val_q: np.ndarray, y_val: np.ndarray, p_test_q: np.ndarray, alpha: float = ALPHA
) -> tuple[np.ndarray, float]:
    """Conformalized Quantile Regression offset fitted ONLY on Validation set."""
    scores = np.maximum(p_val_q[:, 0] - y_val, y_val - p_val_q[:, 2])
    n_val = len(y_val)
    q_level = min(1.0, (1.0 - alpha) * (n_val + 1.0) / n_val)
    q_hat = float(np.quantile(scores, q_level))

    adj = p_test_q.copy()
    adj[:, 0] = np.minimum(p_test_q[:, 0] - q_hat, p_test_q[:, 1])
    adj[:, 2] = np.maximum(p_test_q[:, 2] + q_hat, p_test_q[:, 1])
    return adj, q_hat


def evaluate_forecast(
    name: str,
    y_true: np.ndarray,
    preds_q: np.ndarray,
    tail_thr: float,
    eom_mask: np.ndarray,
    split_tag: str = "TEMPORAL_OOT",
) -> dict:
    q = enforce_quantile_order(np.asarray(preds_q, dtype=np.float64))
    y = np.asarray(y_true, dtype=np.float64)
    lo, med, hi = q[:, 0], q[:, 1], q[:, 2]

    pb10 = pinball_loss_np(y, lo, 0.10)
    pb50 = pinball_loss_np(y, med, 0.50)
    pb90 = pinball_loss_np(y, hi, 0.90)
    tail_mask = np.abs(y) >= tail_thr
    eom_bool = eom_mask == 1

    return {
        "model": name,
        "split": split_tag,
        "mae_m_mad": round(float(mean_absolute_error(y, med)), 2),
        "rmse_m_mad": round(float(root_mean_squared_error(y, med)), 2),
        "tail_mae_m_mad": round(float(mean_absolute_error(y[tail_mask], med[tail_mask])), 2) if tail_mask.any() else np.nan,
        "eom_mae_m_mad": round(float(mean_absolute_error(y[eom_bool], med[eom_bool])), 2) if eom_bool.any() else np.nan,
        "pinball_mean": round((pb10 + pb50 + pb90) / 3.0, 2),
        "picp_80_pct": round(float(np.mean((y >= lo) & (y <= hi)) * 100.0), 2),
        "mpiw_80_m_mad": round(float(np.mean(hi - lo)), 2),
        "winkler_80": round(winkler_score_np(y, lo, hi, ALPHA), 2),
    }


# ---------------------------------------------------------------------------
# 4. PyTorch GRU Multi-Quantile Model
# ---------------------------------------------------------------------------
class LiquidityGRU(nn.Module):
    def __init__(
        self,
        n_seq_features: int,
        n_cal_features: int,
        hidden_size: int = 48,
        num_layers: int = 2,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_seq_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + n_cal_features, 48),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(48, len(QUANTILES)),
        )

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_seq)
        h_last = self.norm(out[:, -1, :])
        combined = torch.cat([h_last, x_cal], dim=1)
        return self.head(combined)


def joint_pinball_loss(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target_col = target.unsqueeze(-1)
    total = 0.0
    for idx, q in enumerate(QUANTILES):
        err = target_col[:, 0] - preds[:, idx]
        total = total + torch.maximum(q * err, (q - 1.0) * err).mean()
    return total / len(QUANTILES)


def predict_gru(
    model: nn.Module,
    x_seq: np.ndarray,
    x_cal: np.ndarray,
    y_mean: float,
    y_std: float,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_seq), batch_size):
            bs = torch.tensor(x_seq[i : i + batch_size], dtype=torch.float32)
            bc = torch.tensor(x_cal[i : i + batch_size], dtype=torch.float32)
            preds.append(model(bs, bc).cpu().numpy())
    out_scaled = np.concatenate(preds, axis=0)
    return enforce_quantile_order(out_scaled * y_std + y_mean)


def train_gru_model(
    x_seq_tr: np.ndarray,
    x_cal_tr: np.ndarray,
    y_tr: np.ndarray,
    x_seq_va: np.ndarray,
    x_cal_va: np.ndarray,
    y_va: np.ndarray,
    max_epochs: int = 60,
    patience: int = 12,
    seed: int = SEED,
) -> tuple[LiquidityGRU, pd.DataFrame, int, float, float]:
    seed_everything(seed)
    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr) + 1e-6)
    y_tr_s = ((y_tr - y_mean) / y_std).astype(np.float32)
    y_va_s = ((y_va - y_mean) / y_std).astype(np.float32)

    ds_tr = TensorDataset(
        torch.tensor(x_seq_tr, dtype=torch.float32),
        torch.tensor(x_cal_tr, dtype=torch.float32),
        torch.tensor(y_tr_s, dtype=torch.float32),
    )
    loader_tr = DataLoader(ds_tr, batch_size=64, shuffle=True, drop_last=False)

    model = LiquidityGRU(
        n_seq_features=x_seq_tr.shape[2],
        n_cal_features=x_cal_tr.shape[1],
        hidden_size=48,
        num_layers=2,
        dropout=0.22,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    hist = []

    xv_s = torch.tensor(x_seq_va, dtype=torch.float32)
    xv_c = torch.tensor(x_cal_va, dtype=torch.float32)
    yv_t = torch.tensor(y_va_s, dtype=torch.float32)

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_acc = 0.0
        n_b = 0
        for bs, bc, by in loader_tr:
            optimizer.zero_grad()
            out = model(bs, bc)
            loss = joint_pinball_loss(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_loss_acc += float(loss.item())
            n_b += 1

        model.eval()
        with torch.no_grad():
            va_out = model(xv_s, xv_c)
            va_loss = float(joint_pinball_loss(va_out, yv_t).item())
            va_real = enforce_quantile_order(va_out.cpu().numpy() * y_std + y_mean)
        va_mae = float(mean_absolute_error(y_va, va_real[:, 1]))
        va_picp = float(np.mean((y_va >= va_real[:, 0]) & (y_va <= va_real[:, 2])) * 100.0)
        scheduler.step(va_loss)

        hist.append({
            "epoch": epoch,
            "train_pinball_scaled": round(tr_loss_acc / max(n_b, 1), 5),
            "val_pinball_scaled": round(va_loss, 5),
            "val_mae_m_mad": round(va_mae, 2),
            "val_picp_80_pct": round(va_picp, 2),
            "lr": float(optimizer.param_groups[0]["lr"]),
        })

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best_epoch, y_mean, y_std


# ---------------------------------------------------------------------------
# 5. Visualization Suite
# ---------------------------------------------------------------------------
def plot_training_curves(hist_df: pd.DataFrame, best_epoch: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(hist_df["epoch"], hist_df["train_pinball_scaled"], lw=2, label="Train Pinball (scaled)")
    axes[0].plot(hist_df["epoch"], hist_df["val_pinball_scaled"], lw=2, label="Val Pinball (scaled)")
    axes[0].axvline(best_epoch, color="crimson", ls="--", lw=1.4, label=f"Best epoch ({best_epoch})")
    axes[0].set_title("PyTorch GRU - Convergence Pinball Loss (OOT)")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(hist_df["epoch"], hist_df["val_mae_m_mad"], lw=2, color="#1f77b4", label="Val MAE P50 (M MAD)")
    ax2 = axes[1].twinx()
    ax2.plot(hist_df["epoch"], hist_df["val_picp_80_pct"], lw=1.8, ls="-.", color="#ff7f0e", label="Val PICP_80 (%)")
    ax2.axhline(80.0, color="#ff7f0e", ls=":", lw=1.2, alpha=0.8)
    axes[1].axvline(best_epoch, color="crimson", ls="--", lw=1.4)
    axes[1].set_title("Erreur P50 & Couverture P10-P90 (Val)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (M MAD)", color="#1f77b4")
    ax2.set_ylabel("Couverture (%)", color="#ff7f0e")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_forecast_fan(
    dates_te: np.ndarray,
    y_te: np.ndarray,
    gru_cqr: np.ndarray,
    xgb_q: np.ndarray,
    path: Path,
    window: int = 95,
) -> None:
    d_sub = pd.to_datetime(dates_te[-window:])
    y_sub = y_te[-window:]
    g_sub = gru_cqr[-window:]
    x_sub = xgb_q[-window:]
    outside = (y_sub < g_sub[:, 0]) | (y_sub > g_sub[:, 2])

    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.fill_between(d_sub, g_sub[:, 0], g_sub[:, 2], color="#2b6cb0", alpha=0.20, label="GRU + CQR Bande P10-P90")
    ax.plot(d_sub, y_sub, color="#1a202c", lw=1.5, label="Reel (net_cashflow_m_mad)")
    ax.plot(d_sub, g_sub[:, 1], color="#2b6cb0", lw=1.7, ls="-", label="GRU P50")
    ax.plot(d_sub, x_sub[:, 1], color="#dd6b20", lw=1.3, ls="--", alpha=0.85, label="XGBoost P50")
    ax.scatter(d_sub[outside], y_sub[outside], color="crimson", s=24, zorder=5, label=f"Hors bande ({outside.sum()}/{window} j)")
    ax.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
    ax.set_title(f"Prevision de liquidite bancaire J+1 ({window} derniers jours OOT Test, M MAD)")
    ax.set_ylabel("Flux net quotidien (M MAD)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_interval_diagnostics(metrics_df: pd.DataFrame, path: Path) -> None:
    clean_df = metrics_df[metrics_df["split"] == "TEMPORAL_OOT"].copy()
    x = np.arange(len(clean_df))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    axes[0].bar(x - w / 2, clean_df["mae_m_mad"], width=w, label="MAE globale")
    axes[0].bar(x + w / 2, clean_df["tail_mae_m_mad"], width=w, label="MAE jours extremes (Tail)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(clean_df["model"], rotation=24, ha="right", fontsize=8)
    axes[0].set_title("Precision ponctuelle P50 (M MAD)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, clean_df["pinball_mean"], width=w, color="#2f855a", label="Pinball moyen")
    axes[1].bar(x + w / 2, clean_df["winkler_80"] / 10.0, width=w, color="#c05621", label="Winkler_80 / 10")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(clean_df["model"], rotation=24, ha="right", fontsize=8)
    axes[1].set_title("Qualite probabiliste (plus bas = mieux)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].bar(x - w / 2, clean_df["picp_80_pct"], width=w, color="#2b6cb0", label="PICP_80 (%)")
    axes[2].axhline(80.0, color="crimson", ls="--", lw=1.4, label="Cible 80%")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(clean_df["model"], rotation=24, ha="right", fontsize=8)
    axes[2].set_ylim(0, 105)
    axes[2].set_title("Couverture bande P10-P90 vs cible 80%")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main End-to-End Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    seed_everything(SEED)
    print("=== Projet 02 : Multivariate Liquidity Forecasting (GRU Pinball + CQR) ===")
    print(f"Device: CPU | PyTorch: {torch.__version__} | Threads: {torch.get_num_threads()}")

    df_raw = generate_raw_liquidity_data()
    df_raw.to_csv(RAW_DIR / "treasury_cashflow_raw.csv", index=False)

    df_tmp = df_raw.copy()
    df_tmp["date"] = pd.to_datetime(df_tmp["date"])
    df_tmp = df_tmp.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    n_raw_unique = len(df_tmp)
    n_win_est = n_raw_unique - SEQ_LEN
    train_end_idx = SEQ_LEN + int(n_win_est * 0.70) - 1
    train_end_date = df_tmp.loc[train_end_idx, "date"]

    df_clean = clean_and_add_calendar(df_raw, train_end_date=train_end_date)
    df_clean.to_csv(PROC_DIR / "treasury_cashflow_clean.csv", index=False)
    print(f"Dataset: {len(df_raw)} raw -> {len(df_clean)} unique business days.")

    x_seq_all, x_cal_all, x_tab_all, y_all, dates_all, naive5_all, eom_all = build_windows(df_clean, SEQ_LEN)
    n_win = len(y_all)
    i_tr = int(n_win * 0.70)
    i_va = int(n_win * 0.85)

    y_tr, y_va, y_te = y_all[:i_tr], y_all[i_tr:i_va], y_all[i_va:]
    dates_te = dates_all[i_va:]
    eom_te = eom_all[i_va:]
    tail_thr = float(np.quantile(np.abs(y_tr), 0.85))

    print(
        f"Temporal Windows (seq_len={SEQ_LEN}) -> "
        f"Train: {i_tr} ({pd.Timestamp(dates_all[0]).date()}..{pd.Timestamp(dates_all[i_tr-1]).date()}) | "
        f"Val: {i_va - i_tr} ({pd.Timestamp(dates_all[i_tr]).date()}..{pd.Timestamp(dates_all[i_va-1]).date()}) | "
        f"Test: {n_win - i_va} ({pd.Timestamp(dates_all[i_va]).date()}..{pd.Timestamp(dates_all[-1]).date()})"
    )
    print(f"Tail stress threshold (85th pct of Train |y|): {tail_thr:.2f} M MAD")

    # Fit sequence scaler STRICTLY on Train raw rows (no future leakage)
    seq_scaler = RobustScaler()
    seq_scaler.fit(df_clean.iloc[: SEQ_LEN + i_tr][SEQ_COLS].to_numpy(dtype=np.float32))
    x_seq_tr = apply_seq_scaler(x_seq_all[:i_tr], seq_scaler)
    x_seq_va = apply_seq_scaler(x_seq_all[i_tr:i_va], seq_scaler)
    x_seq_te = apply_seq_scaler(x_seq_all[i_va:], seq_scaler)

    x_cal_tr, x_cal_va, x_cal_te = x_cal_all[:i_tr], x_cal_all[i_tr:i_va], x_cal_all[i_va:]

    tab_scaler = RobustScaler()
    x_tab_tr = tab_scaler.fit_transform(x_tab_all[:i_tr])
    x_tab_va = tab_scaler.transform(x_tab_all[i_tr:i_va])
    x_tab_te = tab_scaler.transform(x_tab_all[i_va:])

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    all_metrics: list[dict] = []

    # (A) Diagnostic: Random-Shuffle Window Leakage Trap
    idx_all = np.arange(n_win)
    idx_s_tr, idx_s_te = train_test_split(idx_all, test_size=0.15, shuffle=True, random_state=SEED)
    idx_s_tr, idx_s_va = train_test_split(idx_s_tr, test_size=0.176, shuffle=True, random_state=SEED)

    lk_scaler = RobustScaler()
    _, _, sf = x_seq_all[idx_s_tr].shape
    lk_scaler.fit(x_seq_all[idx_s_tr].reshape(-1, sf))
    lk_model, _, lk_ep, lk_ym, lk_ys = train_gru_model(
        apply_seq_scaler(x_seq_all[idx_s_tr], lk_scaler), x_cal_all[idx_s_tr], y_all[idx_s_tr],
        apply_seq_scaler(x_seq_all[idx_s_va], lk_scaler), x_cal_all[idx_s_va], y_all[idx_s_va],
        max_epochs=35, patience=8, seed=SEED,
    )
    lk_preds_te = predict_gru(lk_model, apply_seq_scaler(x_seq_all[idx_s_te], lk_scaler), x_cal_all[idx_s_te], lk_ym, lk_ys)
    m_lk = evaluate_forecast(
        "Diagnostic_Shuffle_GRU", y_all[idx_s_te], lk_preds_te,
        tail_thr=float(np.quantile(np.abs(y_all[idx_s_tr]), 0.85)),
        eom_mask=eom_all[idx_s_te],
        split_tag="RANDOM_SHUFFLE_LEAK",
    )
    all_metrics.append(m_lk)
    with mlflow.start_run(run_name="Diagnostic_Shuffle_GRU"):
        mlflow.log_params({"model": "gru_random_shuffle_leak", "best_epoch": lk_ep})
        mlflow.log_metrics({k: v for k, v in m_lk.items() if isinstance(v, (int, float))})

    # (B) Baseline 1: Seasonal Naive (Lag 5 business days + Val quantiles)
    n5_va, n5_te = naive5_all[i_tr:i_va], naive5_all[i_va:]
    va_res_n5 = y_va - n5_va
    q10_r, q90_r = float(np.quantile(va_res_n5, 0.10)), float(np.quantile(va_res_n5, 0.90))
    preds_naive_te = np.column_stack([n5_te + q10_r, n5_te, n5_te + q90_r])
    m_naive = evaluate_forecast("Baseline_SeasonalNaive5", y_te, preds_naive_te, tail_thr, eom_te)
    all_metrics.append(m_naive)
    with mlflow.start_run(run_name="Baseline_SeasonalNaive5"):
        mlflow.log_params({"model": "seasonal_naive_lag5", "val_q10_res": round(q10_r, 2), "val_q90_res": round(q90_r, 2)})
        mlflow.log_metrics({k: v for k, v in m_naive.items() if isinstance(v, (int, float))})

    # (C) Baseline 2: Lag Ridge + Val residual quantiles
    ridge = Ridge(alpha=5.0)
    ridge.fit(x_tab_tr, y_tr)
    r_va = ridge.predict(x_tab_va)
    r_te = ridge.predict(x_tab_te)
    va_res_r = y_va - r_va
    q10_rr, q90_rr = float(np.quantile(va_res_r, 0.10)), float(np.quantile(va_res_r, 0.90))
    preds_ridge_te = np.column_stack([r_te + q10_rr, r_te, r_te + q90_rr])
    m_ridge = evaluate_forecast("Baseline_LagRidge", y_te, preds_ridge_te, tail_thr, eom_te)
    all_metrics.append(m_ridge)
    with mlflow.start_run(run_name="Baseline_LagRidge"):
        mlflow.log_params({"model": "lag_ridge", "alpha": 5.0, "n_tab_features": x_tab_tr.shape[1]})
        mlflow.log_metrics({k: v for k, v in m_ridge.items() if isinstance(v, (int, float))})

    # (D) Baseline 3: XGBoost Quantile Regressor (P10 / P50 / P90)
    xgb_va_cols, xgb_te_cols = [], []
    for q in QUANTILES:
        xm = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            n_estimators=450,
            learning_rate=0.035,
            max_depth=4,
            min_child_weight=8,
            subsample=0.82,
            colsample_bytree=0.82,
            reg_lambda=3.0,
            early_stopping_rounds=30,
            random_state=SEED,
            n_jobs=4,
        )
        xm.fit(x_tab_tr, y_tr, eval_set=[(x_tab_va, y_va)], verbose=False)
        xgb_va_cols.append(xm.predict(x_tab_va))
        xgb_te_cols.append(xm.predict(x_tab_te))

    xgb_va_q = enforce_quantile_order(np.column_stack(xgb_va_cols))
    xgb_te_q = enforce_quantile_order(np.column_stack(xgb_te_cols))
    m_xgb = evaluate_forecast("Baseline_XGB_Quantile", y_te, xgb_te_q, tail_thr, eom_te)
    all_metrics.append(m_xgb)
    with mlflow.start_run(run_name="Baseline_XGB_Quantile"):
        mlflow.log_params({"model": "xgboost_quantile", "max_depth": 4, "n_tab_features": x_tab_tr.shape[1]})
        mlflow.log_metrics({k: v for k, v in m_xgb.items() if isinstance(v, (int, float))})

    # (E) PyTorch 2-Layer GRU Multi-Quantile (Raw & CQR)
    gru_model, hist_df, best_ep, y_mean, y_std = train_gru_model(
        x_seq_tr, x_cal_tr, y_tr,
        x_seq_va, x_cal_va, y_va,
        max_epochs=60, patience=12, seed=SEED,
    )
    torch.save(gru_model.state_dict(), OUT_DIR / "best_liquidity_gru.pt")
    hist_df.to_csv(OUT_DIR / "gru_training_history.csv", index=False)

    gru_va_q = predict_gru(gru_model, x_seq_va, x_cal_va, y_mean, y_std)
    gru_te_q = predict_gru(gru_model, x_seq_te, x_cal_te, y_mean, y_std)

    m_gru = evaluate_forecast("PyTorch_GRU_Raw", y_te, gru_te_q, tail_thr, eom_te)
    all_metrics.append(m_gru)
    with mlflow.start_run(run_name="PyTorch_GRU_Raw"):
        mlflow.log_params({
            "model": "pytorch_gru_2layer_pinball", "seq_len": SEQ_LEN,
            "hidden_size": 48, "best_epoch": best_ep, "epochs_run": len(hist_df),
        })
        mlflow.log_metrics({k: v for k, v in m_gru.items() if isinstance(v, (int, float))})

    gru_te_cqr, q_hat = cqr_adjust(gru_va_q, y_va, gru_te_q, ALPHA)
    m_gru_cqr = evaluate_forecast("PyTorch_GRU_CQR", y_te, gru_te_cqr, tail_thr, eom_te)
    all_metrics.append(m_gru_cqr)
    with mlflow.start_run(run_name="PyTorch_GRU_CQR"):
        mlflow.log_params({"model": "pytorch_gru_cqr", "cqr_offset_m_mad": round(q_hat, 3)})
        mlflow.log_metrics({k: v for k, v in m_gru_cqr.items() if isinstance(v, (int, float))})

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUT_DIR / "liquidity_model_comparison.csv", index=False)

    fc_df = pd.DataFrame({
        "date": pd.to_datetime(dates_te).strftime("%Y-%m-%d"),
        "actual_m_mad": np.round(y_te, 2),
        "is_eom_window": eom_te,
        "ridge_p50": np.round(preds_ridge_te[:, 1], 2),
        "xgb_p10": np.round(xgb_te_q[:, 0], 2),
        "xgb_p50": np.round(xgb_te_q[:, 1], 2),
        "xgb_p90": np.round(xgb_te_q[:, 2], 2),
        "gru_p10_cqr": np.round(gru_te_cqr[:, 0], 2),
        "gru_p50": np.round(gru_te_cqr[:, 1], 2),
        "gru_p90_cqr": np.round(gru_te_cqr[:, 2], 2),
    })
    fc_df.to_csv(OUT_DIR / "test_forecasts_p10_p50_p90.csv", index=False)

    f1 = OUT_DIR / "01_gru_training_curves.png"
    f2 = OUT_DIR / "02_liquidity_forecast_fan.png"
    f3 = OUT_DIR / "03_interval_diagnostics.png"
    plot_training_curves(hist_df, best_ep, f1)
    plot_forecast_fan(dates_te, y_te, gru_te_cqr, xgb_te_q, f2, window=95)
    plot_interval_diagnostics(metrics_df, f3)

    with mlflow.start_run(run_name="Summary_Report_And_Plots"):
        mlflow.log_params({
            "best_gru_epoch": best_ep,
            "cqr_offset_m_mad": round(q_hat, 3),
            "tail_thr_m_mad": round(tail_thr, 2),
        })
        for p in (
            OUT_DIR / "liquidity_model_comparison.csv",
            OUT_DIR / "test_forecasts_p10_p50_p90.csv",
            f1, f2, f3,
        ):
            mlflow.log_artifact(str(p))

    print("\n--- OOT Test Metrics Comparison (M MAD) ---")
    print(metrics_df.to_string(index=False))
    print(f"\nGRU best epoch: {best_ep}/{len(hist_df)} | CQR Offset q_hat = {q_hat:+.2f} M MAD")
    print(f"MLflow runs logged to: {TRACKING_URI} (experiment: {EXPERIMENT_NAME})")
    print(f"Outputs saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()