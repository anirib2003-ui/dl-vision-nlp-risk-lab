"""
Projet 01 - Tabular Deep Learning for Credit PD (IFRS 9 / MAD)
Architecture : PyTorch Entity Embeddings + Residual MLP + Temperature Scaling
Baselines    : Logistic Regression (Scorecard) & XGBoost
Discipline   : Strict temporal triple split (OOT), anti-leakage diagnostic,
               calibration (Brier / ECE), SHAP vs Permutation importance, MLflow.
"""

from __future__ import annotations

import copy
import os
import random
import sys
from pathlib import Path

# Prevent console encoding issues on Windows and avoid CPU thread thrashing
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
from scipy.optimize import minimize_scalar
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Paths & Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROC_DIR = PROJECT_DIR / "data" / "processed"
OUT_DIR = PROJECT_DIR / "outputs"
for d in (RAW_DIR, PROC_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

TRACKING_URI = "sqlite:///" + (ROOT_DIR / "mlflow.db").resolve().as_posix()
EXPERIMENT_NAME = "01_tabular_nn_credit_pd"

RAW_NUM_COLS = [
    "loan_amount_mad",
    "revenue_mad",
    "ebitda_margin",
    "debt_to_equity",
    "current_ratio",
    "dscr",
    "company_age_years",
    "past_incidents_12m",
    "credit_util_pct",
    "dso_days",
    "policy_rate_pct",
]
ENG_NUM_COLS = [
    "log_loan_amount_mad",
    "log_revenue_mad",
    "loan_to_revenue",
]
NUM_MODEL_COLS = RAW_NUM_COLS + ENG_NUM_COLS

CAT_COLS = [
    "sector",
    "region",
    "legal_form",
    "facility_type",
    "collateral_type",
    "bank_relationship",
]

LEAK_NUM_COLS = ["post_orig_dpd_90_days", "post_orig_restructured"]
LEAK_CAT_COLS = ["collection_tier_assigned"]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# 1. Synthetic Moroccan Corporate / SME Credit Dataset (with real dirtiness)
# ---------------------------------------------------------------------------
def generate_raw_dataset(n_unique: int = 8400, n_dups: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    sectors = [
        "BTP", "Immobilier", "Agroalimentaire", "Textile", "Commerce",
        "Transport", "Tourisme", "IT_Services", "Industrie",
    ]
    sector_probs = [0.14, 0.10, 0.14, 0.08, 0.18, 0.10, 0.08, 0.08, 0.10]
    sector_risk = {
        "BTP": 0.65, "Immobilier": 0.55, "Tourisme": 0.40, "Textile": 0.35,
        "Transport": 0.15, "Commerce": 0.05, "Industrie": -0.10,
        "Agroalimentaire": -0.45, "IT_Services": -0.60,
    }

    regions = [
        "Casablanca-Settat", "Rabat-Sale-Kenitra", "Tanger-Tetouan",
        "Marrakech-Safi", "Souss-Massa", "Fes-Meknes", "Oriental",
    ]
    region_probs = [0.34, 0.18, 0.14, 0.11, 0.09, 0.08, 0.06]
    region_risk = {
        "Casablanca-Settat": -0.15, "Rabat-Sale-Kenitra": -0.10,
        "Tanger-Tetouan": 0.00, "Souss-Massa": 0.08, "Marrakech-Safi": 0.12,
        "Fes-Meknes": 0.20, "Oriental": 0.28,
    }

    legal_forms = ["SARL", "SA", "SARL_AU", "SNC"]
    legal_probs = [0.58, 0.18, 0.18, 0.06]
    legal_risk = {"SA": -0.25, "SARL": 0.00, "SARL_AU": 0.25, "SNC": 0.18}

    facilities = [
        "Credit_Investissement", "Ligne_Tresorerie", "Escompte_Commercial",
        "Leasing", "Caution_Marche",
    ]
    fac_probs = [0.24, 0.28, 0.18, 0.16, 0.14]
    fac_risk = {
        "Credit_Investissement": -0.05, "Ligne_Tresorerie": 0.32,
        "Escompte_Commercial": -0.15, "Leasing": -0.10, "Caution_Marche": 0.12,
    }

    collaterals = [
        "Hypotheque", "Nantissement", "Caution_Tamwilcom", "Depot_Cash", "Aucune",
    ]
    col_probs = [0.28, 0.22, 0.20, 0.08, 0.22]
    col_risk = {
        "Depot_Cash": -0.85, "Hypotheque": -0.40, "Caution_Tamwilcom": -0.20,
        "Nantissement": 0.00, "Aucune": 0.55,
    }

    rels = ["Historique", "Intermediaire", "Nouveau"]
    rel_probs = [0.42, 0.36, 0.22]
    rel_risk = {"Historique": -0.30, "Intermediaire": 0.05, "Nouveau": 0.38}

    # Dates spanning 2022-01-01 to 2026-11-30
    start = np.datetime64("2022-01-01")
    end = np.datetime64("2026-11-30")
    span_days = int((end - start).astype(int))
    dates = pd.to_datetime(start + rng.integers(0, span_days + 1, size=n_unique))
    years_float = dates.year + (dates.dayofyear - 1) / 365.25

    # Stylized Bank Al-Maghrib policy rate trajectory (rate hike cycle -> mild easing)
    policy_rate = np.where(
        years_float < 2022.75, 1.50,
        np.where(
            years_float < 2023.25, 2.50,
            np.where(
                years_float < 2024.50, 3.00,
                np.where(years_float < 2025.25, 2.75, 2.25),
            ),
        ),
    ) + rng.normal(0.0, 0.04, size=n_unique)

    sector = rng.choice(sectors, size=n_unique, p=sector_probs)
    region = rng.choice(regions, size=n_unique, p=region_probs)
    legal_form = rng.choice(legal_forms, size=n_unique, p=legal_probs)
    facility_type = rng.choice(facilities, size=n_unique, p=fac_probs)
    collateral_type = rng.choice(collaterals, size=n_unique, p=col_probs)
    bank_relationship = rng.choice(rels, size=n_unique, p=rel_probs)

    revenue_mad = np.clip(rng.lognormal(mean=16.2, sigma=0.95, size=n_unique), 800_000, 250_000_000)
    loan_ratio = np.clip(rng.gamma(shape=2.3, scale=0.14, size=n_unique), 0.03, 1.80)
    loan_amount_mad = np.clip(revenue_mad * loan_ratio, 150_000, 60_000_000)

    company_age_years = np.clip(rng.gamma(shape=2.4, scale=4.2, size=n_unique), 0.5, 45.0)
    ebitda_margin = np.clip(rng.normal(0.115, 0.065, size=n_unique), -0.18, 0.42)
    debt_to_equity = np.clip(rng.lognormal(mean=0.45, sigma=0.65, size=n_unique), 0.08, 10.5)
    current_ratio = np.clip(rng.normal(1.48, 0.55, size=n_unique) - 0.08 * np.maximum(debt_to_equity - 2.0, 0), 0.25, 4.5)
    dscr = np.clip(
        0.55 + 9.5 * ebitda_margin - 0.16 * debt_to_equity - 0.10 * (policy_rate - 2.0) + rng.normal(0, 0.35, size=n_unique),
        -0.5, 6.0,
    )
    past_incidents_12m = rng.poisson(lam=np.clip(0.28 + 0.14 * np.maximum(debt_to_equity - 2.2, 0), 0.05, 3.0))
    credit_util_pct = np.clip(rng.beta(a=2.3, b=2.6, size=n_unique) * 100.0 + 3.0 * np.maximum(debt_to_equity - 2.5, 0), 2.0, 100.0)
    dso_days = np.clip(rng.normal(68.0, 28.0, size=n_unique) + np.where(np.isin(sector, ["BTP", "Immobilier"]), 32.0, 0.0), 10.0, 220.0)

    # Non-linear log-odds combining additive, threshold, and interaction effects
    s_eff = np.array([sector_risk[s] for s in sector])
    r_eff = np.array([region_risk[r] for r in region])
    l_eff = np.array([legal_risk[l] for l in legal_form])
    f_eff = np.array([fac_risk[f] for f in facility_type])
    c_eff = np.array([col_risk[c] for c in collateral_type])
    br_eff = np.array([rel_risk[b] for b in bank_relationship])

    # Domain interactions that challenge purely linear scorecards
    rate_leverage_int = 0.28 * np.maximum(debt_to_equity - 1.5, 0) * np.maximum(policy_rate - 2.0, 0)
    btp_stress_int = np.where(
        np.isin(sector, ["BTP", "Immobilier"]) & (facility_type == "Ligne_Tresorerie"), 0.65, 0.0
    )
    fragile_no_col_int = np.where((collateral_type == "Aucune") & (loan_ratio > 0.45), 0.85, 0.0)
    util_curve = 0.00045 * np.maximum(credit_util_pct - 55.0, 0) ** 2
    dscr_cliff = 1.15 / (1.0 + np.exp(4.0 * (dscr - 1.10)))
    # Mild macro drift in 2026 to make OOT evaluation realistic
    macro_drift = np.where(years_float >= 2026.0, 0.22, 0.0)

    logit_true = (
        -3.55
        + s_eff + r_eff + l_eff + f_eff + c_eff + br_eff
        + 0.42 * np.log1p(debt_to_equity)
        - 7.50 * ebitda_margin
        - 0.55 * (current_ratio - 1.2)
        + 0.52 * np.minimum(past_incidents_12m, 5)
        + 0.009 * np.maximum(dso_days - 75.0, 0)
        + 0.90 * np.maximum(loan_ratio - 0.35, 0)
        - 0.025 * np.minimum(company_age_years, 20.0)
        + rate_leverage_int
        + btp_stress_int
        + fragile_no_col_int
        + util_curve
        + dscr_cliff
        + macro_drift
    )
    prob_true = 1.0 / (1.0 + np.exp(-logit_true))
    default_12m = rng.binomial(1, prob_true, size=n_unique).astype(int)

    # Deliberate post-origination leakage columns (MUST be excluded in clean models)
    post_orig_dpd_90_days = np.where(
        default_12m == 1,
        np.clip(rng.normal(68.0, 26.0, size=n_unique), 0, 180),
        np.clip(rng.exponential(5.5, size=n_unique), 0, 95),
    ).round(0)
    post_orig_restructured = np.where(
        default_12m == 1,
        rng.binomial(1, 0.58, size=n_unique),
        rng.binomial(1, 0.02, size=n_unique),
    ).astype(int)
    collection_tier_assigned = np.where(
        default_12m == 1,
        rng.choice(["Contentieux", "Pre-Contentieux", "Suivi_Normal"], size=n_unique, p=[0.46, 0.36, 0.18]),
        rng.choice(["Suivi_Normal", "Pre-Contentieux", "Contentieux"], size=n_unique, p=[0.91, 0.07, 0.02]),
    )

    df = pd.DataFrame({
        "application_id": [f"APP-{i:06d}" for i in range(1, n_unique + 1)],
        "application_date": dates.strftime("%Y-%m-%d"),
        "sector": sector,
        "region": region,
        "legal_form": legal_form,
        "facility_type": facility_type,
        "collateral_type": collateral_type,
        "bank_relationship": bank_relationship,
        "loan_amount_mad": np.round(loan_amount_mad, 2),
        "revenue_mad": np.round(revenue_mad, 2),
        "ebitda_margin": np.round(ebitda_margin, 4),
        "debt_to_equity": np.round(debt_to_equity, 3),
        "current_ratio": np.round(current_ratio, 3),
        "dscr": np.round(dscr, 3),
        "company_age_years": np.round(company_age_years, 2),
        "past_incidents_12m": past_incidents_12m.astype(int),
        "credit_util_pct": np.round(credit_util_pct, 2),
        "dso_days": np.round(dso_days, 1),
        "policy_rate_pct": np.round(policy_rate, 3),
        # Leakage traps
        "post_orig_dpd_90_days": post_orig_dpd_90_days,
        "post_orig_restructured": post_orig_restructured,
        "collection_tier_assigned": collection_tier_assigned,
        # Target
        "default_12m": default_12m,
    })

    # Inject realistic missing values (~4%) in financial ratios
    for col, rate in [("dscr", 0.045), ("ebitda_margin", 0.04), ("dso_days", 0.035), ("current_ratio", 0.03)]:
        miss_mask = rng.random(n_unique) < rate
        df.loc[miss_mask, col] = np.nan

    # Inject dirty casing/whitespace in categorical text
    dirty_sec = rng.random(n_unique) < 0.06
    df.loc[dirty_sec, "sector"] = [f"  {s.lower()} " for s in df.loc[dirty_sec, "sector"]]
    dirty_reg = rng.random(n_unique) < 0.05
    df.loc[dirty_reg, "region"] = [f" {r.upper()}" for r in df.loc[dirty_reg, "region"]]

    # Inject duplicate applications
    dup_idx = rng.choice(n_unique, size=n_dups, replace=False)
    df_raw = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    df_raw = df_raw.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df_raw


def clean_dataset(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.drop_duplicates(subset=["application_id"]).copy()
    df["application_date"] = pd.to_datetime(df["application_date"])

    # Normalize messy text while keeping clean canonical labels
    canonical_maps = {
        "sector": {
            "btp": "BTP", "immobilier": "Immobilier", "agroalimentaire": "Agroalimentaire",
            "textile": "Textile", "commerce": "Commerce", "transport": "Transport",
            "tourisme": "Tourisme", "it_services": "IT_Services", "industrie": "Industrie",
        },
        "region": {
            "casablanca-settat": "Casablanca-Settat",
            "rabat-sale-kenitra": "Rabat-Sale-Kenitra",
            "tanger-tetouan": "Tanger-Tetouan",
            "marrakech-safi": "Marrakech-Safi",
            "souss-massa": "Souss-Massa",
            "fes-meknes": "Fes-Meknes",
            "oriental": "Oriental",
        },
    }
    for col in CAT_COLS + LEAK_CAT_COLS:
        s = df[col].astype("string").str.strip().fillna("missing").astype(str)
        if col in canonical_maps:
            s = s.str.lower().map(lambda v, m=canonical_maps[col]: m.get(v, v))
        df[col] = s

    df = df.sort_values(["application_date", "application_id"]).reset_index(drop=True)
    return df


def add_engineered_features(
    df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Impute strictly using Train medians, then derive safe origination ratios."""
    medians = df_train[RAW_NUM_COLS].median()
    outs = []
    for part in (df_train, df_val, df_test):
        p = part.copy()
        for col in RAW_NUM_COLS:
            p[col] = p[col].fillna(medians[col])
        p["log_loan_amount_mad"] = np.log1p(np.maximum(p["loan_amount_mad"], 0.0))
        p["log_revenue_mad"] = np.log1p(np.maximum(p["revenue_mad"], 0.0))
        p["loan_to_revenue"] = p["loan_amount_mad"] / np.maximum(p["revenue_mad"], 1.0)
        outs.append(p)
    return outs[0], outs[1], outs[2]


# ---------------------------------------------------------------------------
# 2. Banking Risk & Calibration Metrics
# ---------------------------------------------------------------------------
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, edges[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def evaluate_predictions(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(y_true, dtype=np.int64)
    auc = float(roc_auc_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    ks = float(np.max(tpr - fpr))
    mean_pred = float(p.mean())
    actual_rate = float(y.mean())
    return {
        "model": name,
        "roc_auc": round(auc, 4),
        "gini": round(2.0 * auc - 1.0, 4),
        "ks_stat": round(ks, 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "brier_score": round(float(brier_score_loss(y, p)), 5),
        "ece_10bin": round(compute_ece(y, p, n_bins=10), 5),
        "mean_pred_pd": round(mean_pred, 4),
        "actual_dr": round(actual_rate, 4),
        "bias_bps": round((mean_pred - actual_rate) * 10_000.0, 1),
    }


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Post-hoc Temperature Scaling fitted ONLY on Validation logits."""
    y = np.asarray(val_y, dtype=np.float64)
    z = np.asarray(val_logits, dtype=np.float64)

    def nll(temp: float) -> float:
        s = z / temp
        return float(np.mean(np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))))

    res = minimize_scalar(nll, bounds=(0.15, 10.0), method="bounded")
    return float(res.x)


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# 3. Custom PyTorch Architecture (Entity Embeddings + Residual MLP)
# ---------------------------------------------------------------------------
class TabularRiskNet(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        total_emb_dim = 0
        for card in cat_cardinalities:
            emb_dim = min(16, max(2, (card + 2) // 2))
            self.embeddings.append(nn.Embedding(num_embeddings=card, embedding_dim=emb_dim))
            total_emb_dim += emb_dim

        self.emb_dropout = nn.Dropout(0.15)
        in_dim = n_num + total_emb_dim

        self.input_block = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.res_act = nn.SiLU()
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_emb = self.emb_dropout(torch.cat(embs, dim=1))
        x = torch.cat([x_num, x_emb], dim=1)
        h = self.input_block(x)
        h = self.res_act(h + self.res_block(h))
        return self.head(h).squeeze(-1)


def predict_logits(
    model: nn.Module, x_num: np.ndarray, x_cat: np.ndarray, batch_size: int = 512
) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_num), batch_size):
            bn = torch.tensor(x_num[i : i + batch_size], dtype=torch.float32)
            bc = torch.tensor(x_cat[i : i + batch_size], dtype=torch.long)
            preds.append(model(bn, bc).cpu().numpy())
    return np.concatenate(preds, axis=0)


def compute_nn_permutation_importance(
    model: nn.Module,
    x_num_val: np.ndarray,
    x_cat_val: np.ndarray,
    y_val: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    n_repeats: int = 5,
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    base_probs = sigmoid_np(predict_logits(model, x_num_val, x_cat_val))
    base_auc = roc_auc_score(y_val, base_probs)

    rows = []
    for idx, col in enumerate(num_cols):
        drops = []
        for _ in range(n_repeats):
            x_perm = x_num_val.copy()
            x_perm[:, idx] = rng.permutation(x_perm[:, idx])
            p = sigmoid_np(predict_logits(model, x_perm, x_cat_val))
            drops.append(base_auc - roc_auc_score(y_val, p))
        rows.append({"feature": col, "nn_perm_auc_drop": float(np.mean(drops))})

    for idx, col in enumerate(cat_cols):
        drops = []
        for _ in range(n_repeats):
            c_perm = x_cat_val.copy()
            c_perm[:, idx] = rng.permutation(c_perm[:, idx])
            p = sigmoid_np(predict_logits(model, x_num_val, c_perm))
            drops.append(base_auc - roc_auc_score(y_val, p))
        rows.append({"feature": col, "nn_perm_auc_drop": float(np.mean(drops))})

    return pd.DataFrame(rows).sort_values("nn_perm_auc_drop", ascending=False).reset_index(drop=True)


def compute_xgb_shap_grouped(
    xgb_model: xgb.XGBClassifier,
    x_val_enc: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Compute exact TreeSHAP and aggregate one-hot columns back to original feature."""
    shap_vals = None
    try:
        import shap

        explainer = shap.TreeExplainer(xgb_model)
        sv = explainer.shap_values(x_val_enc)
        shap_vals = sv[1] if isinstance(sv, list) else np.asarray(sv)
    except Exception as exc:
        print(f"[INFO] Fallback to native XGBoost pred_contribs TreeSHAP ({exc})")
        dm = xgb.DMatrix(x_val_enc)
        contribs = xgb_model.get_booster().predict(dm, pred_contribs=True)
        shap_vals = contribs[:, :-1]

    grouped: dict[str, np.ndarray] = {}
    for j, raw_name in enumerate(feature_names):
        if raw_name.startswith("num__"):
            base = raw_name[len("num__") :]
        elif raw_name.startswith("cat__"):
            rest = raw_name[len("cat__") :]
            base = next((c for c in CAT_COLS if rest.startswith(c + "_")), rest)
        else:
            base = raw_name
        grouped[base] = grouped.get(base, np.zeros(shap_vals.shape[0])) + shap_vals[:, j]

    rows = [
        {"feature": feat, "xgb_mean_abs_shap": float(np.mean(np.abs(vals)))}
        for feat, vals in grouped.items()
    ]
    return pd.DataFrame(rows).sort_values("xgb_mean_abs_shap", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Visualization Suite
# ---------------------------------------------------------------------------
def plot_training_curves(history_df: pd.DataFrame, best_epoch: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train BCE Loss", lw=2)
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val BCE Loss", lw=2)
    axes[0].axvline(best_epoch, color="crimson", ls="--", lw=1.4, label=f"Best epoch ({best_epoch})")
    axes[0].set_title("PyTorch Tabular NN - Courbes de Loss (OOT Val)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["val_auc"], color="#1f77b4", label="Val ROC-AUC", lw=2)
    axes[1].plot(history_df["epoch"], history_df["val_brier"] * 10, color="#ff7f0e", ls="-.", label="Val Brier (x10)", lw=1.8)
    axes[1].axvline(best_epoch, color="crimson", ls="--", lw=1.4, label=f"Best epoch ({best_epoch})")
    axes[1].set_title("Convergence discrimination & calibration (Val)")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_and_calibration(
    y_test: np.ndarray,
    preds_map: dict[str, np.ndarray],
    metrics_df: pd.DataFrame,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: ROC curves (clean models only)
    for label, probs in preds_map.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{label} ({auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title("Courbes ROC (Test OOT)")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    # Panel 2: Calibration reliability diagram (quantile bins)
    axes[1].plot([0, 0.5], [0, 0.5], "k--", lw=1, label="Calibration parfaite")
    for label, probs in preds_map.items():
        pt, pp = calibration_curve(y_test, np.clip(probs, 1e-6, 1 - 1e-6), n_bins=10, strategy="quantile")
        axes[1].plot(pp, pt, marker="o", ms=4, lw=1.6, label=label)
    axes[1].set_title("Fiabilite PD (10 quantiles - Test OOT)")
    axes[1].set_xlabel("PD predite moyenne")
    axes[1].set_ylabel("Taux de defaut observe")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    # Panel 3: Brier Score & ECE comparison (clean models)
    clean_df = metrics_df[metrics_df["model"] != "Diagnostic_Leakage_XGB"].copy()
    x = np.arange(len(clean_df))
    w = 0.36
    axes[2].bar(x - w / 2, clean_df["brier_score"], width=w, label="Brier Score")
    axes[2].bar(x + w / 2, clean_df["ece_10bin"], width=w, label="ECE (10 bins)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(clean_df["model"], rotation=25, ha="right", fontsize=8)
    axes[2].set_title("Erreur de calibration (plus bas = mieux)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_explainability_and_embeddings(
    imp_df: pd.DataFrame, emb_df: pd.DataFrame, path: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Top 12 by XGBoost SHAP
    top_xgb = imp_df.sort_values("xgb_mean_abs_shap", ascending=False).head(12).iloc[::-1]
    axes[0].barh(top_xgb["feature"], top_xgb["xgb_mean_abs_shap"], color="#2b6cb0")
    axes[0].set_title("XGBoost - Importance TreeSHAP (Val)")
    axes[0].set_xlabel("Mean |SHAP|")
    axes[0].grid(axis="x", alpha=0.25)

    # Top 12 by PyTorch NN Permutation Importance
    top_nn = imp_df.sort_values("nn_perm_auc_drop", ascending=False).head(12).iloc[::-1]
    axes[1].barh(top_nn["feature"], top_nn["nn_perm_auc_drop"], color="#c53030")
    axes[1].set_title("PyTorch NN - Permutation Drop AUC (Val)")
    axes[1].set_xlabel("Chute ROC-AUC")
    axes[1].grid(axis="x", alpha=0.25)

    # Learned Sector Entity Embeddings (PCA 2D colored by Train DR)
    sc = axes[2].scatter(
        emb_df["pc1"],
        emb_df["pc2"],
        c=emb_df["train_default_rate"] * 100.0,
        s=emb_df["train_count"] * 0.45,
        cmap="coolwarm",
        edgecolors="k",
        linewidths=0.6,
        alpha=0.9,
    )
    for _, row in emb_df.iterrows():
        axes[2].annotate(
            f"{row['sector']}\n({row['train_default_rate']*100:.1f}%)",
            (row["pc1"], row["pc2"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=7.5,
        )
    cbar = fig.colorbar(sc, ax=axes[2])
    cbar.set_label("Taux defaut Train (%)")
    axes[2].set_title("Entity Embeddings appris : Secteurs (PCA 2D)")
    axes[2].set_xlabel("PC1")
    axes[2].set_ylabel("PC2")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main End-to-End Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    seed_everything(SEED)
    print("=== Projet 01 : Tabular NN (PyTorch) vs XGBoost & LogReg (PD / IFRS 9) ===")
    print(f"Device: CPU | PyTorch: {torch.__version__} | Threads: {torch.get_num_threads()}")

    # Generate & clean dataset
    df_raw = generate_raw_dataset()
    raw_path = RAW_DIR / "corporate_credit_pd_raw.csv"
    df_raw.to_csv(raw_path, index=False)

    df_clean = clean_dataset(df_raw)
    clean_path = PROC_DIR / "corporate_credit_pd_clean.csv"
    df_clean.to_csv(clean_path, index=False)
    print(f"Dataset: {len(df_raw)} raw -> {len(df_clean)} unique cleaned rows.")

    # Strict temporal triple split (Out-Of-Time, ZERO shuffling)
    n = len(df_clean)
    i_train = int(n * 0.70)
    i_val = int(n * 0.85)
    df_tr_raw = df_clean.iloc[:i_train].copy()
    df_va_raw = df_clean.iloc[i_train:i_val].copy()
    df_te_raw = df_clean.iloc[i_val:].copy()

    df_tr, df_va, df_te = add_engineered_features(df_tr_raw, df_va_raw, df_te_raw)

    y_tr = df_tr["default_12m"].to_numpy(dtype=np.int64)
    y_va = df_va["default_12m"].to_numpy(dtype=np.int64)
    y_te = df_te["default_12m"].to_numpy(dtype=np.int64)

    print(
        f"Temporal Split -> "
        f"Train: {len(df_tr)} ({df_tr['application_date'].min().date()}..{df_tr['application_date'].max().date()}, DR={y_tr.mean():.2%}) | "
        f"Val: {len(df_va)} ({df_va['application_date'].min().date()}..{df_va['application_date'].max().date()}, DR={y_va.mean():.2%}) | "
        f"Test: {len(df_te)} ({df_te['application_date'].min().date()}..{df_te['application_date'].max().date()}, DR={y_te.mean():.2%})"
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    all_metrics: list[dict] = []

    # ------------------------------------------------------------------
    # (A) Diagnostic leakage model (PROVES why post-origination cols must be dropped)
    # ------------------------------------------------------------------
    leak_pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), NUM_MODEL_COLS + LEAK_NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS + LEAK_CAT_COLS),
        ]
    )
    X_tr_lk = leak_pre.fit_transform(df_tr[NUM_MODEL_COLS + LEAK_NUM_COLS + CAT_COLS + LEAK_CAT_COLS])
    X_va_lk = leak_pre.transform(df_va[NUM_MODEL_COLS + LEAK_NUM_COLS + CAT_COLS + LEAK_CAT_COLS])
    X_te_lk = leak_pre.transform(df_te[NUM_MODEL_COLS + LEAK_NUM_COLS + CAT_COLS + LEAK_CAT_COLS])

    leak_xgb = xgb.XGBClassifier(
        n_estimators=250, learning_rate=0.05, max_depth=4,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
        eval_metric="logloss", early_stopping_rounds=25, random_state=SEED, n_jobs=4,
    )
    leak_xgb.fit(X_tr_lk, y_tr, eval_set=[(X_va_lk, y_va)], verbose=False)
    p_te_leak = leak_xgb.predict_proba(X_te_lk)[:, 1]
    m_leak = evaluate_predictions("Diagnostic_Leakage_XGB", y_te, p_te_leak)
    all_metrics.append(m_leak)
    with mlflow.start_run(run_name="Diagnostic_Leakage_XGB"):
        mlflow.log_params({"model": "xgb_leakage_diagnostic", "includes_post_orig": True})
        mlflow.log_metrics({k: v for k, v in m_leak.items() if isinstance(v, (int, float))})

    # ------------------------------------------------------------------
    # (B) Clean preprocessing for Logistic Regression & XGBoost
    # ------------------------------------------------------------------
    clean_pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), NUM_MODEL_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    X_tr_enc = clean_pre.fit_transform(df_tr[NUM_MODEL_COLS + CAT_COLS])
    X_va_enc = clean_pre.transform(df_va[NUM_MODEL_COLS + CAT_COLS])
    X_te_enc = clean_pre.transform(df_te[NUM_MODEL_COLS + CAT_COLS])
    enc_feature_names = list(clean_pre.get_feature_names_out())

    # Baseline 1: Logistic Regression (classic interpretable scorecard)
    logreg = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    logreg.fit(X_tr_enc, y_tr)
    p_va_lr = logreg.predict_proba(X_va_enc)[:, 1]
    p_te_lr = logreg.predict_proba(X_te_enc)[:, 1]
    m_lr = evaluate_predictions("Baseline_LogReg", y_te, p_te_lr)
    all_metrics.append(m_lr)
    with mlflow.start_run(run_name="Baseline_LogReg"):
        mlflow.log_params({"model": "logistic_regression", "C": 0.5, "split": "temporal_oot"})
        mlflow.log_metrics({k: v for k, v in m_lr.items() if isinstance(v, (int, float))})

    # Baseline 2: XGBoost (strong tabular benchmark)
    xgb_model = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.035, max_depth=4, min_child_weight=8,
        subsample=0.80, colsample_bytree=0.80, reg_lambda=3.0, reg_alpha=0.5,
        eval_metric="logloss", early_stopping_rounds=35, random_state=SEED, n_jobs=4,
    )
    xgb_model.fit(X_tr_enc, y_tr, eval_set=[(X_va_enc, y_va)], verbose=False)
    p_va_xgb = xgb_model.predict_proba(X_va_enc)[:, 1]
    p_te_xgb = xgb_model.predict_proba(X_te_enc)[:, 1]
    m_xgb = evaluate_predictions("Baseline_XGBoost", y_te, p_te_xgb)
    all_metrics.append(m_xgb)
    with mlflow.start_run(run_name="Baseline_XGBoost"):
        mlflow.log_params({
            "model": "xgboost", "max_depth": 4, "learning_rate": 0.035,
            "best_iteration": int(xgb_model.best_iteration),
        })
        mlflow.log_metrics({k: v for k, v in m_xgb.items() if isinstance(v, (int, float))})

    # ------------------------------------------------------------------
    # (C) PyTorch Entity Embeddings + Residual MLP (from scratch)
    # ------------------------------------------------------------------
    num_scaler = RobustScaler()
    x_num_tr = num_scaler.fit_transform(df_tr[NUM_MODEL_COLS].to_numpy(dtype=np.float32))
    x_num_va = num_scaler.transform(df_va[NUM_MODEL_COLS].to_numpy(dtype=np.float32))
    x_num_te = num_scaler.transform(df_te[NUM_MODEL_COLS].to_numpy(dtype=np.float32))

    # Build category vocab strictly on Train (0 reserved for <UNK>)
    vocabs: dict[str, dict[str, int]] = {}
    cat_cards: list[int] = []
    for col in CAT_COLS:
        uniq = sorted(df_tr[col].unique().tolist())
        vocabs[col] = {v: i + 1 for i, v in enumerate(uniq)}
        cat_cards.append(len(uniq) + 1)

    def encode_cats(part: pd.DataFrame) -> np.ndarray:
        arr = np.zeros((len(part), len(CAT_COLS)), dtype=np.int64)
        for j, col in enumerate(CAT_COLS):
            m = vocabs[col]
            arr[:, j] = [m.get(v, 0) for v in part[col].tolist()]
        return arr

    x_cat_tr = encode_cats(df_tr)
    x_cat_va = encode_cats(df_va)
    x_cat_te = encode_cats(df_te)

    train_ds = TensorDataset(
        torch.tensor(x_num_tr, dtype=torch.float32),
        torch.tensor(x_cat_tr, dtype=torch.long),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)

    hidden_dim = 128
    dropout = 0.28
    lr = 2e-3
    weight_decay = 2e-3
    max_epochs = 45
    patience = 9

    nn_model = TabularRiskNet(
        n_num=len(NUM_MODEL_COLS),
        cat_cardinalities=cat_cards,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    # Unweighted BCE preserves true PD class priors (avoids biasing IFRS 9 PD calibration)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(nn_model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(nn_model.state_dict())
    no_improve = 0
    history_rows = []

    for epoch in range(1, max_epochs + 1):
        nn_model.train()
        running_loss = 0.0
        n_batches = 0
        for bn, bc, by in train_loader:
            optimizer.zero_grad()
            logits = nn_model(bn, bc)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nn_model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(n_batches, 1)
        val_logits = predict_logits(nn_model, x_num_va, x_cat_va)
        val_loss = float(criterion(torch.tensor(val_logits), torch.tensor(y_va, dtype=torch.float32)).item())
        val_probs = sigmoid_np(val_logits)
        val_auc = float(roc_auc_score(y_va, val_probs))
        val_brier = float(brier_score_loss(y_va, val_probs))
        scheduler.step(val_loss)

        history_rows.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_auc": round(val_auc, 4),
            "val_brier": round(val_brier, 5),
            "lr": float(optimizer.param_groups[0]["lr"]),
        })

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(nn_model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    nn_model.load_state_dict(best_state)
    ckpt_path = OUT_DIR / "best_tabular_nn.pt"
    torch.save(nn_model.state_dict(), ckpt_path)

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(OUT_DIR / "nn_training_history.csv", index=False)

    val_logits_best = predict_logits(nn_model, x_num_va, x_cat_va)
    te_logits_best = predict_logits(nn_model, x_num_te, x_cat_te)
    p_va_nn_raw = sigmoid_np(val_logits_best)
    p_te_nn_raw = sigmoid_np(te_logits_best)

    m_nn_raw = evaluate_predictions("PyTorch_TabularNN_Raw", y_te, p_te_nn_raw)
    all_metrics.append(m_nn_raw)
    with mlflow.start_run(run_name="PyTorch_TabularNN_Raw"):
        mlflow.log_params({
            "model": "pytorch_entity_emb_resmlp", "hidden_dim": hidden_dim,
            "dropout": dropout, "lr": lr, "weight_decay": weight_decay,
            "best_epoch": best_epoch, "epochs_run": len(history_df),
        })
        mlflow.log_metrics({k: v for k, v in m_nn_raw.items() if isinstance(v, (int, float))})

    # Post-hoc Temperature Scaling fitted ONLY on Validation logits
    temp_opt = fit_temperature(val_logits_best, y_va)
    p_va_nn_cal = sigmoid_np(val_logits_best / temp_opt)
    p_te_nn_cal = sigmoid_np(te_logits_best / temp_opt)
    m_nn_cal = evaluate_predictions("PyTorch_TabularNN_Cal", y_te, p_te_nn_cal)
    all_metrics.append(m_nn_cal)
    with mlflow.start_run(run_name="PyTorch_TabularNN_Cal"):
        mlflow.log_params({"model": "pytorch_temp_scaled", "temperature": round(temp_opt, 4)})
        mlflow.log_metrics({k: v for k, v in m_nn_cal.items() if isinstance(v, (int, float))})

    # Simple 50/50 ensemble check (XGBoost + Calibrated PyTorch NN)
    p_te_ens = 0.5 * p_te_xgb + 0.5 * p_te_nn_cal
    m_ens = evaluate_predictions("Ensemble_XGB_CalNN", y_te, p_te_ens)
    all_metrics.append(m_ens)
    with mlflow.start_run(run_name="Ensemble_XGB_CalNN"):
        mlflow.log_params({"model": "blend_50_xgb_50_cal_nn"})
        mlflow.log_metrics({k: v for k, v in m_ens.items() if isinstance(v, (int, float))})

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUT_DIR / "model_comparison_oot.csv", index=False)

    # Calibration bins export for best NN (calibrated) vs XGBoost
    cal_rows = []
    for label, probs in [("Baseline_XGBoost", p_te_xgb), ("PyTorch_TabularNN_Cal", p_te_nn_cal)]:
        pt, pp = calibration_curve(y_te, np.clip(probs, 1e-6, 1 - 1e-6), n_bins=10, strategy="quantile")
        for b_idx, (t_val, p_val) in enumerate(zip(pt, pp), start=1):
            cal_rows.append({"model": label, "quantile_bin": b_idx, "pred_pd": round(float(p_val), 4), "obs_dr": round(float(t_val), 4)})
    pd.DataFrame(cal_rows).to_csv(OUT_DIR / "calibration_bins_oot.csv", index=False)

    # ------------------------------------------------------------------
    # (D) Explainability & Learned Sector Embeddings
    # ------------------------------------------------------------------
    xgb_imp = compute_xgb_shap_grouped(xgb_model, X_va_enc, enc_feature_names)
    nn_imp = compute_nn_permutation_importance(
        nn_model, x_num_va, x_cat_va, y_va, NUM_MODEL_COLS, CAT_COLS, n_repeats=5
    )
    imp_df = pd.merge(xgb_imp, nn_imp, on="feature", how="outer").fillna(0.0)
    imp_df = imp_df.sort_values("xgb_mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df.to_csv(OUT_DIR / "feature_importance_comparison.csv", index=False)

    sector_idx = CAT_COLS.index("sector")
    sector_vocab_rev = {idx: name for name, idx in vocabs["sector"].items()}
    sector_weights = nn_model.embeddings[sector_idx].weight.detach().cpu().numpy()
    sector_names = [sector_vocab_rev[i] for i in range(1, len(sector_weights))]
    coords = PCA(n_components=2, random_state=SEED).fit_transform(sector_weights[1:])
    sector_stats = df_tr.groupby("sector")["default_12m"].agg(["mean", "count"]).to_dict("index")
    emb_df = pd.DataFrame({
        "sector": sector_names,
        "pc1": np.round(coords[:, 0], 4),
        "pc2": np.round(coords[:, 1], 4),
        "train_default_rate": [round(float(sector_stats[s]["mean"]), 4) for s in sector_names],
        "train_count": [int(sector_stats[s]["count"]) for s in sector_names],
    })
    emb_df.to_csv(OUT_DIR / "sector_embedding_coords.csv", index=False)

    # Save diagnostic figures
    fig_curves = OUT_DIR / "01_training_curves_nn.png"
    fig_cal = OUT_DIR / "02_calibration_and_roc.png"
    fig_exp = OUT_DIR / "03_explainability_comparison.png"

    plot_training_curves(history_df, best_epoch, fig_curves)
    plot_roc_and_calibration(
        y_te,
        {
            "LogReg": p_te_lr,
            "XGBoost": p_te_xgb,
            "NN_Raw": p_te_nn_raw,
            "NN_Cal": p_te_nn_cal,
            "Ensemble": p_te_ens,
        },
        metrics_df,
        fig_cal,
    )
    plot_explainability_and_embeddings(imp_df, emb_df, fig_exp)

    # Log report artifacts in a dedicated summary run
    with mlflow.start_run(run_name="Summary_Report_And_Plots"):
        mlflow.log_params({
            "best_nn_epoch": best_epoch,
            "temperature_opt": round(temp_opt, 4),
            "n_clean_rows": len(df_clean),
        })
        for p in (
            OUT_DIR / "model_comparison_oot.csv",
            OUT_DIR / "feature_importance_comparison.csv",
            OUT_DIR / "sector_embedding_coords.csv",
            fig_curves, fig_cal, fig_exp,
        ):
            mlflow.log_artifact(str(p))

    # Print clean console summary
    print("\n--- OOT Test Metrics Comparison ---")
    print(metrics_df.to_string(index=False))
    print(f"\nPyTorch best epoch: {best_epoch}/{len(history_df)} | Temp Scaling T = {temp_opt:.4f}")
    print("\n--- Top 8 Features (XGBoost TreeSHAP vs PyTorch NN Permutation) ---")
    print(imp_df.head(8).to_string(index=False))
    print(f"\nMLflow runs logged to: {TRACKING_URI} (experiment: {EXPERIMENT_NAME})")
    print(f"Outputs saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()