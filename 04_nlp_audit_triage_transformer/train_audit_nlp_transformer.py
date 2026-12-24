"""
Projet 04 - Internal Audit Triage NLP (French Banking Audit Notes)
Architecture : PyTorch Custom Transformer Encoder (Multi-Head Self-Attention)
Baselines    : TF-IDF + LogisticRegression, TF-IDF + SVD + XGBoost
Discipline   : Strict temporal split (Out-Of-Time 2022-2026), noisy French templates,
               Macro-F1, Fraud Recall, Attention Explainability, MLflow tracking.
"""

from __future__ import annotations

import copy
import math
import os
import random
import re
import sys
from collections import Counter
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
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Config & Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
MAX_LEN = 36
MIN_FREQ = 2
LABEL_NAMES = [
    "Conformite_OK",
    "Operational_Issue",
    "Credit_Risk_Alert",
    "Fraud_Suspicion",
]

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUT_DIR = PROJECT_DIR / "outputs"
for d in (RAW_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

TRACKING_URI = "sqlite:///" + (ROOT_DIR / "mlflow.db").resolve().as_posix()
EXPERIMENT_NAME = "04_nlp_audit_triage_transformer"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# 1. Synthetic Moroccan French Banking Audit Triage Dataset
# ---------------------------------------------------------------------------
def generate_audit_notes(n_rows: int = 1800) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    agencies = [
        "Agence Casa-Anfa", "Agence Rabat-Agdal", "Agence Tanger-Ville",
        "Agence Marrakech-Gueliz", "Agence Agadir-Talborjt", "Agence Fes-Saiss",
        "Agence Kenitra-Centre", "Agence Oujda-Centre", "Agence Meknes-Hamria",
    ]
    clients = [
        "PME BTP", "societe industrielle", "cooperative agro", "fournisseur IT",
        "distributeur textile", "entreprise transport", "client corporate",
    ]
    # Overlapping neutral filler phrases to prevent trivial single-word shortcuts
    fillers = [
        "Dossier examine lors de la revue periodique.",
        "Verification standard demandee par le controle permanent.",
        "Piece jointe archivee dans la GED conformement au manuel.",
        "Suivi planifie pour le prochain comite mensuel.",
        "Commentaire ajoute suite au passage de l'inspecteur.",
    ]

    templates = {
        0: [  # Conformite_OK
            "Controle trimestriel {ag} : dossier {cl} complet, pieces justificatives valides et signature conforme.",
            "Revue interne {ag} : aucun ecart detecte sur les operations de {cl}, rapprochement bancaire equilibre.",
            "Audit de routine {ag} : respect strict des delegations de signature et des plafonds autorises pour {cl}.",
            "Verification KYC {ag} : mise a jour des statuts {cl} effectuee, justificatifs d'identite a jour et conformes.",
            "Controle permanent {ag} : facture fournisseur reglee dans les delais normaux sans anomalie documentaire.",
        ],
        1: [  # Operational_Issue
            "Anomalie operationnelle {ag} : retard de saisie de {d} jours sur le bordereau de {cl}, relance envoyee.",
            "Incident de procedure {ag} : piece justificative manquante dans le dossier {cl}, regularisation en cours.",
            "Ecart mineur {ag} : double saisie comptable detectee et contre-passee, erreur humaine sur fiche {cl}.",
            "Defaut de classement {ag} : signature manquante sur l'annexe administrative de {cl}, controle secondaire requis.",
            "Delai depasse {ag} : rapprochement de caisse non valide a l'heure, blocage temporaire du batch operationnel.",
        ],
        2: [  # Credit_Risk_Alert
            "Alerte risque credit {ag} : baisse sensible du chiffre d'affaires de {cl}, DSCR passe sous le seuil 1.1.",
            "Surveillance renforcee {ag} : {d} incidents de paiement recents sur les effets de commerce du {cl}.",
            "Degradation financiere {ag} : depassement recurrent de l'autorisation de decouvert de {cl}, garantie affaiblie.",
            "Risque de contrepartie {ag} : retard de reglement fournisseur et tension de tresorerie signalee chez {cl}.",
            "Comite watchlist {ag} : baisse de la marge EBITDA et hausse du levier dette de {cl}, revision de notation PD.",
        ],
        3: [  # Fraud_Suspicion
            "Suspicion de fraude {ag} : facture {cl} presentant une modification suspecte du montant TTC et un cachet flou.",
            "Alerte fraude interne {ag} : changement soudain du RIB fournisseur sans validation hierarchique pour {cl}.",
            "Anomalie critique {ag} : signature manifestement falsifiee sur l'ordre de virement de {cl}, blocage immediat.",
            "Soupcon de malversation {ag} : double facturation detectee avec meme numero de piece et clone de tampon chez {cl}.",
            "Investigation urgente {ag} : rature et recompression suspecte sur le justificatif fiscal de {cl}, dossier gele.",
        ],
    }

    # Mild label noise / ambiguous cross-class wording (~6%) for realistic NLP task
    ambiguous_snips = [
        "Note : verification supplementaire de la facture et du dossier recommandee.",
        "Une alerte a ete ouverte puis transmise au responsable d'agence.",
        "Rappel de vigilance sur la conformite documentaire.",
    ]

    start = np.datetime64("2022-01-01", "D")
    end = np.datetime64("2026-11-30", "D")
    span = int((end - start).astype(int))
    dates = pd.to_datetime(start + rng.integers(0, span + 1, size=n_rows).astype("timedelta64[D]"))

    # Balanced-ish but realistic audit distribution (Fraud is rarest)
    probs = [0.34, 0.28, 0.22, 0.16]
    labels = rng.choice([0, 1, 2, 3], size=n_rows, p=probs)

    rows = []
    for i in range(n_rows):
        y = int(labels[i])
        ag = str(rng.choice(agencies))
        cl = str(rng.choice(clients))
        d = int(rng.integers(3, 45))
        tpl = str(rng.choice(templates[y]))
        txt = tpl.format(ag=ag, cl=cl, d=d)
        if rng.random() < 0.55:
            txt += " " + str(rng.choice(fillers))
        if rng.random() < 0.22:
            txt += " " + str(rng.choice(ambiguous_snips))

        rows.append({
            "ticket_id": f"AUD-{i+1:05d}",
            "date": dates[i].strftime("%Y-%m-%d"),
            "agency": ag,
            "text": txt,
            "label": y,
            "label_name": LABEL_NAMES[y],
        })

    df = pd.DataFrame(rows).sort_values(["date", "ticket_id"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. Tokenization & Vocabulary (Built STRICTLY on Train)
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9']+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(str(text))]


def build_vocab(texts: list[str], min_freq: int = MIN_FREQ) -> dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2}
    for tok, freq in counter.most_common():
        if freq >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_len: int = MAX_LEN) -> np.ndarray:
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        toks = ["<CLS>"] + tokenize(t)[: max_len - 1]
        for j, tok in enumerate(toks):
            arr[i, j] = vocab.get(tok, 1)
    return arr


# ---------------------------------------------------------------------------
# 3. Custom PyTorch Transformer Encoder (with Attention Weight Extraction)
# ---------------------------------------------------------------------------
class AuditTransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_classes: int = 4,
        max_len: int = MAX_LEN,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)

        # Single transparent Encoder block so we can extract exact attention weights
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        b, seq_len = x.shape
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(b, seq_len)
        pad_mask = x == 0  # True where PAD

        h = self.drop(self.tok_emb(x) + self.pos_emb(pos))
        attn_out, attn_weights = self.attn(
            h, h, h, key_padding_mask=pad_mask, need_weights=return_attn, average_attn_weights=True
        )
        h = self.norm1(h + self.drop(attn_out))
        h = self.norm2(h + self.drop(self.ffn(h)))
        cls_repr = h[:, 0, :]  # <CLS> token representation
        logits = self.classifier(cls_repr)
        if return_attn:
            return logits, attn_weights
        return logits


def predict_transformer(model: nn.Module, x_np: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(x_np), batch_size):
            xb = torch.tensor(x_np[i : i + batch_size], dtype=torch.long)
            logits = model(xb)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


# ---------------------------------------------------------------------------
# 4. Metrics & Visual Diagnostics
# ---------------------------------------------------------------------------
def evaluate_nlp(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    y_pred = np.argmax(p, axis=1)
    fraud_recall = float(recall_score((y_true == 3).astype(int), (y_pred == 3).astype(int), zero_division=0))
    return {
        "model": name,
        "accuracy": round(float(np.mean(y_pred == y_true)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "fraud_recall": round(fraud_recall, 4),
        "log_loss": round(float(log_loss(y_true, p, labels=[0, 1, 2, 3])), 4),
    }


def plot_training_and_cm(hist_df: pd.DataFrame, best_ep: int, y_te: np.ndarray, y_pred_tf: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], lw=2, label="Train CE Loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], lw=2, label="Val CE Loss")
    axes[0].axvline(best_ep, color="crimson", ls="--", lw=1.3, label=f"Best epoch ({best_ep})")
    axes[0].set_title("PyTorch Transformer - Convergence (OOT Val)")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    cm = confusion_matrix(y_te, y_pred_tf, labels=[0, 1, 2, 3])
    im = axes[1].imshow(cm, cmap="Blues")
    short_names = ["OK", "Ops", "Credit", "Fraud"]
    axes[1].set_xticks(range(4))
    axes[1].set_yticks(range(4))
    axes[1].set_xticklabels(short_names)
    axes[1].set_yticklabels(short_names)
    axes[1].set_xlabel("Prediction")
    axes[1].set_ylabel("Reel")
    axes[1].set_title("Matrice de confusion - Transformer (Test OOT)")
    for i in range(4):
        for j in range(4):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=11)
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_attention_examples(
    model: nn.Module,
    df_te: pd.DataFrame,
    vocab: dict[str, int],
    path: Path,
) -> None:
    """Visualize <CLS> attention weights on 2 real Test fraud alerts."""
    fraud_sub = df_te[df_te["label"] == 3].head(2).reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 5.2))
    model.eval()
    for ax, (_, row) in zip(axes, fraud_sub.iterrows()):
        toks = ["<CLS>"] + tokenize(row["text"])[: MAX_LEN - 1]
        enc = encode_texts([row["text"]], vocab, MAX_LEN)
        xt = torch.tensor(enc, dtype=torch.long)
        with torch.no_grad():
            logits, attn_w = model(xt, return_attn=True)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        # CLS token attending to all real tokens (drop <CLS> itself at index 0)
        scores = attn_w[0, 0, 1 : len(toks)].cpu().numpy()
        words = toks[1 : len(toks)]
        top_idx = np.argsort(scores)[-12:][::-1]
        ax.barh([words[i] for i in top_idx][::-1], scores[top_idx][::-1], color="#c53030")
        ax.set_title(
            f"{row['ticket_id']} | True: Fraud_Suspicion | Pred P(Fraud)={probs[3]:.2%} | Top mots attendus (<CLS>)",
            fontsize=9.5,
        )
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    seed_everything(SEED)
    print("=== Projet 04 : Internal Audit Triage NLP (Custom Transformer) ===")
    print(f"Device: CPU | PyTorch: {torch.__version__} | Threads: {torch.get_num_threads()}")

    df = generate_audit_notes(n_rows=1800)
    df.to_csv(RAW_DIR / "audit_triage_notes_raw.csv", index=False)

    n = len(df)
    i_tr = int(n * 0.70)
    i_va = int(n * 0.85)
    df_tr = df.iloc[:i_tr].reset_index(drop=True)
    df_va = df.iloc[i_tr:i_va].reset_index(drop=True)
    df_te = df.iloc[i_va:].reset_index(drop=True)

    y_tr = df_tr["label"].to_numpy(dtype=np.int64)
    y_va = df_va["label"].to_numpy(dtype=np.int64)
    y_te = df_te["label"].to_numpy(dtype=np.int64)

    print(
        f"Temporal Split -> "
        f"Train: {len(df_tr)} ({df_tr['date'].min()}..{df_tr['date'].max()}) | "
        f"Val: {len(df_va)} ({df_va['date'].min()}..{df_va['date'].max()}) | "
        f"Test: {len(df_te)} ({df_te['date'].min()}..{df_te['date'].max()})"
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    all_metrics: list[dict] = []

    # Baseline 1: TF-IDF + Logistic Regression (scikit-learn 1.10 alpha param)
    lr_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)),
        ("clf", LogisticRegression(alpha=1.0, max_iter=1000, random_state=SEED)),
    ])
    lr_pipe.fit(df_tr["text"], y_tr)
    p_te_lr = lr_pipe.predict_proba(df_te["text"])
    m_lr = evaluate_nlp("Baseline_TFIDF_LogReg", y_te, p_te_lr)
    all_metrics.append(m_lr)
    with mlflow.start_run(run_name="Baseline_TFIDF_LogReg"):
        mlflow.log_params({"model": "tfidf_logreg", "ngram_range": "1-2"})
        mlflow.log_metrics({k: v for k, v in m_lr.items() if isinstance(v, (int, float))})

    # Baseline 2: TF-IDF + SVD + XGBoost
    tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
    svd = TruncatedSVD(n_components=48, random_state=SEED)
    x_tr_svd = svd.fit_transform(tfidf_vec.fit_transform(df_tr["text"]))
    x_va_svd = svd.transform(tfidf_vec.transform(df_va["text"]))
    x_te_svd = svd.transform(tfidf_vec.transform(df_te["text"]))

    xgb_clf = xgb.XGBClassifier(
        objective="multi:softprob", num_class=4, n_estimators=250,
        learning_rate=0.05, max_depth=4, subsample=0.85, colsample_bytree=0.85,
        eval_metric="mlogloss", early_stopping_rounds=20, random_state=SEED, n_jobs=4,
    )
    xgb_clf.fit(x_tr_svd, y_tr, eval_set=[(x_va_svd, y_va)], verbose=False)
    p_te_xgb = xgb_clf.predict_proba(x_te_svd)
    m_xgb = evaluate_nlp("Baseline_TFIDF_XGBoost", y_te, p_te_xgb)
    all_metrics.append(m_xgb)
    with mlflow.start_run(run_name="Baseline_TFIDF_XGBoost"):
        mlflow.log_params({"model": "tfidf_svd_xgb", "svd_dim": 48, "best_iter": int(xgb_clf.best_iteration)})
        mlflow.log_metrics({k: v for k, v in m_xgb.items() if isinstance(v, (int, float))})

    # Model 3: PyTorch Custom Transformer Encoder
    vocab = build_vocab(df_tr["text"].tolist(), min_freq=MIN_FREQ)
    x_tr_tok = encode_texts(df_tr["text"].tolist(), vocab, MAX_LEN)
    x_va_tok = encode_texts(df_va["text"].tolist(), vocab, MAX_LEN)
    x_te_tok = encode_texts(df_te["text"].tolist(), vocab, MAX_LEN)

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(x_tr_tok, dtype=torch.long), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=64, shuffle=True,
    )
    model = AuditTransformerClassifier(vocab_size=len(vocab), d_model=64, nhead=4, num_classes=4, max_len=MAX_LEN)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_ep = 1
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    hist_rows = []

    xv_t = torch.tensor(x_va_tok, dtype=torch.long)
    yv_t = torch.tensor(y_va, dtype=torch.long)

    for ep in range(1, 26):
        model.train()
        tr_loss_sum = 0.0
        nb = 0
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item())
            nb += 1

        model.eval()
        with torch.no_grad():
            va_logits = model(xv_t)
            va_loss = float(criterion(va_logits, yv_t).item())
            va_pred = torch.argmax(va_logits, dim=-1).cpu().numpy()
        va_f1 = float(f1_score(y_va, va_pred, average="macro"))
        scheduler.step(va_loss)

        hist_rows.append({
            "epoch": ep,
            "train_loss": round(tr_loss_sum / max(nb, 1), 4),
            "val_loss": round(va_loss, 4),
            "val_macro_f1": round(va_f1, 4),
        })
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 6:
                break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), OUT_DIR / "best_audit_transformer.pt")
    hist_df = pd.DataFrame(hist_rows)
    hist_df.to_csv(OUT_DIR / "transformer_training_history.csv", index=False)

    p_te_tf = predict_transformer(model, x_te_tok)
    m_tf = evaluate_nlp("PyTorch_AuditTransformer", y_te, p_te_tf)
    all_metrics.append(m_tf)
    with mlflow.start_run(run_name="PyTorch_AuditTransformer"):
        mlflow.log_params({"model": "custom_transformer_encoder", "vocab_size": len(vocab), "d_model": 64, "nhead": 4, "best_epoch": best_ep})
        mlflow.log_metrics({k: v for k, v in m_tf.items() if isinstance(v, (int, float))})

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUT_DIR / "nlp_model_comparison_oot.csv", index=False)

    f1_path = OUT_DIR / "01_transformer_curves_and_cm.png"
    f2_path = OUT_DIR / "02_attention_fraud_explanations.png"
    plot_training_and_cm(hist_df, best_ep, y_te, np.argmax(p_te_tf, axis=1), f1_path)
    plot_attention_examples(model, df_te, vocab, f2_path)

    with mlflow.start_run(run_name="Summary_Report_And_Plots"):
        mlflow.log_params({"best_epoch": best_ep, "vocab_size": len(vocab)})
        for p in (OUT_DIR / "nlp_model_comparison_oot.csv", f1_path, f2_path):
            mlflow.log_artifact(str(p))

    print("\n--- OOT Test Metrics Comparison (2026 Audit Notes) ---")
    print(metrics_df.to_string(index=False))
    print(f"\nTransformer vocab={len(vocab)} | Best epoch={best_ep}/{len(hist_df)}")
    print("\n--- Transformer Classification Report (Test OOT) ---")
    print(classification_report(y_te, np.argmax(p_te_tf, axis=1), target_names=LABEL_NAMES, digits=3))
    print(f"MLflow runs logged to: {TRACKING_URI} (experiment: {EXPERIMENT_NAME})")
    print(f"Outputs saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()