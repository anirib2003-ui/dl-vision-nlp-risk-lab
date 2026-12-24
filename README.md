# dl-vision-nlp-risk-lab

Laboratoire end-to-end de **Deep Learning**, **Computer Vision** et **NLP** appliqué aux métiers bancaires marocains : **Risque de Crédit (IFRS 9 / PD)**, **Trésorerie & ALM (Liquidité en M MAD)**, **Audit Documentaire (Détection de falsification de factures)** et **Triage NLP d'Audit Interne**.

Tous les projets sont développés en **Python / PyTorch** sur CPU, comparés à des baselines rigoureuses (`scikit-learn`, `XGBoost`), évalués sous **validation temporelle stricte (Out-Of-Time / zéro fuite de données)** et suivis dans un serveur **MLflow** local (`sqlite:///mlflow.db`).

---

## Architecture du dépôt

```text
dl-vision-nlp-risk-lab/
├── 01_tabular_nn_credit_pd/          # Tabular NN (Entity Embeddings) vs LogReg & XGBoost (PD / IFRS 9)
│   ├── train_tabular_nn.py
│   └── outputs/
├── 02_liquidity_seq_gru/             # 2-Layer GRU + Pinball Loss + CQR (ALM / M MAD)
│   ├── train_liquidity_gru.py
│   └── outputs/
├── 03_vision_doc_audit_cnn/          # MobileNetV3-Small (Transfer Learning) + Grad-CAM (Factures)
│   ├── train_doc_audit_cnn.py
│   └── outputs/
├── 04_nlp_audit_triage_transformer/  # Custom Transformer Encoder + Attention (Audit Interne FR)
│   ├── train_audit_nlp_transformer.py
│   └── outputs/
├── mlflow.db                         # Tracking MLflow local (4 expériences)
├── requirements.txt
└── README.md