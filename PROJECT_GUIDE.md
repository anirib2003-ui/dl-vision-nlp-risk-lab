# PROJECT_GUIDE.md — Guide Technique & Préparation d'Entretien

Ce guide accompagne le dépôt **`dl-vision-nlp-risk-lab`**. Il fournit, pour chacun des 4 laboratoires, la **logique métier bancaire**, l'**architecture technique**, la **méthodologie anti-fuite (zéro data leakage)**, les **résultats Out-Of-Time (OOT)** et les **réponses clés aux questions d'entretien**.

---

## 0. Principes transversaux du laboratoire

* **Reproductibilité & Suivi** : Seed fixe (`42`), exécution 100% locale sur **CPU** (`PyTorch 2.16.0+cpu`, `4 threads`), tracking centralisé dans **MLflow** (`sqlite:///mlflow.db`).
* **Discipline anti-leakage** : Aucun `train_test_split` aléatoire. Chaque projet impose une **séparation temporelle stricte (OOT)**, et le projet Vision ajoute une séparation **Out-Of-Supplier**.
* **Baselines rigoureuses** : Chaque architecture Deep Learning est comparée à des modèles classiques rapides et interprétables (`Logistic Regression`, `Ridge`, `XGBoost`, `TF-IDF`).
* **Transparence sur les données** : 100% des données sont **synthétiques**, construites pour refléter des ordres de grandeur et cas d'usage réalistes du secteur bancaire marocain (**MAD**, **IFRS 9**, **ALM**, **Contrôle Interne**).

---

## 1. Projet 01 — `01_tabular_nn_credit_pd` (Risque de Crédit / IFRS 9)

### Problème métier
Estimer la **Probabilité de Défaut (`PD`)** à 12 mois pour des dossiers de crédit PME / Corporate afin d'alimenter le calcul **ECL (Expected Credit Loss)** sous la norme **IFRS 9** et le comité d'octroi.

### Points techniques clés
* **Modèles comparés** : `Diagnostic_Leakage_XGB` (test de fuite), `Baseline_LogReg`, `Baseline_XGBoost`, `PyTorch_TabularNN` (avec **Entity Embeddings** pour les variables catégorielles + blocs résiduels MLP), et `Ensemble_XGB_CalNN`.
* **Calibration probabiliste** : En risque de crédit, le classement (`AUC`) ne suffit pas ; il faut des probabilités calibrées. Application du **Temperature Scaling** (`T = 1.0713`) sur l'ensemble de validation.
* **Explicabilité** : Comparaison entre **TreeSHAP** (`XGBoost`) et **Permutation Importance** (`PyTorch NN`).

### Résultats clés & Lecture critique
* **Preuve de leakage** : L'ajout de variables post-octroi fait grimper artificiellement l'AUC de **`XGBoost`** à **`0.9993`** (soit environ **`+0.22`** d'inflation fictive).
* **Comparaison propre** : `Baseline_LogReg` (**`AUC = 0.7793`**) reste très compétitif face au réseau de neurones calibré (`NN_Cal = 0.7722`).
* **Impact de la calibration** : Réduction de l'**`ECE`** de **`21.4%`** (biais global ramené à **`+11.3 bps`**).

### Question fréquente d'entretien
> **Pourquoi utiliser un `Tabular NN` si une régression logistique fait aussi bien ?**
> *Réponse* : Sur des données tabulaires de taille modérée et avec un signal majoritairement monotone, les modèles linéaires régularisés (`LogReg`) ou les arbres (`XGBoost`) sont souvent plus efficaces et plus simples à valider en comité réglementaire. L'intérêt du `Tabular NN` est de démontrer la maîtrise des **Entity Embeddings**, de la calibration post-hoc (**Temperature Scaling**) et de la comparaison objective sans sur-vendre le Deep Learning.

---

## 2. Projet 02 — `02_liquidity_seq_gru` (Liquidité & ALM / M MAD)

### Problème métier
Prévoir le **flux net de trésorerie quotidien à `J+1`** (`net_cashflow_m_mad`) avec un **intervalle de confiance dynamique `[P10, P90]`** pour la gestion Actif-Passif (`ALM`) et le coussin de liquidité.

### Architecture & Anti-leakage
* **Données** : `2 065` jours ouvrés (`2019–2026`), fenêtres temporelles `seq_len = 20`.
  * **Train** : `1 431` jours (`2019-01-29` .. `2024-07-23`)
  * **Val** : `307` jours (`2024-07-24` .. `2025-09-25`)
  * **Test OOT** : `307` jours (`2025-09-26` .. `2026-11-30`)
* **Modèle** : **GRU à 2 couches** entraîné avec une **Pinball Loss** conjointe (`P10`, `P50`, `P90`).
* **Conformalized Quantile Regression (`CQR`)** : Calibration de la largeur des intervalles sur `Val` pour sécuriser la couverture face aux changements de régime (`q_hat = +9.57 M MAD`).

### Résultats Test OOT (`M MAD`)
* **`Baseline_SeasonalNaive5`** : `MAE = 84.31`, `Pinball = 27.59`, `Winkler_80 = 406.09`.
* **`Baseline_LagRidge`** : `MAE = 51.29`, **`Tail MAE = 95.16`** (excellent en extrapolation linéaire), mais bande large (`MPIW = 210.95`, `PICP_80 = 88.27%`).
* **`Baseline_XGB_Quantile`** : `MAE = 52.74`, **sous-couverture risquée** (`PICP_80 = 77.20% < 80%`).
* **`PyTorch_GRU_Raw`** : Meilleur **`MAE = 51.26`**, meilleur **`Pinball = 16.28`**, meilleur **`Winkler_80 = 232.10`** (`PICP_80 = 83.06%`, `MPIW = 180.82`).
* **`PyTorch_GRU_CQR`** : Élargissement conservateur de la bande (`180.82 → 199.97`), couverture relevée à **`86.32%`**.

### Question fréquente d'entretien
> **Pourquoi `Diagnostic_Shuffle_GRU` avait-il un MAE plus mauvais (`56.96`) que le split temporel (`51.26`) ?**
> *Réponse* : À cause du **Distribution Shift**. Les chocs de forte volatilité étaient concentrés en `2020` et `2023`. En mélangeant aléatoirement les fenêtres, des jours de crise ont été injectés dans le Test, le rendant artificiellement plus difficile qu'une période `2025–2026` plus calme.

---

## 3. Projet 03 — `03_vision_doc_audit_cnn` (Détection de Fraude Factures / Grad-CAM)

### Problème métier
Trier automatiquement les factures fournisseurs numérisées pour prioriser les dossiers suspects (`amount_splice`, `clone_stamp`, `recompressed_patch`) dans un budget de contrôle interne limité (`Recall@10%FPR`).

### Protocole anti-raccourcis (Double Anti-Leakage)
* **Double séparation** :
  * **Train** : `576` factures (`16` fournisseurs, `2022–2024`).
  * **Val** : `180` factures (`5` fournisseurs inédits, `2025`).
  * **Test** : `294` factures (`7` fournisseurs inédits, `2026`).
* **Hard Negatives** (~20% des factures authentiques) : surligneur fluorescent (`highlighter`), cachets superposés (`stamp_overlap`) et ombres/plis de papier (`shadow_fold`).
* **Qualité JPEG unifiée** entre classes authentiques et falsifiées pour empêcher les modèles de tricher sur le niveau de compression global.

### Résultats Test OOT & Vérification Grad-CAM
* **`Baseline_LogReg_GlobalELA`** : **`ROC-AUC = 0.4887`** (hasard pur — preuve qu'il n'y a pas de raccourci JPEG global).
* **`Baseline_XGB_SpatialELA`** : **`0.6818`** (`Recall@10%FPR = 30.77%`).
* **`PyTorch_SmallCNN_Scratch`** : **`0.7739`** (`Recall@10%FPR = 58.65%`).
* **`PyTorch_MobileNetV3_TL`** (Transfer Learning) : **`ROC-AUC = 0.9807`**, **`PR-AUC = 0.9766`**, **`Recall@10%FPR = 94.23%`**, **`F1 = 0.9275`**.
* **Validation quantitative Grad-CAM** :
  * **Pointing Game strict** : **`59.6%`** (**`79.8%`** avec tolérance ±16 px).
  * **Energy-in-Box** : **`15.7%`** d'énergie concentrée dans une zone qui ne représente que **`5.2%`** de l'image (**> 3× mieux que le hasard**).
  * La fraude **`clone_stamp`** reste la plus difficile à localiser (`34.5%` strict) contre **`74.2%`** pour **`recompressed_patch`**.

### Point critique pour l'entretien
Le **`MobileNetV3`** classe excellemment (`AUC = 0.9807`), mais présente une **miscalibration** (`val_thr = 0.001`, `mean_pred_prob ≈ 0.39–0.43`, `val_loss = 1.396`). En production, l'étape suivante serait d'appliquer un **Temperature Scaling** (comme dans le Projet 01) pour obtenir des scores interprétables.

---

## 4. Projet 04 — `04_nlp_audit_triage_transformer` (Triage d'Audit Interne FR)

### Problème métier
Classifier `1 800` notes d'audit interne en français (`2022–2026`) en 4 classes de priorité : `Conformite_OK`, `Operational_Issue`, `Credit_Risk_Alert`, et `Fraud_Suspicion`.

### Architecture & Résultats
* **Split temporel strict** : Train `1 260` (`2022–2025`), Val `270` (`2025–2026`), Test `270` (`2026`).
* **Modèles** : `TF-IDF + LogReg`, `TF-IDF + SVD + XGBoost`, et un **Transformer Encoder PyTorch custom** (`<CLS>` token, `Positional Embedding`, `Multi-Head Self-Attention`, `vocab = 277`).
* **Résultats** : Tous les modèles atteignent **`Macro-F1 = 1.000`** et **`Fraud Recall = 1.000`** (`LogLoss` : `0.0852` pour `LogReg`, `0.0092` pour `XGBoost`, **`0.0003`** pour `Transformer`).

### Question fréquente d'entretien
> **Un score de `1.000` n'est-il pas suspect en NLP ?**
> *Réponse* : **Oui, absolument.** Ce score est lié à la **séparabilité lexicale des templates synthétiques** (`template separability`) avec un petit vocabulaire (`277` mots). Le pipeline valide le bon fonctionnement technique du `Transformer` et de l'extraction des poids d'attention (`<CLS>`), mais ne reflète pas une performance de production. La prochaine étape consisterait à évaluer un modèle pré-entraîné français (**`CamemBERT`**) sur de vrais tickets bruités.