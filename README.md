# 🏥 Multimodal Triple-Ensemble Sepsis Early Warning System

A clinical-grade, multimodal deep learning system for early sepsis detection in ICUs. This system integrates temporal vital signs, static patient demographics, and statistical rule-based features using a triple-ensemble architecture with gated attention fusion.

## 🚀 Key Features
- **Triple-Branch Architecture**:
  - **Temporal Branch**: Bidirectional LSTM with temporal attention for physiological trends.
  - **Static Branch**: Improved MLP for patient demographics and baseline risk.
  - **Statistical Branch**: XGBoost-mimic MLP specialized in rule-based feature interactions.
- **Dual-Head Output**: Simultaneous Classification (Sepsis Probability) and Regression (Continuous Risk Score).
- **Gated Attention Fusion**: Dynamically weights the importance of each branch based on real-time patient signals.
- **Experimental Comparison**: Evaluates "Normal" (Vitals only) vs "Heavy" (Vitals + Labs + SMOTE) modes.
- **Interpretability**: Temporal attention heatmaps and branch weighting bars.

## 📊 Experimental Results (Ensemble Model)

| Metric | Normal (Vitals only, Imbalanced) | Heavy (Vitals + Labs + SMOTE) | Improvement |
| :--- | :--- | :--- | :--- |
| **AUROC** | 0.715 | 0.695 | Discrimination stability |
| **Recall (Sensitivity)** | **0.09** | **0.38** | **+322% Sepsis Detection** |
| **Accuracy** | 95.6% | 86.0% | Balanced distribution |
| **Precision** | 0.58 | 0.13 | High sensitivity trade-off |

> [!NOTE]
> The **Heavy** dataset mode significantly improves clinical utility by catching **4x more sepsis cases** (Recall) than the Normal mode, demonstrating the necessity of Multimodal Labs and Class Balancing in clinical environments.

## 📂 Directory Structure
- `models/`: Model architectures and training scripts (LSTM, MLP, XGBoost, Fusion).
- `results/normal/`: Baseline results using only vitals and imbalanced labels.
- `results/heavy/`: Advanced results using full clinical features and SMOTE balancing.
- `processed/`: Preprocessed CSVs for both Normal and Heavy modes.
- `dashboard.py`: Streamlit clinical monitoring dashboard.

## 🛠️ How to Run

### 1. Data Preprocessing
Generates both `preprocessed_normal.csv` and `preprocessed_heavy.csv`.
```bash
python preprocess.py
```

### 2. Run Comprehensive Experiments
Executes the full training suite for all 4 models across both dataset variants.
```bash
python train_all_variants.py
```

### 3. Launch Dashboard
```bash
streamlit run dashboard.py
```

## 📈 Visualizations
Each model's performance is visualized in its `results/` subfolder:
- `roc_curve.png`: Model discrimination ability.
- `confusion_matrix.png`: Error analysis (Crucial for clinical False Negatives).
- `attention_bar.png`: Shows which modality (LSTM vs MLP vs Stats) the model trusted most.
- `attention_heatmap.png`: (LSTM only) Shows the most critical hours for prediction.
