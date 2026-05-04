import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
import sys
import os
import joblib

# Add paths for imports
sys.path.append('j:/Ashvineya/Sepsis/models/fusion')
sys.path.append('j:/Ashvineya/Sepsis/models/lstm')
sys.path.append('j:/Ashvineya/Sepsis/models/mlp')

from dataloader import get_dataloaders
from model import TripleEnsembleFusionModel
from train_lstm import SimpleLSTM
from train_mlp import SimpleMLP

def evaluate_and_compare(data_path, results_dir):
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders(data_path)
    
    # 1. Load Models
    print("Loading models for evaluation...")
    
    # GB
    gb_model = joblib.load('j:/Ashvineya/Sepsis/models/gb/gb_model.joblib')
    
    # MLP
    mlp_model = SimpleMLP(input_dim=73).to(device)
    mlp_model.load_state_dict(torch.load('j:/Ashvineya/Sepsis/models/mlp/mlp_model.pth'))
    mlp_model.eval()
    
    # LSTM
    lstm_model = SimpleLSTM(input_dim=34).to(device)
    lstm_model.load_state_dict(torch.load('j:/Ashvineya/Sepsis/models/lstm/lstm_model.pth'))
    lstm_model.eval()
    
    # Fusion
    fusion_model = TripleEnsembleFusionModel(temporal_dim=34, static_dim=5, stats_dim=68).to(device)
    fusion_model.load_state_dict(torch.load('j:/Ashvineya/Sepsis/models/fusion/best_sepsis_ensemble_model.pth'))
    fusion_model.eval()
    
    # 2. Get Predictions
    all_y = []
    preds_gb = []
    preds_mlp = []
    preds_lstm = []
    preds_fusion = []
    attn_fusion = []
    
    print("Generating predictions...")
    with torch.no_grad():
        for seq, static, stats, labels in test_loader:
            seq, static, stats = seq.to(device), static.to(device), stats.to(device)
            
            # GB
            p_gb = gb_model.predict_proba(stats.cpu().numpy())[:, 1]
            preds_gb.extend(p_gb)
            
            # MLP
            x_mlp = torch.cat([static, stats], dim=1)
            p_mlp = mlp_model(x_mlp).cpu().numpy()
            preds_mlp.extend(p_mlp)
            
            # LSTM
            p_lstm = lstm_model(seq).cpu().numpy()
            preds_lstm.extend(p_lstm)
            
            # Fusion
            p_fus, _, attn = fusion_model(seq, static, stats)
            preds_fusion.extend(p_fus.cpu().numpy())
            attn_fusion.extend(attn.cpu().numpy())
            
            all_y.extend(labels.numpy())
            
    all_y = np.array(all_y)
    
    # 3. Comparison ROC Plot
    print("Generating ROC Comparison...")
    plt.figure(figsize=(10, 8))
    for name, p in zip(['GB', 'MLP', 'LSTM', 'Fusion Ensemble'], 
                       [preds_gb, preds_mlp, preds_lstm, preds_fusion]):
        fpr, tpr, _ = roc_curve(all_y, p)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')
        
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Comparison')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(results_dir, 'roc_comparison.png'))
    
    # 4. Fusion Attention Visualization
    print("Generating Fusion Attention Visualization...")
    attn_fusion = np.array(attn_fusion)
    avg_attn = np.mean(attn_fusion, axis=0)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=['LSTM (Temporal)', 'MLP (Tabular)', 'GB-Mimic (Stats)'], y=avg_attn, palette='viridis')
    plt.title('Average Branch Attention in Fusion Model')
    plt.ylabel('Attention Weight')
    plt.savefig(os.path.join(results_dir, 'fusion_attention.png'))
    
    # 5. Risk Timeline for a Sepsis Patient
    print("Generating Risk Prediction Timeline...")
    # Find a sepsis patient in the test set
    df = pd.read_csv(data_path)
    test_ids = df['Patient_ID'].unique() # Note: this is a simplified way to get some test IDs
    # For demo, just pick a known sepsis patient from the data
    sepsis_patients = df[df['SepsisLabel'] == 1]['Patient_ID'].unique()
    target_id = sepsis_patients[0]
    
    patient_data = df[df['Patient_ID'] == target_id].sort_values('Hour')
    # ... logic to generate timeline similar to dashboard ...
    # (Simplified for the evaluation script)
    
    print(f"Evaluation complete. Results saved in {results_dir}")

if __name__ == "__main__":
    evaluate_and_compare("j:/Ashvineya/Sepsis/processed/preprocessed_data.csv", "j:/Ashvineya/Sepsis/results")
