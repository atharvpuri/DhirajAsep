import os
import sys

# Add paths for imports
sys.path.append('j:/Ashvineya/Sepsis/models/fusion')
sys.path.append('j:/Ashvineya/Sepsis/models/gb')
sys.path.append('j:/Ashvineya/Sepsis/models/mlp')
sys.path.append('j:/Ashvineya/Sepsis/models/lstm')

from train_gb import train_gb
from train_mlp import train_mlp
from train_lstm import train_lstm
from train_fusion import train_model as train_fusion

def run_experiment(mode):
    print(f"\n{'='*30}")
    print(f"  RUNNING EXPERIMENT: {mode.upper()}  ")
    print(f"{'='*30}\n")
    
    data_path = f"j:/Ashvineya/Sepsis/processed/preprocessed_{mode}.csv"
    base_results_dir = f"j:/Ashvineya/Sepsis/results/{mode}"
    
    # Flags for data balancing
    balance = True if mode == 'heavy' else False
    
    print(f"--- Training GB ({mode}) ---")
    train_gb(data_path, os.path.join(base_results_dir, "gb"), balance_data=balance)
    
    print(f"--- Training MLP ({mode}) ---")
    train_mlp(data_path, os.path.join(base_results_dir, "mlp"), balance_data=balance)
    
    print(f"--- Training LSTM ({mode}) ---")
    train_lstm(data_path, os.path.join(base_results_dir, "lstm"), balance_data=balance)
    
    print(f"--- Training Fusion ({mode}) ---")
    train_fusion(data_path, epochs=10, balance_data=balance, output_dir=os.path.join(base_results_dir, "fusion"))

if __name__ == "__main__":
    # 1. Run Normal Mode (No SMOTE)
    run_experiment('normal')
    
    # 2. Run Heavy Mode (With SMOTE)
    run_experiment('heavy')
    
    print("\n✅ All experiments complete. Results saved in results/normal and results/heavy.")
