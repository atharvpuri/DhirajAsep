import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

class SepsisDataset(Dataset):
    def __init__(self, sequences, static_features, stats_features, labels):
        self.sequences = torch.FloatTensor(sequences)
        self.static_features = torch.FloatTensor(static_features)
        self.stats_features = torch.FloatTensor(stats_features)
        self.labels = torch.FloatTensor(labels)
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return self.sequences[idx], self.static_features[idx], self.stats_features[idx], self.labels[idx]

def create_sequences(df, seq_length=24):
    # Dynamic feature selection: everything not ID/Target/Static
    static_cols = ['Age', 'Gender']
    id_cols = ['Patient_ID', 'Hour', 'ICULOS', 'Unit1', 'Unit2', 'HospAdmTime']
    target_col = 'SepsisLabel'
    
    temporal_cols = [col for col in df.columns if col not in static_cols + id_cols + [target_col]]
    
    sequences = []
    static_data = []
    stats_data = []
    labels = []
    
    print(f"Creating sequences and statistical features ({len(temporal_cols)} features)...")
    for patient_id, group in df.groupby('Patient_ID'):
        group = group.sort_values('Hour')
        num_hours = len(group)
        
        def get_stats(window_df):
            means = window_df[temporal_cols].mean().values
            trends = (window_df[temporal_cols].iloc[-1] - window_df[temporal_cols].iloc[0]).values / seq_length
            return np.concatenate([means, trends])

        if num_hours < seq_length:
            pad_size = seq_length - num_hours
            temp_seq = group[temporal_cols].values
            temp_seq = np.pad(temp_seq, ((pad_size, 0), (0, 0)), mode='constant')
            
            sequences.append(temp_seq)
            static_data.append(group[static_cols].iloc[0].values)
            stats_data.append(get_stats(group))
            labels.append(group['SepsisLabel'].iloc[-1])
        else:
            for i in range(0, num_hours - seq_length + 1, 6):
                window = group.iloc[i : i + seq_length]
                sequences.append(window[temporal_cols].values)
                static_data.append(window[static_cols].iloc[0].values)
                stats_data.append(get_stats(window))
                labels.append(window['SepsisLabel'].iloc[-1])
        
        if len(sequences) % 10000 == 0 and len(sequences) > 0:
            print(f"Processed {len(sequences)} windows...")
                
    return np.array(sequences), np.array(static_data), np.array(stats_data), np.array(labels)

def get_dataloaders(data_path, batch_size=64, seq_length=24, balance_data=False):
    df = pd.read_csv(data_path)
    
    # Patient-level split to avoid leakage
    patient_ids = df['Patient_ID'].unique()
    train_ids, test_ids = train_test_split(patient_ids, test_size=0.2, random_state=42)
    train_ids, val_ids = train_test_split(train_ids, test_size=0.1, random_state=42)
    
    train_df = df[df['Patient_ID'].isin(train_ids)]
    val_df = df[df['Patient_ID'].isin(val_ids)]
    test_df = df[df['Patient_ID'].isin(test_ids)]
    
    print(f"Split: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test patients.")
    
    X_train_seq, X_train_static, X_train_stats, y_train = create_sequences(train_df, seq_length)
    X_val_seq, X_val_static, X_val_stats, y_val = create_sequences(val_df, seq_length)
    X_test_seq, X_test_static, X_test_stats, y_test = create_sequences(test_df, seq_length)
    
    if balance_data:
        # Apply SMOTE to training set
        print(f"Original training distribution: {np.bincount(y_train.astype(int))}")
        smote = SMOTE(sampling_strategy=0.5, random_state=42)
        
        N, T, F = X_train_seq.shape
        X_seq_flat = X_train_seq.reshape(N, -1)
        
        # Combine all features for unified resampling
        X_combined = np.hstack([X_seq_flat, X_train_static, X_train_stats])
        X_resampled, y_resampled = smote.fit_resample(X_combined, y_train)
        
        # Reshape back
        seq_size = T * F
        static_size = X_train_static.shape[1]
        
        X_train_seq = X_resampled[:, :seq_size].reshape(-1, T, F)
        X_train_static = X_resampled[:, seq_size : seq_size + static_size]
        X_train_stats = X_resampled[:, seq_size + static_size:]
        y_train = y_resampled
        
        print(f"Resampled training distribution: {np.bincount(y_train.astype(int))}")
    
    train_dataset = SepsisDataset(X_train_seq, X_train_static, X_train_stats, y_train)
    val_dataset = SepsisDataset(X_val_seq, X_val_static, X_val_stats, y_val)
    test_dataset = SepsisDataset(X_test_seq, X_test_static, X_test_stats, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
