import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import os

def run_pipeline(df, features, output_path):
    print(f"Preprocessing for {os.path.basename(output_path)}...")
    
    # 1. Feature Selection
    static_cols = ['Age', 'Gender']
    id_cols = ['Patient_ID', 'Hour', 'ICULOS', 'Unit1', 'Unit2', 'HospAdmTime']
    target_col = 'SepsisLabel'
    
    keep_cols = features + static_cols + id_cols + [target_col]
    temp_df = df[keep_cols].copy()
    
    # 2. Outlier Clipping
    num_cols = features + ['Age', 'HospAdmTime']
    for col in num_cols:
        if col in temp_df.columns:
            lower = temp_df[col].quantile(0.01)
            upper = temp_df[col].quantile(0.99)
            temp_df[col] = temp_df[col].clip(lower, upper)
    
    # 3. Missing Values (Forward Fill)
    temp_df[features] = temp_df.groupby('Patient_ID')[features].ffill()
    
    # Fill remaining NaNs with median
    imputer = SimpleImputer(strategy='median')
    temp_df[features + static_cols] = imputer.fit_transform(temp_df[features + static_cols])
    
    # 4. Scaling
    scaler = StandardScaler()
    temp_df[features + static_cols] = scaler.fit_transform(temp_df[features + static_cols])
    
    # 5. Early Warning Labels (6h)
    onset_times = temp_df[temp_df['SepsisLabel'] == 1].groupby('Patient_ID')['Hour'].min().reset_index()
    onset_times.rename(columns={'Hour': 'onset_hour'}, inplace=True)
    temp_df = temp_df.merge(onset_times, on='Patient_ID', how='left')
    
    mask = (temp_df['onset_hour'].notnull()) & \
           (temp_df['Hour'] >= temp_df['onset_hour'] - 6) & \
           (temp_df['Hour'] <= temp_df['onset_hour'])
    temp_df.loc[mask, 'SepsisLabel'] = 1
    temp_df.drop(columns=['onset_hour'], inplace=True)
    
    temp_df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")

def preprocess_all(file_path, output_dir):
    print(f"Loading raw data from {file_path}...")
    raw_df = pd.read_csv(file_path)
    if 'Unnamed: 0' in raw_df.columns:
        raw_df = raw_df.drop(columns=['Unnamed: 0'])
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Normal Features: Vitals only
    normal_vitals = ['HR', 'MAP', 'SBP', 'DBP', 'Resp', 'Temp', 'O2Sat']
    run_pipeline(raw_df, normal_vitals, os.path.join(output_dir, 'preprocessed_normal.csv'))
    
    # Heavy Features: Vitals + Best Labs
    heavy_features = ['HR', 'MAP', 'SBP', 'DBP', 'Resp', 'Temp', 'O2Sat', 
                      'Creatinine', 'WBC', 'Platelets', 'Glucose', 'HCO3', 'pH', 'Potassium', 'Calcium']
    run_pipeline(raw_df, heavy_features, os.path.join(output_dir, 'preprocessed_heavy.csv'))

if __name__ == "__main__":
    preprocess_all("j:/Ashvineya/Sepsis/dataset/Dataset.csv", "j:/Ashvineya/Sepsis/processed")
