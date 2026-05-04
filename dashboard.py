import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from model import TripleEnsembleFusionModel
import os

# Set page config
st.set_page_config(page_title="Triple-Ensemble Sepsis Early Warning", layout="wide")

st.title("🏥 Triple-Ensemble Sepsis Early Warning System")
st.markdown("""
This system combines three specialized architectures to provide early warning:
1. **LSTM Branch**: Detects temporal deterioration and trends.
2. **MLP Branch**: Learns complex feature and demographic interactions.
3. **GB-Mimic Branch**: Extracts rule-based logic from statistical summaries.
""")

# Load model
@st.cache_resource
def load_model():
    model = TripleEnsembleFusionModel(temporal_dim=34, static_dim=5, stats_dim=68)
    model_path = "best_sepsis_ensemble_model.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

# Load sample data
@st.cache_data
def load_sample_data():
    df = pd.read_csv("j:/Ashvineya/Sepsis/processed/preprocessed_data.csv")
    return df

model = load_model()
df = load_sample_data()

# Sidebar - Patient Selection
st.sidebar.header("Patient Selection")
patient_ids = df['Patient_ID'].unique()
selected_patient = st.sidebar.selectbox("Select Patient ID", patient_ids)

patient_data = df[df['Patient_ID'] == selected_patient].sort_values('Hour')

# Display Patient Info
st.header(f"Patient ID: {selected_patient}")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Age", f"{patient_data['Age'].iloc[0]*15 + 60:.0f}") 
with col2:
    st.metric("Gender", "Male" if patient_data['Gender'].iloc[0] > 0 else "Female")
with col3:
    st.metric("ICU Length of Stay", f"{patient_data['ICULOS'].max():.1f} hours")
with col4:
    sepsis_status = "POSITIVE" if patient_data['SepsisLabel'].any() else "NEGATIVE"
    st.metric("Final Sepsis Outcome", sepsis_status)

# Prediction Logic
st.header("Ensemble Risk Assessment")

temporal_cols = [col for col in df.columns if col not in ['Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'Patient_ID', 'Hour', 'ICULOS', 'SepsisLabel']]
static_cols = ['Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime']

num_hours = len(patient_data)
risk_trends = []

for h in range(1, num_hours + 1):
    window = patient_data.iloc[max(0, h-24):h]
    temp_seq = window[temporal_cols].values
    if len(temp_seq) < 24:
        temp_seq = np.pad(temp_seq, ((24 - len(temp_seq), 0), (0, 0)), mode='constant')
    
    stat_data = patient_data[static_cols].iloc[0].values
    
    # Calculate Statistical Features
    means = window[temporal_cols].mean().values
    trends = (window[temporal_cols].iloc[-1] - window[temporal_cols].iloc[0]).values / 24.0
    stats_data = np.concatenate([means, trends])
    
    with torch.no_grad():
        t_input = torch.FloatTensor(temp_seq).unsqueeze(0)
        s_input = torch.FloatTensor(stat_data).unsqueeze(0)
        st_input = torch.FloatTensor(stats_data).unsqueeze(0)
        out_class, out_reg, attn = model(t_input, s_input, st_input)
        risk_trends.append({
            'Hour': patient_data.iloc[h-1]['Hour'], 
            'BinaryRisk': out_class.item(), 
            'RiskScore': out_reg.item(),
            'Attention': attn.numpy()[0]
        })

risk_df = pd.DataFrame(risk_trends)

# Plot Risk Trend
fig, ax = plt.subplots(figsize=(10, 4))
sns.lineplot(x='Hour', y='RiskScore', data=risk_df, ax=ax, marker='o', label='Risk Score (Continuous)', color='blue')
sns.lineplot(x='Hour', y='BinaryRisk', data=risk_df, ax=ax, ls='--', label='Sepsis Probability', color='red')
ax.axhline(0.5, ls=':', color='gray')
ax.set_title("Multi-Head Sepsis Risk Trajectory")
ax.set_ylim(-0.1, 1.1)
st.pyplot(fig)

# Alerting
current_prob = risk_df['BinaryRisk'].iloc[-1]
current_score = risk_df['RiskScore'].iloc[-1]
if current_prob > 0.5:
    st.error(f"⚠️ HIGH RISK ALERT: Sepsis Probability is {current_prob:.2%}. Risk Score: {current_score:.4f}")
else:
    st.success(f"✅ Patient Stable: Sepsis Probability is {current_prob:.2%}. Risk Score: {current_score:.4f}")

# Branch Attention
st.header("Branch Importance (Fusion Attention)")
st.write("This chart shows which architecture the model relied on most for the current prediction.")

last_attn = risk_df['Attention'].iloc[-1]
attn_labels = ['LSTM (Temporal)', 'MLP (Tabular)', 'GB-Mimic (Statistical)']
fig2, ax2 = plt.subplots(figsize=(8, 4))
sns.barplot(x=attn_labels, y=last_attn, ax=ax2, palette="magma")
ax2.set_ylabel("Attention Weight")
ax2.set_title("Architecture Importance for Current Prediction")
st.pyplot(fig2)

# Vitals Trends
st.header("Vitals Monitoring")
selected_vitals = st.multiselect("Select Vitals to View", temporal_cols[:8], default=['HR', 'Resp', 'MAP', 'O2Sat'])
if selected_vitals:
    fig3, ax3 = plt.subplots(figsize=(12, 5))
    for v in selected_vitals:
        sns.lineplot(x='Hour', y=v, data=patient_data, label=v, ax=ax3)
    ax3.set_title("Vital Signs Trends (Normalized)")
    st.pyplot(fig3)
