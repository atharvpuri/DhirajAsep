import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    print("\n--- Basic Info ---")
    print(df.info())
    
    print("\n--- Summary Statistics ---")
    print(df.describe())
    
    print("\n--- Missing Values (%) ---")
    missing = (df.isnull().sum() / len(df)) * 100
    print(missing.sort_values(ascending=False))
    
    print("\n--- Target Distribution (SepsisLabel) ---")
    print(df['SepsisLabel'].value_counts(normalize=True))
    
    # Unique Patients
    num_patients = df['Patient_ID'].nunique()
    print(f"\nNumber of unique patients: {num_patients}")
    
    # Save some basic plots
    plt.figure(figsize=(10, 6))
    sns.countplot(x='SepsisLabel', data=df)
    plt.title('Distribution of Sepsis Labels')
    plt.savefig('sepsis_distribution.png')
    
    plt.figure(figsize=(12, 8))
    missing.sort_values(ascending=False).plot(kind='bar')
    plt.title('Percentage of Missing Values per Feature')
    plt.ylabel('Percent')
    plt.tight_layout()
    plt.savefig('missing_values.png')
    
    print("\nEDA plots saved: sepsis_distribution.png, missing_values.png")

if __name__ == "__main__":
    perform_eda("j:/Ashvineya/Sepsis/dataset/Dataset.csv")
