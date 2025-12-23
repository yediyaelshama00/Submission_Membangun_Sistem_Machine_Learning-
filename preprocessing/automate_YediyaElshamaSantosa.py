import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def run_preprocessing(input_file='../diabetes_raw.csv', output_file='diabetes_preprocessed.csv'):
    """
    Fungsi otomatis untuk memproses data diabetes:
    1. Imputasi nilai 0 (Missing Values)
    2. Penghapusan Duplikat
    3. Trimming Outlier (IQR)
    4. Standarisasi (Scaling)
    """
    print("Mulai proses otomatisasi preprocessing...")

    # 1. Memuat Dataset
    if not os.path.exists(input_file):
        print(f"Error: File {input_file} tidak ditemukan!")
        return
    
    df = pd.read_csv(input_file)
    
    # 2. Menangani Nilai 0 (Imputasi Median)
    kolom_kritis = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[kolom_kritis] = df[kolom_kritis].replace(0, np.nan)
    for col in kolom_kritis:
        df[col] = df[col].fillna(df[col].median())
        
    # 3. Menghapus Duplikat
    df = df.drop_duplicates()
    
    # 4. Trimming Outlier dengan Metode IQR
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    df = df[~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)]
    
    # 5. Standarisasi Fitur
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Menggabungkan kembali hasil scaling dengan target
    df_final = pd.DataFrame(X_scaled, columns=X.columns)
    df_final['Outcome'] = y.values
    
    # 6. Menyimpan Hasil
    df_final.to_csv(output_file, index=False)
    print(f"Sukses! Data bersih disimpan di: {output_file}")
    print(f"Ukuran data akhir: {df_final.shape}")

if __name__ == "__main__":
    # Menjalankan fungsi utama
    run_preprocessing()