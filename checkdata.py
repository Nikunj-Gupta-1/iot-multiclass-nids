"""
🚨 DATA QUALITY CHECK - Find the Problem
"""

import pandas as pd
import numpy as np

df = pd.read_csv('consolidated_cic_dataset_multiclass.csv')
print("🔍 DATA DIAGNOSTIC REPORT")
print("="*50)
print(f"Shape: {df.shape}")
print(f"Memory: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

# 1. Check Label distribution
print("\n📊 LABEL DISTRIBUTION:")
print(df['Label'].value_counts())

# 2. Check for NaN/Inf
print("\n❌ MISSING/INF VALUES:")
print("NaN count:", df.isna().sum().sum())
print("Inf count:", np.isinf(df.select_dtypes(include=[np.number])).sum().sum())

# 3. Check feature ranges (BAD if any are extreme)
print("\n📈 FEATURE RANGES (First 10 columns):")
numeric_cols = df.select_dtypes(include=[np.number]).columns[:10]
for col in numeric_cols:
    q99 = df[col].quantile(0.99)
    print(f"{col}: min={df[col].min():.1f}, max={df[col].max():.1f}, 99%={q99:.1f}")

# 4. Check duplicates
print("\n🔄 DUPLICATES:")
print(f"Total duplicates: {df.duplicated().sum()}")

# 5. Check class balance
print("\n⚖️ CLASS BALANCE:")
label_counts = df['Label'].value_counts()
print(f"Most common: {label_counts.max()}")
print(f"Least common: {label_counts.min()}")
print(f"Balance ratio: {label_counts.max()/label_counts.min():.1f}x")
