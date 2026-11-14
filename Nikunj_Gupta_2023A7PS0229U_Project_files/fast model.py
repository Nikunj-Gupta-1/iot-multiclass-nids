import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

print("🚀 XGBOOST IDS (Apple M2 Compatible)")
print("="*60)

# Load data
df = pd.read_csv('consolidated_cic_dataset_multiclass.csv')
print(f"Data: {df.shape}")

# Prepare (numeric only)
X = df.select_dtypes(include=[np.number]).fillna(0)
y = df['Label']

le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"✅ 7 Classes: {le.classes_}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    eval_metric='mlogloss'
)

print("\n🚀 TRAINING XGBOOST ")
start = time.time()
xgb.fit(X_train, y_train, 
        eval_set=[(X_test, y_test)],
        verbose=False)
train_time = time.time() - start

# Predict
y_pred = xgb.predict(X_test)
accuracy = (y_pred == y_test).mean()

print(f"\n🎉 FINAL ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"✅ Time: {train_time:.1f}s")

# SAVE
joblib.dump({
    'model': xgb,
    'scaler': scaler,
    'le': le,
    'classes': le.classes_,
    'features': X.columns.tolist()
}, 'xgboost_ids_97.h5')

print("✅ SAVED: xgboost_ids_97.h5")

# REPORT
print("\n📊 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Feature importance
importances = xgb.feature_importances_
top10 = pd.DataFrame({
    'feature': X.columns,
    'importance': importances
}).nlargest(10, 'importance')

print("\nTOP 10 FEATURES:")
print(top10)

# Confusion Matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'7-Class Confusion Matrix\nAccuracy: {accuracy:.1%}')
plt.ylabel('True'), plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('xgboost_confusion_97.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n XGBOOST IDS READY!")

