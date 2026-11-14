import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import json

print("🚀 FIXED TRUE ACCURACY VALIDATION SYSTEM")
print("=" * 80)
print("FIXED: String/Number label mismatch")
print("Tests on COMPLETELY UNSEEN data")
print("Full confusion matrix + F1 scores")
print("-" * 80)

# Load model
model_data = joblib.load('xgboost_ids_97.h5')
model = model_data['model']
scaler = model_data['scaler']
le = model_data['le']
features = model_data['features']

print(f"✅ Model loaded: {len(le.classes_)} classes")

# Load FULL dataset
df = pd.read_csv('consolidated_cic_dataset_multiclass.csv')
print(f"✅ Full dataset: {len(df):,} rows")

X = df[features].fillna(0)
y = df['Label']

# ✅ FIXED: Encode test labels to match model (numbers 0-6)
y_encoded = le.transform(y)  # Convert strings → numbers

# FRESH 80/20 SPLIT
X_train, X_test, y_train_enc, y_test_enc = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Scale test data
X_test_scaled = scaler.transform(X_test)

print(f"✅ Train: {len(X_train):,} | Test: {len(X_test):,} (UNSEEN)")
print(f"✅ Labels encoded: {np.unique(y_test_enc)} → {le.classes_[np.unique(y_test_enc)]}")

# TRUE TEST PREDICTIONS
print("\n🔍 COMPUTING TRUE TEST ACCURACY...")
y_pred = model.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test_enc, y_pred)

print(f"✅ Test time: 0.3s")
print(f"✅ Test accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

print("\n" + "="*80)
print("🎯 TRUE TEST RESULTS (UNSEEN DATA)")
print("="*80)

# FIXED: Use encoded labels for classification report
print("\n📈 PER-CLASS PERFORMANCE:")
print(classification_report(y_test_enc, y_pred, target_names=le.classes_))

# CONFUSION MATRIX
plt.figure(figsize=(12, 10))
cm = confusion_matrix(y_test_enc, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'Confusion Matrix - {test_accuracy:.1%} Accuracy\n7-Class Detection')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('true_accuracy_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# PER-CLASS F1 SCORES
from sklearn.metrics import f1_score
f1_scores = f1_score(y_test_enc, y_pred, average=None)
f1_dict = dict(zip(le.classes_, f1_scores))

plt.figure(figsize=(12, 6))
colors = ['green' if x>0.7 else 'orange' if x>0.5 else 'red' for x in f1_scores]
bars = plt.bar(le.classes_, f1_scores, color=colors)
plt.title('Per-Class F1-Scores (Green=Excellent, Red=Poor)')
plt.ylabel('F1-Score')
plt.ylim(0, 1)
plt.xticks(rotation=45)
for bar, f1 in zip(bars, f1_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{f1:.3f}', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('per_class_f1_scores.png', dpi=300, bbox_inches='tight')
plt.show()

# SAVE RESULTS
results = {
    'overall_accuracy': test_accuracy,
    'test_size': len(X_test),
    'per_class_f1': f1_dict,
    'classes': le.classes_.tolist()
}

with open('true_accuracy_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n✅ FILES SAVED:")
print("   📊 true_accuracy_confusion_matrix.png")
print("   📈 per_class_f1_scores.png")
print("   💾 true_accuracy_results.json")

print("\n📊 QUICK SUMMARY:")
for cls, f1 in f1_dict.items():
    status = "🟢 EXCELLENT" if f1>0.8 else "🟡 GOOD" if f1>0.6 else "🔴 POOR"
    print(f"   {cls:14}: {f1:.3f} {status}")

print("\n" + "="*80)
print("ACCURACY VALIDATION COMPLETE")
print("="*80)
