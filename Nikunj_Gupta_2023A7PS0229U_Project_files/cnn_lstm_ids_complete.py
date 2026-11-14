

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, precision_recall_fscore_support,
                            roc_curve, auc, roc_auc_score)
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential, Model
from keras.layers import (Conv1D, MaxPooling1D, LSTM, Dense, 
                                     Dropout, Bidirectional, Input, 
                                     BatchNormalization, Flatten)
from keras.optimizers import Adam
from keras.callbacks import (EarlyStopping, ReduceLROnPlateau, 
                                       ModelCheckpoint, TensorBoard)
from keras.utils import to_categorical
import time
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("="*80)
print("NETWORK INTRUSION DETECTION SYSTEM - CNN-LSTM IMPLEMENTATION")
print("="*80)
print("\nLibraries imported successfully!")
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")


class NetworkIDSDataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for network intrusion detection
    """

    def __init__(self, label_column='Label'):
        self.label_column = label_column
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.class_names = None

    def load_data(self, file_path):
        """Load dataset from CSV file"""
        print(f"\n[INFO] Loading dataset from: {file_path}")
        df = pd.read_csv(file_path)
        print(f"[INFO] Dataset shape: {df.shape}")
        print(f"[INFO] Columns: {df.columns.tolist()[:10]}... (showing first 10)")
        return df

    def clean_data(self, df):
        """Clean dataset by handling missing values and infinite values"""
        print("\n[INFO] Cleaning data...")

        # Replace infinite values with NaN
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Get initial shape
        initial_shape = df.shape

        # Remove columns with >50% missing values
        threshold = 0.5
        missing_pct = df.isnull().sum() / len(df)
        cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
        if cols_to_drop:
            print(f"[INFO] Dropping {len(cols_to_drop)} columns with >{threshold*100}% missing values")
            df.drop(columns=cols_to_drop, inplace=True)

        # Fill remaining missing values with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)

        # Remove duplicate rows
        initial_rows = len(df)
        df.drop_duplicates(inplace=True)
        removed_duplicates = initial_rows - len(df)

        print(f"[INFO] Removed {removed_duplicates} duplicate rows")
        print(f"[INFO] Final shape after cleaning: {df.shape}")

        return df

    def encode_labels(self, df):
        """Encode labels and separate features"""
        print("\n[INFO] Encoding labels...")

        # Separate features and labels
        if self.label_column not in df.columns:
            raise ValueError(f"Label column '{self.label_column}' not found in dataset")

        X = df.drop(columns=[self.label_column])
        y = df[self.label_column]

        # Remove non-numeric columns from features
        X = X.select_dtypes(include=[np.number])

        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.class_names = self.label_encoder.classes_
        self.feature_names = X.columns.tolist()

        # Print class distribution
        unique, counts = np.unique(y_encoded, return_counts=True)
        print(f"\n[INFO] Class Distribution:")
        for i, (label, count) in enumerate(zip(self.class_names, counts)):
            print(f"  Class {i} ({label}): {count} samples ({count/len(y)*100:.2f}%)")

        return X.values, y_encoded

    def scale_features(self, X_train, X_test=None):
        """Standardize features using StandardScaler"""
        print("\n[INFO] Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)

        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled

        return X_train_scaled

    def handle_class_imbalance(self, X, y, sampling_strategy='auto'):
        """Apply SMOTE to handle class imbalance"""
        print("\n[INFO] Applying SMOTE for class imbalance...")
        print(f"[INFO] Original shape: {X.shape}")

        smote = SMOTE(random_state=42, k_neighbors=5, sampling_strategy=sampling_strategy)
        X_balanced, y_balanced = smote.fit_resample(X, y)

        print(f"[INFO] Balanced shape: {X_balanced.shape}")

        # Print new class distribution
        unique, counts = np.unique(y_balanced, return_counts=True)
        print(f"\n[INFO] Balanced Class Distribution:")
        for i, count in zip(unique, counts):
            print(f"  Class {i} ({self.class_names[i]}): {count} samples")

        return X_balanced, y_balanced


class HybridCNNLSTMModel:
    """
    Hybrid CNN-LSTM architecture for network intrusion detection
    """

    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None

    def build_model(self):
        """Build hybrid CNN-LSTM architecture"""
        print("\n[INFO] Building Hybrid CNN-LSTM Model...")

        model = Sequential([
            # First CNN block
            Conv1D(filters=64, kernel_size=3, activation='relu', 
                   input_shape=self.input_shape, padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),

            # Second CNN block
            Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),

            # Third CNN block for deeper feature extraction
            Conv1D(filters=256, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            Dropout(0.3),

            # Bidirectional LSTM for temporal patterns
            Bidirectional(LSTM(100, return_sequences=False, 
                              dropout=0.2, recurrent_dropout=0.2)),
            BatchNormalization(),
            Dropout(0.3),

            # Dense layers for classification
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),

            Dense(64, activation='relu'),
            Dropout(0.2),

            # Output layer
            Dense(self.num_classes, activation='softmax')
        ])

        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 
                    tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall'),
                    tf.keras.metrics.AUC(name='auc')]
        )

        self.model = model

        print("\n[INFO] Model Architecture:")
        print(model.summary())

        # Calculate total parameters
        total_params = model.count_params()
        print(f"\n[INFO] Total trainable parameters: {total_params:,}")

        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the model with callbacks"""
        print("\n[INFO] Training model...")

        # Define callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=8,
            min_lr=0.00001,
            verbose=1
        )

        model_checkpoint = ModelCheckpoint(
            'best_cnn_lstm_ids_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )

        # Train model
        start_time = time.time()

        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr, model_checkpoint],
            verbose=1
        )

        training_time = time.time() - start_time
        print(f"\n[INFO] Training completed in {training_time:.2f} seconds")
        print(f"[INFO] Training time per epoch: {training_time/len(self.history.history['loss']):.2f} seconds")

        return self.history

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        print("\n[INFO] Evaluating model...")

        # Get predictions
        start_time = time.time()
        y_pred_proba = self.model.predict(X_test)
        inference_time = time.time() - start_time

        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test, axis=1)

        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )

        print(f"\n[INFO] Model Performance:")
        print(f"  Accuracy: {accuracy*100:.2f}%")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  Inference time: {inference_time:.4f}s for {len(X_test)} samples")
        print(f"  Avg inference time per sample: {inference_time/len(X_test)*1000:.2f}ms")

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'inference_time': inference_time
        }


class ModelEvaluator:
    """
    Comprehensive model evaluation and visualization
    """

    def __init__(self, class_names):
        self.class_names = class_names

    def plot_training_history(self, history):
        """Plot training and validation metrics"""
        print("\n[INFO] Plotting training history...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)

        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
        axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Loss
        axes[0, 1].plot(history.history['loss'], label='Train Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Precision
        axes[1, 0].plot(history.history['precision'], label='Train Precision')
        axes[1, 0].plot(history.history['val_precision'], label='Val Precision')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # Recall
        axes[1, 1].plot(history.history['recall'], label='Train Recall')
        axes[1, 1].plot(history.history['val_recall'], label='Val Recall')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("[INFO] Training history plot saved as 'training_history.png'")

    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        print("\n[INFO] Plotting confusion matrix...")

        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=16)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("[INFO] Confusion matrix saved as 'confusion_matrix.png'")

    def generate_classification_report(self, y_true, y_pred):
        """Generate detailed classification report"""
        print("\n[INFO] Classification Report:")
        print("="*80)

        report = classification_report(y_true, y_pred, 
                                      target_names=self.class_names,
                                      digits=4)
        print(report)

        # Save to file
        with open('classification_report.txt', 'w') as f:
            f.write("NETWORK INTRUSION DETECTION SYSTEM - CLASSIFICATION REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(report)

        print("[INFO] Classification report saved as 'classification_report.txt'")

        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=range(len(self.class_names))
        )

        metrics_df = pd.DataFrame({
            'Class': self.class_names,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Support': support
        })

        print("\n[INFO] Per-Class Metrics:")
        print(metrics_df.to_string(index=False))

        return metrics_df


def main_pipeline(data_path, label_column='Label'):
    """
    Main execution pipeline for the IDS
    """

    print("\n" + "="*80)
    print("STARTING NETWORK INTRUSION DETECTION PIPELINE")
    print("="*80)

    # Initialize components
    preprocessor = NetworkIDSDataPreprocessor(label_column=label_column)

    # Step 1: Load data
    df = preprocessor.load_data(data_path)

    # Step 2: Clean data
    df_clean = preprocessor.clean_data(df)

    # Step 3: Encode labels and extract features
    X, y = preprocessor.encode_labels(df_clean)
    num_classes = len(preprocessor.class_names)

    # Step 4: Split data
    print("\n[INFO] Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"[INFO] Training set size: {X_train.shape}")
    print(f"[INFO] Test set size: {X_test.shape}")

    # Step 5: Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)

    # Step 6: Handle class imbalance
    X_train_balanced, y_train_balanced = preprocessor.handle_class_imbalance(
        X_train_scaled, y_train
    )

    # Step 7: Reshape for CNN-LSTM
    print("\n[INFO] Reshaping data for CNN-LSTM input...")
    X_train_reshaped = X_train_balanced.reshape(
        (X_train_balanced.shape[0], X_train_balanced.shape[1], 1)
    )
    X_test_reshaped = X_test_scaled.reshape(
        (X_test_scaled.shape[0], X_test_scaled.shape[1], 1)
    )

    # Convert labels to categorical
    y_train_cat = to_categorical(y_train_balanced, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)

    print(f"[INFO] Final training shape: {X_train_reshaped.shape}")
    print(f"[INFO] Final test shape: {X_test_reshaped.shape}")

    # Step 8: Build model
    input_shape = (X_train_reshaped.shape[1], 1)
    model_builder = HybridCNNLSTMModel(input_shape, num_classes)
    model = model_builder.build_model()

    # Step 9: Train model
    history = model_builder.train(
        X_train_reshaped, y_train_cat,
        X_test_reshaped, y_test_cat,
        epochs=10,
        batch_size=32
    )

    # Step 10: Evaluate model
    results = model_builder.evaluate(X_test_reshaped, y_test_cat)

    # Step 11: Visualization and reporting
    evaluator = ModelEvaluator(preprocessor.class_names)
    evaluator.plot_training_history(history)
    evaluator.plot_confusion_matrix(results['y_true'], results['y_pred'])
    metrics_df = evaluator.generate_classification_report(
        results['y_true'], results['y_pred']
    )

    # Step 12: Save results
    print("\n[INFO] Saving results...")
    metrics_df.to_csv('per_class_metrics.csv', index=False)

    # Create summary report
    summary = {
        'Overall Accuracy': results['accuracy'],
        'Weighted Precision': results['precision'],
        'Weighted Recall': results['recall'],
        'Weighted F1-Score': results['f1_score'],
        'Total Inference Time (s)': results['inference_time'],
        'Avg Inference Time per Sample (ms)': results['inference_time']/len(X_test)*1000,
        'Number of Classes': num_classes,
        'Training Samples': len(X_train_balanced),
        'Test Samples': len(X_test),
        'Number of Features': X.shape[1]
    }

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv('model_summary.csv', index=False)

    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\n[INFO] Generated files:")
    print("  1. best_cnn_lstm_ids_model.h5 - Trained model")
    print("  2. training_history.png - Training metrics visualization")
    print("  3. confusion_matrix.png - Confusion matrix")
    print("  4. classification_report.txt - Detailed classification metrics")
    print("  5. per_class_metrics.csv - Per-class performance metrics")
    print("  6. model_summary.csv - Overall model summary")

    return model_builder, preprocessor, results


# Example usage
if __name__ == "__main__":
    # IMPORTANT: Update this path to your dataset location
    DATA_PATH = "consolidated_cic_dataset_multiclass.csv"  # Update this!
    LABEL_COLUMN = "Label"  
    print("Running...")
    
    try:
        model, preprocessor, results = main_pipeline(DATA_PATH, LABEL_COLUMN)
        print("\n[SUCCESS] Model training and evaluation completed!")
    except FileNotFoundError:
        print("\n[ERROR] Dataset file not found!")
        print("Please update the DATA_PATH variable with the correct path to your dataset.")
        print("\nDataset can be downloaded from:")
        print("https://www.kaggle.com/datasets/mostafaaliogab/cic-iot-diad-2024-dataset?resource=download")
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {str(e)}")
