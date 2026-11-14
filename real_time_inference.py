import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import json
import sys
import os
import warnings
from datetime import datetime
from pathlib import Path

# Platform-specific imports
if sys.platform == 'darwin':  # macOS
    try:
        import scapy
        from scapy.all import sniff, IP, TCP, UDP, ICMP
        print("[INFO] macOS detected - using Scapy for packet capture")
    except ImportError:
        print("[WARNING] Scapy not installed. Install with: pip install scapy")
elif sys.platform == 'win32':  # Windows
    try:
        import scapy
        from scapy.all import sniff, IP, TCP, UDP, ICMP
        print("[INFO] Windows detected - using Scapy for packet capture")
    except ImportError:
        print("[WARNING] Scapy not installed. Install with: pip install scapy-windows")
else:
    print("[INFO] Linux detected")

warnings.filterwarnings('ignore')

print("="*80)
print("REAL-TIME NETWORK INTRUSION DETECTION - INFERENCE MODULE")
print("="*80)


class NetworkFlowExtractor:

    def __init__(self):
        self.flows = {}
        self.feature_names = [
            'Flow duration', 'total Fwd Packet', 'total Bwd packets',
            'total Length of Fwd Packet', 'total Length of Bwd Packet',
            'Fwd Packet Length Min', 'Fwd Packet Length Max',
            'Fwd Packet Length Mean', 'Fwd Packet Length Std',
            'Bwd Packet Length Min', 'Bwd Packet Length Max',
            'Bwd Packet Length Mean', 'Bwd Packet Length Std',
            'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean',
            'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
            'Fwd IAT Min', 'Fwd IAT Max', 'Fwd IAT Mean',
            'Fwd IAT Std', 'Fwd IAT Total', 'Bwd IAT Min',
            'Bwd IAT Max', 'Bwd IAT Mean', 'Bwd IAT Std',
            'Bwd IAT Total', 'Fwd PSH flags', 'Bwd PSH Flags',
            'Fwd URG Flags', 'Bwd URG Flags', 'Fwd Header Length',
            'Bwd Header Length', 'FWD Packets/s', 'Bwd Packets/s',
            'Packet Length Min', 'Packet Length Max',
            'Packet Length Mean', 'Packet Length Std',
            'Packet Length Variance', 'FIN Flag Count', 'SYN Flag Count',
            'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count',
            'URG Flag Count', 'CWR Flag Count', 'ECE Flag Count',
            'down/Up Ratio', 'Average Packet Size',
            'Fwd Segment Size Avg', 'Bwd Segment Size Avg',
            'Fwd Bytes/Bulk Avg', 'Fwd Packet/Bulk Avg',
            'Fwd Bulk Rate Avg', 'Bwd Bytes/Bulk Avg',
            'Bwd Packet/Bulk Avg', 'Bwd Bulk Rate Avg',
            'Subflow Fwd Packets', 'Subflow Fwd Bytes',
            'Subflow Bwd Packets', 'Subflow Bwd Bytes',
            'Fwd Init Win bytes', 'Bwd Init Win bytes',
            'Fwd Act Data Pkts', 'Fwd Seg Size Min',
            'Active Min', 'Active Mean', 'Active Max', 'Active Std',
            'Idle Min', 'Idle Mean', 'Idle Max', 'Idle Std'
            # Add remaining features to reach ~80
        ]

    def extract_from_csv(self, csv_file):
        df = pd.read_csv(csv_file)

        # Keep only numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df_numeric = df[numeric_cols]

        # Handle missing values
        df_numeric.fillna(df_numeric.median(), inplace=True)
        df_numeric.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_numeric.fillna(df_numeric.median(), inplace=True)

        return df_numeric.values

    def create_synthetic_flow(self, attack_type='benign'):
        # Generate realistic flow statistics for testing 1
        flow_duration = np.random.randint(100, 10000)
        fwd_packets = np.random.randint(1, 200)
        bwd_packets = np.random.randint(1, 200)

        # Attack types have different characteristics
        if attack_type == 'ddos':
            fwd_packets = np.random.randint(500, 5000)
            bwd_packets = np.random.randint(1, 50)
        elif attack_type == 'dos':
            fwd_packets = np.random.randint(300, 3000)
            bwd_packets = np.random.randint(1, 100)
        elif attack_type == 'brute_force':
            fwd_packets = np.random.randint(100, 500)
            bwd_packets = np.random.randint(50, 500)

        # Create feature vector (80 features)
        features = np.zeros(80)
        features[0] = flow_duration
        features[1] = fwd_packets
        features[2] = bwd_packets
        features[3] = fwd_packets * np.random.randint(100, 1000)
        features[4] = bwd_packets * np.random.randint(100, 1000)

        # Random fill remaining features
        for i in range(5, 80):
            features[i] = np.random.rand() * np.random.randint(1, 100)

        return features


class RealTimeIDSPredictor:

    def __init__(self, model_path='xgboost_ids_97.h5', 
                 scaler_path=None, encoder_path=None):
        self.model = None
        self.scaler = StandardScaler()
        self.encoder = LabelEncoder()
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.encoder_path = encoder_path

        # Class names for CIC IoT-DIAD dataset
        self.class_names = np.array([
            'Brute Force', 'DDoS', 'DoS', 'Mirai',
            'Normal', 'Reconnaissance', 'Spoofing', 'Web-based'
        ])

        # Load model and preprocessors
        self.load_model()

    def load_model(self):
        print(f"\n[INFO] Loading model from: {self.model_path}")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        try:
            self.model = keras.models.load_model(self.model_path)
            print(f"[SUCCESS] Model loaded successfully")
            print(f"[INFO] Model input shape: {self.model.input_shape}")
            print(f"[INFO] Model output shape: {self.model.output_shape}")
        except Exception as e:
            raise ValueError(f"Error loading model: {str(e)}")

    def preprocess_flow(self, flow_features):
        # Handle both single and batch inputs
        if flow_features.ndim == 1:
            flow_features = flow_features.reshape(1, -1)

        # Scale features
        flow_scaled = self.scaler.fit_transform(flow_features)

        # Reshape for CNN-LSTM: (batch_size, timesteps, features)
        flow_reshaped = flow_scaled.reshape(
            (flow_scaled.shape[0], flow_scaled.shape[1], 1)
        )

        return flow_reshaped

    def predict_single_flow(self, flow_features, confidence_threshold=0.5):

        # Preprocess
        flow_preprocessed = self.preprocess_flow(flow_features)

        # Make prediction
        prediction_proba = self.model.predict(
            flow_preprocessed, verbose=0
        )[0]

        predicted_class = np.argmax(prediction_proba)
        confidence = prediction_proba[predicted_class]
        attack_type = self.class_names[predicted_class]

        # Determine threat level
        is_threat = attack_type != 'Normal'
        threat_level = 'CRITICAL' if confidence > 0.95 and is_threat else \
                      'HIGH' if confidence > 0.85 and is_threat else \
                      'MEDIUM' if confidence > 0.7 and is_threat else \
                      'LOW' if is_threat else 'NONE'

        result = {
            'timestamp': datetime.now().isoformat(),
            'predicted_attack': attack_type,
            'confidence': float(confidence),
            'threat_level': threat_level,
            'is_anomaly': is_threat,
            'all_predictions': {
                self.class_names[i]: float(prediction_proba[i])
                for i in range(len(self.class_names))
            }
        }

        return result

    def predict_batch(self, flows_batch, verbose=True):
 
        print(f"\n[INFO] Processing batch of {len(flows_batch)} flows...")

        # Preprocess batch
        flows_preprocessed = self.preprocess_flow(flows_batch)

        # Make predictions
        predictions_proba = self.model.predict(
            flows_preprocessed, verbose=0 if not verbose else 1
        )

        results = []
        for i, pred_proba in enumerate(predictions_proba):
            predicted_class = np.argmax(pred_proba)
            confidence = pred_proba[predicted_class]
            attack_type = self.class_names[predicted_class]
            is_threat = attack_type != 'Normal'

            result = {
                'flow_id': i,
                'predicted_attack': attack_type,
                'confidence': float(confidence),
                'is_anomaly': is_threat,
                'all_predictions': {
                    self.class_names[j]: float(pred_proba[j])
                    for j in range(len(self.class_names))
                }
            }
            results.append(result)

        return results

    def explain_prediction(self, result):
        explanation = f"""
╔════════════════════════════════════════════════════════════════╗
║              NETWORK INTRUSION DETECTION RESULT                ║
╚════════════════════════════════════════════════════════════════╝

Timestamp:          {result['timestamp']}
Predicted Attack:   {result['predicted_attack']}
Threat Level:       {result['threat_level']}
Confidence:         {result['confidence']*100:.2f}%

Is Anomaly:         {'YES ⚠️' if result['is_anomaly'] else 'NO ✓'}

All Predictions:
"""
        for attack_type, prob in sorted(
            result['all_predictions'].items(),
            key=lambda x: x[1],
            reverse=True
        ):
            bar_length = int(prob * 30)
            bar = '█' * bar_length + '░' * (30 - bar_length)
            explanation += f"  {attack_type:20} {bar} {prob*100:5.2f}%\n"

        explanation += "\n" + "="*60 + "\n"

        return explanation


class RealTimeMonitor:


    def __init__(self, predictor, output_file='intrusion_detections.json'):
   
        self.predictor = predictor
        self.output_file = output_file
        self.detections = []

    def log_detection(self, result):
        if result['is_anomaly']:
            self.detections.append(result)

            # Save to file
            with open(self.output_file, 'a') as f:
                f.write(json.dumps(result) + '\n')

            print(f"\n[ALERT] {result['threat_level']}: {result['predicted_attack']}")
            print(f"[ALERT] Confidence: {result['confidence']*100:.2f}%")

    def get_detection_summary(self):
        if not self.detections:
            return "No threats detected yet."

        summary = f"\nDetection Summary\n"
        summary += f"Total Detections: {len(self.detections)}\n\n"

        # Count by attack type
        attack_counts = {}
        for detection in self.detections:
            attack = detection['predicted_attack']
            attack_counts[attack] = attack_counts.get(attack, 0) + 1

        for attack, count in sorted(attack_counts.items(), key=lambda x: x[1], reverse=True):
            summary += f"  {attack}: {count}\n"

        return summary


def test_real_time_prediction():

    print("\n" + "="*80)
    print("TESTING REAL-TIME PREDICTION SYSTEM")
    print("="*80)

    try:
        # Initialize predictor
        predictor = RealTimeIDSPredictor(
            model_path='xgboost_ids_97.h5'
        )

        # Initialize monitor
        monitor = RealTimeMonitor(
            predictor,
            output_file='intrusion_detections.json'
        )

        # Test with synthetic flows
        print("\n[TEST] Testing with synthetic network flows...")

        flow_extractor = NetworkFlowExtractor()

        # Generate benign flow
        print("\n1. Testing BENIGN flow:")
        benign_flow = flow_extractor.create_synthetic_flow('benign')
        result = predictor.predict_single_flow(benign_flow)
        print(predictor.explain_prediction(result))
        monitor.log_detection(result)

        # Generate DDoS flow
        print("\n2. Testing DDoS ATTACK flow:")
        ddos_flow = flow_extractor.create_synthetic_flow('ddos')
        result = predictor.predict_single_flow(ddos_flow)
        print(predictor.explain_prediction(result))
        monitor.log_detection(result)

        # Generate DoS flow
        print("\n3. Testing DoS ATTACK flow:")
        dos_flow = flow_extractor.create_synthetic_flow('dos')
        result = predictor.predict_single_flow(dos_flow)
        print(predictor.explain_prediction(result))
        monitor.log_detection(result)

        # Batch prediction
        print("\n4. Testing BATCH prediction (10 flows):")
        batch_flows = np.array([
            flow_extractor.create_synthetic_flow('benign') for _ in range(7)
        ] + [
            flow_extractor.create_synthetic_flow('ddos') for _ in range(2)
        ] + [
            flow_extractor.create_synthetic_flow('dos') for _ in range(1)
        ])

        batch_results = predictor.predict_batch(batch_flows, verbose=False)
        threat_count = sum(1 for r in batch_results if r['is_anomaly'])
        print(f"Batch Results: {threat_count}/{len(batch_results)} threats detected")

        # Detection summary
        print(monitor.get_detection_summary())

    except FileNotFoundError as e:
        print(f"\n[ERROR] {str(e)}")
        print("\nMake sure 'best_cnn_lstm_ids_model.h5' is in the current directory")
        print("Generate it by running: python cnn_lstm_ids_complete.py")


def main():

    if len(sys.argv) > 1:
        if sys.argv[1] == 'test':
            test_real_time_prediction()
        elif sys.argv[1] == 'predict':
            # Custom CSV for prediction
            if len(sys.argv) > 2:
                csv_file = sys.argv[2]
                predictor = RealTimeIDSPredictor()
                extractor = NetworkFlowExtractor()

                print(f"\n[INFO] Loading flows from: {csv_file}")
                flows = extractor.extract_from_csv(csv_file)

                print(f"[INFO] Processing {len(flows)} flows...")
                results = predictor.predict_batch(flows)

                # Summary
                threats = sum(1 for r in results if r['is_anomaly'])
                print(f"\n[SUMMARY] Found {threats}/{len(results)} threats")
            else:
                print("Usage: python real_time_inference.py predict <csv_file>")
        else:
            print("Usage:")
            print("  python real_time_inference.py test")
            print("  python real_time_inference.py predict <csv_file>")
    else:
        # Run tests by default
        test_real_time_prediction()


if __name__ == "__main__":
    main()
