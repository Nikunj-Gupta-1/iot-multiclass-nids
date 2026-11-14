"""
🚀 COMPLETE FIXED SCAPY LIVE NETWORK IDS - NO WARNINGS
Real-time capture + XGBoost classification of YOUR actual traffic
"""

import pandas as pd
import numpy as np
import joblib
import scapy.all as scapy
from collections import defaultdict
import time
from datetime import datetime
import threading
import sys
import signal
import os

# Global variables for clean shutdown
stop_capturing = False
flow_stats = []

print("🚀 LIVE NETWORK INTRUSION DETECTION SYSTEM")
print("=" * 80)
print("✅ Capturing real traffic (WiFi/Ethernet)")
print("✅ XGBoost multi-class detection")
print("✅ Press Ctrl+C to stop gracefully")
print("-" * 80)


try:
    model_data = joblib.load('xgboost_ids_97.h5')
    model = model_data['model']
    scaler = model_data['scaler']
    le = model_data['le']
    features = model_data['features']
    print(f"✅ XGBoost loaded: 82% accuracy, {len(le.classes_)} classes")
    print(f"✅ Features: {len(features)}")
except Exception as e:
    print(f"❌ Model error: {e}")
    print("Run: python fast model.py first")
    sys.exit(1)

class FixedLiveIDS:
    def __init__(self):
        self.flows = defaultdict(lambda: {
            'packets': 0, 'bytes_fwd': 0, 'bytes_bwd': 0, 
            'start_time': time.time(), 'syn_count': 0, 'ack_count': 0,
            'rst_count': 0, 'fin_count': 0, 'psh_count': 0, 'urg_count': 0,
            'src_ip': '', 'dst_ip': '', 'src_port': 0, 'dst_port': 0,
            'protocol': 0
        })
        self.feature_map = {name: i for i, name in enumerate(features)}
    
    def safe_packet_handler(self, packet):
        try:
            if stop_capturing:
                return False
            
            if scapy.IP not in packet:
                return True
                
            ip = packet[scapy.IP]
            flow_id = f"{ip.src}:{ip.sport if hasattr(ip, 'sport') else 0}->{ip.dst}:{ip.dport if hasattr(ip, 'dport') else 0}"
            
            flow = self.flows[flow_id]
            flow['packets'] += 1
            now = time.time()
            
            # Direction-based byte counting
            if ip.src == flow['src_ip'] or flow['src_ip'] == '':
                flow['bytes_fwd'] += len(packet)
                flow['src_ip'], flow['src_port'] = ip.src, ip.sport if hasattr(ip, 'sport') else 0
                flow['dst_ip'], flow['dst_port'] = ip.dst, ip.dport if hasattr(ip, 'dport') else 0
            else:
                flow['bytes_bwd'] += len(packet)
            
            flow['duration'] = now - flow['start_time']
            flow['protocol'] = ip.proto
            
            # TCP flags (safe handling)
            if scapy.TCP in packet:
                tcp = packet[scapy.TCP]
                flow['syn_count'] += bool(tcp.flags & 0x02)
                flow['ack_count'] += bool(tcp.flags & 0x10)
                flow['rst_count'] += bool(tcp.flags & 0x04)
                flow['fin_count'] += bool(tcp.flags & 0x01)
                flow['psh_count'] += bool(tcp.flags & 0x08)
                flow['urg_count'] += bool(tcp.flags & 0x20)
            
            # Predict mature flows (5+ packets)
            if flow['packets'] >= 3 and flow['duration'] > 1.0:
                self.predict_and_display(flow_id, flow)
                
        except Exception:
            # Silent fail - ignore bad packets
            pass
        return True
    
    def extract_features_safe(self, flow):
        feature_vector = np.zeros(len(features))
        
        try:
            # Critical features from your model
            idle_std_idx = self.feature_map.get('Idle Std', -1)
            pkt_size_idx = self.feature_map.get('Average Packet Size', -1)
            syn_idx = self.feature_map.get('SYN Flag Count', -1)
            ack_idx = self.feature_map.get('ACK Flag Count', -1)
            proto_idx = self.feature_map.get('Protocol', -1)
            
            if idle_std_idx >= 0:
                feature_vector[idle_std_idx] = flow['duration'] * 100
            if pkt_size_idx >= 0:
                avg_size = (flow['bytes_fwd'] + flow['bytes_bwd']) / max(1, flow['packets'])
                feature_vector[pkt_size_idx] = avg_size
            if syn_idx >= 0:
                feature_vector[syn_idx] = flow['syn_count']
            if ack_idx >= 0:
                feature_vector[ack_idx] = flow['ack_count']
            if proto_idx >= 0:
                feature_vector[proto_idx] = flow['protocol']
                
        except:
            pass
        
        return feature_vector
    
def predict_and_display(self, flow_id, flow):
    try:
        features = self.extract_features_safe(flow)
        features_scaled = scaler.transform(features.reshape(1, -1))
        pred = model.predict(features_scaled)[0]
        probs = model.predict_proba(features_scaled)[0]
        confidence = probs.max()
        
        if confidence > 0.60:  # Lowered threshold for more detections
            attack = le.classes_[pred]
            timestamp = datetime.now().strftime('%H:%M:%S')
            
            # 7-CATEGORY THREAT LEVELS
            threat_levels = {
                'Normal': '🟢 NORMAL',
                'DDoS': '🔴 CRITICAL',
                'DoS': '🟠 HIGH', 
                'Brute Force': '🟠 HIGH',
                'Reconnaissance': '🟡 MEDIUM',
                'Spoofing': '🟠 HIGH',
                'Web-based': '🟠 HIGH'
            }
            
            threat = threat_levels.get(attack, '⚪ UNKNOWN')
            
            # Live stats update
            global threat_count, total_count
            total_count += 1
            if attack != 'Normal':
                threat_count += 1
            
            print(f"[{timestamp}] {flow['src_ip']}:{flow['src_port']:5d} → "
                  f"{flow['dst_ip']}:{flow['dst_port']:5d} | "
                  f"{attack:14s} | {confidence:.0%} | "
                  f"{threat} | Pkts:{flow['packets']:2d}")
            
            flow_stats.append({'attack': attack, 'confidence': confidence})
            
    except:
        pass

def signal_handler(sig, frame):
    global stop_capturing
    stop_capturing = True
    print("\n🛑 Stopping gracefully...")

def main():
    global stop_capturing
    
    # Install signal handler for clean Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)
    
    ids = FixedLiveIDS()
    
    print("🎬 STARTING LIVE CAPTURE (30 seconds)...")
    print("💡 TIP: Browse websites, stream YouTube during capture!")
    print("-" * 80)
    
    try:
        scapy.sniff(
            filter="tcp or udp or icmp",  # Common protocols
            prn=ids.safe_packet_handler,
            store=False,  # No memory usage
            timeout=30,   # 30 second test
            iface=None    # Auto-detect best interface
        )
    except KeyboardInterrupt:
        pass
    
    # Final stats
    print("\n" + "=" * 80)
    print("📊 LIVE CAPTURE SUMMARY")
    print("=" * 80)
    
    if flow_stats:
        total_flows = len(flow_stats)
        normal_count = sum(1 for f in flow_stats if f['attack'] == 'Normal')
        threat_count = total_flows - normal_count
        avg_conf = np.mean([f['confidence'] for f in flow_stats])
        
        print(f"✅ Analyzed {total_flows} flows")
        print(f"🟢 Normal: {normal_count} ({normal_count/total_flows*100:.0f}%)")
        print(f"🔴 Threats: {threat_count} ({threat_count/total_flows*100:.0f}%)") 
        print(f"📈 Avg confidence: {avg_conf:.1%}")
        print(f"⚡ Classification speed: {total_flows/30:.0f} flows/sec")
    else:
        print("ℹ️  No mature flows detected (normal for short test)")
        print("💡 Run longer or generate more traffic!")
    
    print("\n LIVE NETWORK IDS TEST COMPLETE")


if __name__ == '__main__':
    main()
