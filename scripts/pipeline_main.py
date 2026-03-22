import os
import pandas as pd
import numpy as np
import pickle
from scapy.all import sniff, IP, TCP, UDP
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
FEATURES = ['PROTOCOL', 'FLOW_DURATION', 'IN_PKTS', 'IN_BYTES', 'MAX_PKT_LEN', 'STD_PKT_LEN']
PCAP_DIR = "pcap_files"
DATA_DIR = "data"
MODEL_DIR = "models"

# Supported Wireshark formats
EXTENSIONS = (".pcap", ".pcapng")

def extract_flow_features(pcap_path, label):
    """Converts a single PCAP/PCAPNG into a list of flow features."""
    flows = {}
    
    def process_pkt(pkt):
        if IP not in pkt: return
        # Create a unique key for the flow (Src/Dst/Ports/Proto)
        proto = pkt.proto
        src, dst = pkt[IP].src, pkt[IP].dst
        sport, dport = (pkt.sport, pkt.dport) if (TCP in pkt or UDP in pkt) else (0, 0)
        
        # Sort to ensure bidirectional traffic is grouped together
        key = tuple(sorted((src, dst))) + tuple(sorted((sport, dport))) + (proto,)
        
        if key not in flows: 
            flows[key] = {'ts': [], 'len': []}
        
        flows[key]['ts'].append(float(pkt.time))
        flows[key]['len'].append(len(pkt))

    print(f"   [>] Reading: {os.path.basename(pcap_path)}")
    try:
        sniff(offline=pcap_path, prn=process_pkt, store=False)
    except Exception as e:
        print(f"   [!] Error reading {pcap_path}: {e}")
        return []
    
    flow_data = []
    for key, val in flows.items():
        ts, lengths = val['ts'], val['len']
        if not ts: continue
        
        duration = (max(ts) - min(ts)) * 1000 # Convert to Milliseconds
        flow_data.append({
            'PROTOCOL': key[4],
            'FLOW_DURATION': duration,
            'IN_PKTS': len(ts),
            'IN_BYTES': sum(lengths),
            'MAX_PKT_LEN': max(lengths),
            'STD_PKT_LEN': np.std(lengths),
            'Label': label
        })
    return flow_data

def run_pipeline():
    all_data = []
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 1. Process Benign Folder
    print("[*] Processing Benign Files...")
    benign_path = os.path.join(PCAP_DIR, "benign")
    if os.path.exists(benign_path):
        for f in os.listdir(benign_path):
            if f.lower().endswith(EXTENSIONS):
                all_data.extend(extract_flow_features(os.path.join(benign_path, f), 0))
    else:
        print(f"[-] Error: {benign_path} directory not found!")

    # 2. Process Attack Folder
    print("[*] Processing Attack Files...")
    attack_path = os.path.join(PCAP_DIR, "attack")
    if os.path.exists(attack_path):
        for f in os.listdir(attack_path):
            if f.lower().endswith(EXTENSIONS):
                all_data.extend(extract_flow_features(os.path.join(attack_path, f), 1))
    else:
        print(f"[-] Error: {attack_path} directory not found!")

    if not all_data:
        print("[-] Failure: No data extracted. Check your folders and file extensions!")
        return

    # 3. Create Master Dataset
    df = pd.DataFrame(all_data)
    # Clean up any NaN or Inf values that might break training
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    df.to_csv(os.path.join(DATA_DIR, "master_dataset.csv"), index=False)
    print(f"[+] Master dataset created with {len(df)} total flows.")

    # Check balance
    counts = df['Label'].value_counts()
    print(f"    - Benign Flows: {counts.get(0, 0)}")
    print(f"    - Attack Flows: {counts.get(1, 0)}")

    # 4. Train Model
    X = df[FEATURES]
    y = df['Label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("[*] Training Random Forest (Hardened Settings)...")
    clf = RandomForestClassifier(
        n_estimators=100, 
        max_depth=10, 
        min_samples_split=10, 
        random_state=42,
        n_jobs=-1 # Use all CPU cores
    )
    clf.fit(X_train, y_train)

    # 5. Save Outputs
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_out = os.path.join(MODEL_DIR, "rf_ids_model.pkl")
    feat_out = os.path.join(MODEL_DIR, "feature_list.pkl")
    
    with open(model_out, "wb") as f:
        pickle.dump(clf, f)
    with open(feat_out, "wb") as f:
        pickle.dump(FEATURES, f)
        
    print(f"\n[SUCCESS] Pipeline Complete!")
    print(f"   - Model: {model_out}")
    print(f"   - Feature List: {feat_out}")

if __name__ == "__main__":
    run_pipeline()