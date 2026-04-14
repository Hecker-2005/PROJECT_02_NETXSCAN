"""
data_cleaning.py
- Load CICIDS2017, UNSW-NB15 and USB_Intrusion_Logs (as scheduled)
- Harmonize time stamps and device IDs
- Map original labels to unified Attack_Class 
- Persist label mapping and intermediate cleaned CSVs
"""

import os
import pandas as pd
import joblib
from datetime import datetime


PROJECT_ROOT = os.path.abspath(
	os.path.join(os.path.dirname(__file__), "..")
)
DATA_DIR = os.path.join(PROJECT_ROOT, "P0_Datasets")
OUT_DIR = os.path.dirname(__file__)

print("SCRIPT PATH:", __file__)
print("PROJECT_ROOT", PROJECT_ROOT)
print("DATA_DIR", DATA_DIR)


# Unified Label Mapping (ULM)

UNIFIED_LABEL_MAP = {
    "BENIGN" : 0,
    "Normal": 0,
    "DDos": 1, "DoS": 1,
    "PortScan": 2, "Scan": 2, "Reconaissance": 2,
    "Botnet": 3, "Infiltration": 3, "Backdoor": 3, "Shellcode": 3,
    "BadUSB_HID": 4,
    "WebAttack": 5, "Exploit": 5,
    "Data_Exfil": 6, "Data_Exfiltration": 6,
    # add more if needed
}

def map_label(label:str):
    if pd.isna(label):
        return -1
    label = str(label).strip()
    # exact match
    if label in UNIFIED_LABEL_MAP:
        return UNIFIED_LABEL_MAP[label]
    # try substring matches
    for k,v in UNIFIED_LABEL_MAP.items():
        if k.lower() in label.lower():
            return v
    return -1
    
def load_and_clean_cicids(path):
    df = pd.read_csv(path)
    # basic cleaning
    # remove obvious dupes
    df = df.drop_duplicates()
    # ensure label col exists
    label_col = "Label" if "Label" in df.columns else "label"
    df["Attack_Class"] = df[label_col].apply(map_label)
    # attempt to parse timestamp if present
    for ts_col in df.columns:
        if ts_col in df.columns:
            df["Timestamp"] = pd.to_datetime(df[ts_col], errors = "coerce")
            break
    return df
    
def load_and_clean_unsw(path):
    df = pd.read_csv(path)
    df.drop_duplicates()
    label_col = "attack_cat" if "attack_cat" in df.columns else ("label" if " label" in df.columns else None)
    if label_col:
        df["Attack_Class"] = df[label_col].apply(map_label)
    for ts_col in ("Timestamp","timestamp","ts"):
        if ts_col in df.columns:
            df["Timestamp"] = pd.to_datetime(df[ts_col], errors = "coerce")
            break
    return df
    
def load_and_clean_usb(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    if "Label" in df.columns:
        df["Attack_Class"] = df["Label"].apply(map_label)
    if "Timestamp" == pd.to_datetime(df["Timestamp"], errors = "coerce"):
    	if "ProcessName" in df.columns:
        	df["Procbase"] = df["ProcessName"].fillna("unknown").apply(lambda p: os.path.basename(str(p)).lower())
    	if "timestamp" in df.columns:
        	df["hour_of_day"] = df["timestamp"].dt.hour
        	df["day_of_week"] = df["Timestamp"].dt.weekday
    return df
    
def persist_label_map(out_path):
    joblib.dump(UNIFIED_LABEL_MAP, out_path)
    
def main():
    cicids_path = os.path.join(DATA_DIR, "CICIDS2017", "cicids2017.csv")
    unsw_path = os.path.join(DATA_DIR, "UNSW_NB15", "UNSW_NB15.csv")
    usb_path = os.path.join(DATA_DIR, "USB_Intrusion_Logs", "usb_logs.csv")
    
    if os.path.exists(cicids_path):
        cic = load_and_clean_cicids(cicids_path)
        cic.to_parquet(os.path.join(OUT_DIR, "cicids_clean.parquet"), index = False)
    else:
        print("CICIDS file missing:", cicids_path)
        
    if os.path.exists(unsw_path):
        unsw = load_and_clean_unsw(unsw_path)
        unsw.to_parquet(os.path.join(OUT_DIR, "unsw_clean.parquet"), index = False)
        
    else:
        print("UNSW file missing:", unsw_path)
    
    if os.path.exists(usb_path):
    	usb = load_and_clean_usb(usb_path)
    	usb.to_parquet(os.path.join(OUT_DIR, "usb_clean.parquet"), index = False)
    else:
    	print("USB log file missing", usb_path)
     
    persist_label_map(os.path.join(OUT_DIR, "label_map.joblib"))
    print("Cleaning complete. Persisted cleaned files and label_map.joblib")
    
if __name__ == "__main__":
    main()
