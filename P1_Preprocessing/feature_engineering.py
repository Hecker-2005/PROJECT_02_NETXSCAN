"""
feature_engineering.py
- Load cleaned parquet files from data_cleaning.py
- Select network features (correlation-based pruning)
- Encode categorical fields (LabelEncoder / OneHot as needed)
- Persist scaler and encoders into scaler_persistence.pkl
- Build network_vector and endpoint_vector outputs for later model ingestion
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, LabelEncoder
from sklearn.feature_selection import mutual_info_classif

ROOT = os.path.join(os.path.dirname(__file__), "..")
IN_DIR = os.path.dirname(__file__)  #cleaned parquets
ARTIFACT_PATH = os.path.join(IN_DIR, "scaler_persistence.pkl")

def load_parquets():
    files = {
        "cic": os.path.join(IN_DIR, "cicids_clean.parquet"),
        "unsw": os.path.join(IN_DIR, "unsw_clean.parquet"),
        "usb": os.path.join(IN_DIR, "usb_clean.parquet")
    }
    dfs = {}
    for k,p in files.items():
        if os.path.exists(p):
            dfs[k] = pd.read_parquet(p)
        else:
            dfs[k] = None
    return dfs

def drop_highly_correlated(df, thresh = 0.95):
    # only numeric cols
    num = df.select_dtypes(include = [np.number]).copy()
    if num.shape[1] < 2:
        return df
    corr = num.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k = 1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > thresh)]
    return df.drop(columns = to_drop, errors = "ignore"), to_drop

def select_top_mutual_info(X, y, top_k = 40):
    # X numeric only
    Xnum = X.select_dtypes(include = [np.number]).fillna(0)
    mi = mutual_info_classif(Xnum, y.fillna(-1).astype(int), discrete_features = False)
    mi_series = pd.Series(mi, index = Xnum.columns).sort_values(ascending = False)
    return list(mi_series.index[:top_k])

def encode_categorial_usb(df_usb):
    # Procbase, eventType, UserID
    encoders = {}
    out = df_usb.copy()
    cat_cols = []
    if "ProcBase" in out.columns:
        cat_cols.append("ProcBase")
    if "EventType" in out.columns:
        cat_cols.append("EventType")
    if "UserID" in out.columns:
        cat_cols.append("UserID")
    for c in cat_cols:
        le = LabelEncoder()
        out[c+"_le"] = le.fit_transform(out[c].fillna("unknown").astype(str))
        encoders[c] = le
    # cyclical time features
    if "hour_of_day" in out.columns:
        out["hour_sin"] = np.sin(2*np.pi*out["hour_of_day"]/24)
        out["hour_cos"] = np.cos(2*np.pi*out["hour_of_day"]/24)
    return out, encoders
    
def sanitize_numeric(X, clip_quantile = 0.999):
	"""
	Replace inf with NaN
	Clip extreme values
	Fill NaN with 0
	Enforce float64
	"""
	
	X = X.replace([np.inf, -np.inf], np.nan)
	
	# clip extreme outliers per column
	upper = X.quantile(clip_quantile)
	lower = X.quantile(1 - clip_quantile)
	X = X.clip(lower = lower, upper = upper, axis = 1)
	
	X = X.fillna(0.0)
	return X.astype(np.float64)

def build_network_vector(df_cic, df_unsw, label_col = "Attack_Class"):
	"""
	Select top n/w features using CICIDS only (Authorative Source)
	UNSW is used later only for evaluation compatibility
	"""
	
	if df_cic is None:
		raise ValueError("CICIDS dataset is req for feature selection")
	
	# numeric features only
	X = df_cic.select_dtypes(include = [np.number]).drop(columns = [label_col], errors = "ignore").fillna(0)
	y = df_cic[label_col].fillna(-1).astype(int)
	
	# drop highly corr. features
	X_pruned, dropped = drop_highly_correlated(X, thresh = 0.95)
	X_pruned = sanitize_numeric(X_pruned)
	
	# mutual info
	mi = mutual_info_classif(
		X_pruned,
		y,
		discrete_features = False,
		random_state = 4
	)
	
	mi_series = pd.Series(mi, index = X_pruned.columns)
	top_features = mi_series.sort_values(ascending = False).head(50).index.tolist()
	
	return top_features, dropped
	
def persist_artifacts(scaler, usb_encoders, top_network_features, out_path = ARTIFACT_PATH):
    artifacts = {
        "scaler": scaler,
        "usb_encoders": usb_encoders,
        "network_features": top_network_features
    }
    joblib.dump(artifacts, out_path)

def main():
    dfs = load_parquets()
    cic = dfs.get("cic")
    unsw = dfs.get("unsw")
    usb = dfs.get("usb")

    # encode USB categoricals
    usb_encoders = {}
    if usb is not None:
        usb_proc, encs = encode_categorial_usb(usb)
        usb_encoders = encs
        # create endpoint vector columns
        endpoint_cols = [c for c in usb_proc.columns if c.endswith("_le")] + ["hour_sin", "hour_cos"]
    else:
        endpoint_cols = []

    # select network features
    top_network_features, dropped = build_network_vector(cic, unsw)
    
    # fit scaler on concatenated numeric data
    numeric_concat = []
    
    # Fit scaler only on CICIDS
    numeric_concat.append(
    	cic[top_network_features].replace([np.inf, -np.inf], np.nan).fillna(0)
    )
    
    if numeric_concat:
        concat = pd.concat(numeric_concat, axis = 0, ignore_index = True)
        scaler = StandardScaler()
        scaler.fit(concat.values)
    else:
        scaler = StandardScaler() # empty fallback

    persist_artifacts(scaler, usb_encoders, top_network_features)
    print("Feature engineering complete. Persisted scaler and encoders to: ", ARTIFACT_PATH)
    print("Top network features count: ", len(top_network_features))
    if dropped:
        print("Dropped highly correlated features: ", dropped)

if __name__ == "__main__":
    main()
    
