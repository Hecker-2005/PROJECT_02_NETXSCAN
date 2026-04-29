# NetXScan — Adversarially Robust Network Intrusion Detection System

NetXScan is a multi-phase, end-to-end Network Intrusion Detection System (NIDS) built around unsupervised anomaly detection. It combines a benign-only trained autoencoder with adversarial robustness evaluation, feature squeezing defense, and a live Linux runtime capable of real-time packet-level threat correlation.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [System Architecture](#3-system-architecture)
4. [Phase 1 — Data Preprocessing](#4-phase-1--data-preprocessing)
5. [Phase 2 — Model Training](#5-phase-2--model-training)
6. [Phase 3 — Adversarial Testing](#6-phase-3--adversarial-testing)
7. [Phase 4 — Edge Deployment](#7-phase-4--edge-deployment)
8. [Phase 5 — Linux Runtime](#8-phase-5--linux-runtime)
9. [Inter-Phase Artifact Contracts](#9-inter-phase-artifact-contracts)
10. [Configuration Registry](#10-configuration-registry)
11. [Design Decisions](#11-design-decisions)
12. [Known Issues](#12-known-issues)
13. [References](#13-references)

---

## 1. Project Overview

### Core Design Philosophy

- **Train only on benign traffic** — generalize to zero-day attacks without requiring attack labels
- **Detect anomalies via reconstruction error**, not pattern signatures
- **Enforce network semantic validity** when crafting or evaluating adversarial samples
- **Freeze the feature contract** across all phases — no re-fitting downstream

### Datasets

| Dataset | Source | Role |
|---|---|---|
| CICIDS2017 | Canadian Institute for Cybersecurity | Primary: feature selection, training, evaluation |
| UNSW-NB15 | University of New South Wales | Secondary: evaluation compatibility |
| USB Intrusion Logs | Custom endpoint telemetry | Endpoint anomaly detection (P1 only) |

---

## 2. Repository Structure

```
PROJECT_02_NETXSCAN/
│
├── P1_Preprocessing/
│   ├── data_cleaning.py           # Dataset loaders + unified label mapping
│   ├── feature_engineering.py     # Correlation pruning + MI selection + scaler fit
│   ├── extract_feature_names.py   # Decouple feature list from full scaler bundle
│   ├── cicids_clean.parquet       [generated]
│   ├── unsw_clean.parquet         [generated]
│   ├── usb_clean.parquet          [generated]
│   ├── scaler_persistence.pkl     [generated — FROZEN]
│   ├── label_map.joblib           [generated]
│   └── feature_names.pkl          [generated — FROZEN]
│
├── P2_Model_Training/pytorch_model/
│   ├── model_architecture.py      # NIDSAutoencoder definition
│   ├── train_autoencoder.py       # Benign-only training loop
│   ├── evaluate_autoencoder.py    # PR-AUC + threshold calibration
│   └── autoencoder.pt             [generated — FROZEN]
│
├── P3_Adversarial_Testing/
│   ├── fgsm_attack.py             # Single-step gradient attack
│   ├── capgd_attack.py            # Multi-step constrained PGD
│   ├── validity_filter.py         # Semantic feasibility enforcement
│   ├── dependency_rules.py        # Protocol-level hard constraints
│   ├── run_fgsm.py / run_capgd.py # Attack runners
│   ├── evaluate_capgd.py          # PR-AUC robustness curve over ε
│   └── unconstrained_sanity.py    # Algorithm lower-bound check
│
├── P4_Edge_Deployment/
│   ├── feature_squeezer.py        # Deterministic precision-reduction defense
│   ├── squeezing_config.py        # Per-feature squeezing parameters
│   ├── thresholding.py            # Trimmed quantile threshold with hysteresis
│   ├── edge_inference.py          # EdgeNIDS all-in-one inference class
│   └── evaluate_squeezed_capgd.py # Defense effectiveness measurement
│
└── P5_Linux_Runtime/
    ├── main.py                    # Multiprocess orchestration (4 workers)
    ├── processes/
    │   ├── network_ingest.py      # NFStream packet capture + RawDataCollector
    │   ├── inference.py           # extract → map → infer → evaluate → route
    │   ├── usb_monitor.py         # USB telemetry (placeholder)
    │   └── logger.py              # Rate-limited ANSI alert display
    ├── features/
    │   ├── feature_extractor.py   # CICFlowMeter-equivalent runtime computation
    │   └── feature_map.py         # Frozen-order vector alignment
    ├── decision/
    │   └── threat_evaluator.py    # Leaky bucket + severity + ATTACK latching
    └── ipc/
        ├── queues.py              # Shared multiprocessing queues + shutdown event
        └── messages.py            # Typed message schema (documentation contract)
```

---

## 3. System Architecture

### 3.1 High-Level Phase Pipeline

```
P0_Datasets
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ P1_Preprocessing                                     │
│  data_cleaning.py     → cicids_clean.parquet         │
│  feature_engineering  → scaler_persistence.pkl ←FROZEN│
│  extract_feature_names→ feature_names.pkl    ←FROZEN │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ P2_Model_Training                                    │
│  model_architecture.py → NIDSAutoencoder (PyTorch)   │
│  train_autoencoder.py  → autoencoder.pt     ←FROZEN  │
│  evaluate_autoencoder  → PR-AUC, threshold           │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ P3_Adversarial_Testing                               │
│  fgsm_attack.py     → single-step perturbations      │
│  capgd_attack.py    → multi-step constrained PGD     │
│  validity_filter.py → semantic feasibility           │
│  evaluate_capgd.py  → PR-AUC vs ε robustness curve  │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ P4_Edge_Deployment                                   │
│  feature_squeezer.py → precision-reduction defense   │
│  thresholding.py     → robust trimmed-quantile τ     │
│  edge_inference.py   → EdgeNIDS inference stack      │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ P5_Linux_Runtime                                     │
│  NFStream → extract → scale → squeeze → model        │
│           → leaky bucket → severity → ANSI alert     │
└──────────────────────────────────────────────────────┘
```

### 3.2 P5 Multiprocess Architecture

```
┌───────────────────────────────────────────────────────────┐
│ main.py                                                   │
│                                                           │
│  ┌──────────────┐  network_to_inference   ┌────────────┐  │
│  │network_ingest│  ── Queue(2048) ──────► │ inference  │  │
│  │  (Process)   │                         │ (Process)  │  │
│  └──────────────┘                         └──────┬─────┘  │
│                                                  │        │
│  ┌──────────────┐  alerts_to_logger             │        │
│  │ usb_monitor  │ ──┐  Queue(2048) ◄────────────┘        │
│  │  (Process)   │   │                                     │
│  └──────────────┘   └──────────────►                      │
│                                    ▼                      │
│                           ┌────────────────┐              │
│                           │    logger      │              │
│                           │   (Process)    │              │
│                           └────────────────┘              │
│                                                           │
│    shutdown_event (multiprocessing.Event) — shared        │
└───────────────────────────────────────────────────────────┘
```

### 3.3 Per-Flow Inference Pipeline

```
Raw packets (NFStream RawDataCollector)
    │  {ts_list, len_list, dir_list, flag_list}
    ▼
extract_features(flow_payload)           # 43+ CICIDS2017-compatible keys
    │
    ▼
map_features_to_vector(feature_dict)     # float64 ndarray, shape (50,), frozen order
    │
    ▼
EdgeNIDS.infer(x)
    ├── scaler.transform(x)              # Z-score normalize
    ├── squeezer.squeeze(x)              # feature squeezing defense
    └── model(x) → reconstruction_error
    │
    ▼
ThreatEvaluator.update(error, timestamp)
    ├── _apply_decay()                   # leaky bucket drain
    ├── _classify_flow()                 # BENIGN / SUSPICIOUS / ANOMALOUS
    ├── _apply_increment()               # log-weighted score increment
    └── _evaluate_severity()             # CLEAN / ELEVATED / ATTACK (latched)
    │
    ▼
logger.py — colored ANSI alert (rate-limited, 0.5s minimum interval)
```

---

## 4. Phase 1 — Data Preprocessing

### 4.1 Unified Label Map

Three heterogeneous datasets are harmonized into a single integer `Attack_Class`:

| Attack_Class | Semantic Category | Source Labels |
|---|---|---|
| 0 | Benign / Normal | `"BENIGN"`, `"Normal"` |
| 1 | DoS / DDoS | `"DDos"`, `"DoS"` |
| 2 | Scanning / Recon | `"PortScan"`, `"Scan"`, `"Reconaissance"` |
| 3 | Botnet / Backdoor | `"Botnet"`, `"Infiltration"`, `"Backdoor"`, `"Shellcode"` |
| 4 | USB / HID Attack | `"BadUSB_HID"` |
| 5 | Web Exploit | `"WebAttack"`, `"Exploit"` |
| 6 | Data Exfiltration | `"Data_Exfil"`, `"Data_Exfiltration"` |
| -1 | Unknown / Unmapped | NaN or unrecognized string |

Label mapping uses a two-pass strategy: exact match first, then case-insensitive substring match. This resolves partial labels such as `"DoS Hulk"` or `"PortScan-nmap"` that do not appear verbatim in the map.

### 4.2 Cyclical Time Encoding

Hour-of-day is circular — midnight and hour 23 are adjacent but raw integers place them maximally far apart. A sine/cosine encoding maps hours onto a unit circle:

```
hour_sin = sin(2π × h / 24)
hour_cos = cos(2π × h / 24)
```

Any two hours h₁, h₂ have Euclidean distance proportional to their circular separation in this 2D embedding.

### 4.3 Feature Engineering

#### Numeric Sanitization

Applied before all statistical operations to handle extreme values common in network flow data (DDoS byte counts, divide-by-zero rates):

1. Replace `±∞` with `NaN`
2. Winsorize to `[0.1%, 99.9%]` per column — replaces outliers with boundary values rather than removing rows, retaining full sample count
3. Fill remaining `NaN` with `0.0`

#### Correlation-Based Pruning

Pearson correlation coefficient between features i and j:

```
         Σ[(xᵢ − μᵢ)(xⱼ − μⱼ)]
r(i,j) = ──────────────────────
               n · σᵢ · σⱼ
```

Features with `|r| > 0.95` are considered redundant and dropped. Only the upper triangle of the correlation matrix is evaluated to avoid double-counting pairs.

#### Mutual Information Feature Selection

After correlation pruning, mutual information with the class label is computed using the Kraskov-Stögbauer-Grassberger (KSG) k-nearest-neighbor estimator (`sklearn.feature_selection.mutual_info_classif`). The top 50 features by MI score are selected as the frozen feature set.

**Why CICIDS2017 as the authoritative source?** CICFlowMeter feature definitions are publicly documented and widely adopted in the NIDS literature. UNSW-NB15 uses different tooling and feature semantics; mixing them for selection would produce an inconsistent feature space.

**Why top 50?** A deliberate trade-off between information retention, edge inference efficiency, and a reasonable bottleneck compression ratio (50 → latent dim 14 ≈ 72% compression).

#### StandardScaler — Z-Score Normalization

```
z = (x − μ) / σ
```

Fitted **once** on the top-50 CICIDS features. Never re-fitted in any downstream phase. The fitted scaler is frozen inside `scaler_persistence.pkl`, which is the single most critical artifact in the project.

---

## 5. Phase 2 — Model Training

### 5.1 NIDSAutoencoder Architecture

```
Input x ∈ ℝ⁵⁰
    │
    ▼
┌────────────────────────────────────┐
│ ENCODER                            │
│  Linear(50 → 32)                   │
│  BatchNorm1d(32) + LeakyReLU(0.1)  │
│  Dropout(p=0.2)                    │
│  Linear(32 → 16)                   │
│  BatchNorm1d(16) + LeakyReLU(0.1)  │
│  Linear(16 → 14)   ← Bottleneck   │
└────────────────────────────────────┘
    │  z ∈ ℝ¹⁴
    ▼
┌────────────────────────────────────┐
│ DECODER                            │
│  Linear(14 → 16)                   │
│  BatchNorm1d(16) + LeakyReLU(0.1)  │
│  Linear(16 → 32)                   │
│  BatchNorm1d(32) + LeakyReLU(0.1)  │
│  Linear(32 → 50)   ← No activation│
└────────────────────────────────────┘
    │
    ▼
Output x̂ ∈ ℝ⁵⁰
```

**Compression ratio:** 50 → 14 = 72% reduction. The bottleneck forces the model to learn a compact representation of normal traffic, making anomalous traffic harder to reconstruct.

**Parameter count (weights only):** 4,672 — extremely lightweight and suitable for edge deployment on constrained hardware.

**No output activation:** The final decoder layer is purely linear. The target values are Z-score normalized floats that can be negative; a ReLU or sigmoid output would clip valid reconstructions.

**LeakyReLU(α=0.1):** Chosen over standard ReLU to prevent dying neurons — units that permanently output zero when their inputs are always negative, producing zero gradients and halting learning. LeakyReLU maintains a small gradient (0.1) in the negative region.

### 5.2 Training

**Benign-only training:** The autoencoder is trained exclusively on `Attack_Class == 0` samples. No attack labels are used. Any traffic that deviates from the learned distribution of normal traffic produces high reconstruction error at inference time.

**Loss function — MSE:**
```
L(x) = (1/d) Σᵢ₌₁ᵈ (xᵢ − x̂ᵢ)²
```
Mean (rather than sum) ensures the loss is independent of the number of features.

**Optimizer — Adam** with learning rate `1e-3`, weight decay `1e-5`.

**Learning rate schedule — ReduceLROnPlateau:** Halves the LR after 2 epochs without improvement, allowing initial fast learning and fine-grained convergence.

**Early stopping:** Saves the best checkpoint (lowest training loss). Maximum 100 epochs; stops after 5 epochs without improvement.

### 5.3 Evaluation

**Detection threshold:**
```
τ = Percentile(RE(x_benign), 95)
```
Approximately 5% of benign samples will exceed τ (false positive rate ≈ 5%).

**Metric — PR-AUC over ROC-AUC:** ROC-AUC can be misleadingly optimistic on heavily imbalanced datasets (e.g., 99% benign). PR-AUC focuses on the positive class (attacks) and gives a more meaningful picture of detection performance when attacks are rare.

---

## 6. Phase 3 — Adversarial Testing

### 6.1 The Network Validity Problem

In image space, any pixel perturbation produces a valid image. In network traffic space, most perturbations are physically impossible:

- You cannot have negative bytes
- UDP flows cannot carry TCP flags
- Total bytes cannot be less than forward bytes
- Destination ports cannot be changed mid-flow by the sender

All attacks in Phase 3 respect these constraints via a `ValidityFilter`.

### 6.2 FGSM — Fast Gradient Sign Method

*Goodfellow et al., ICLR 2015.*

The goal is to **minimize** reconstruction error (make attack traffic appear benign), so we step **against** the gradient rather than following it:

```
x_adv = x − ε · sign(∇ₓ L(x, x̂))
```

FGSM is a single-step attack — fast but weak. It serves as a baseline to confirm susceptibility before running the stronger CAPGD.

### 6.3 CAPGD — Constrained Adaptive PGD

*Based on Madry et al., ICLR 2018. Extended with mutability masking, validity projection, and best-iterate tracking.*

#### ℓ∞ Ball Projection

After each gradient step, the candidate is projected back into the ℓ∞ ball of radius ε:
```
x_clamped = clip(x_candidate, x_orig − ε, x_orig + ε)
```

#### Feature Mutability Mask

```
mask ∈ {0,1}⁵⁰
mask[i] = 1  if feature i is attacker-controllable
mask[i] = 0  if feature i is fixed (e.g., Destination Port)
```

24 of 50 features are considered mutable — those a real attacker controls: forward packet lengths, IAT statistics, TCP flags (forward direction), window fields, flow duration, and activity burst statistics. The gradient is zeroed for all immutable features before each update step.

#### Algorithm

```
x_adv ← x
best_x ← x_adv,  best_loss ← ∞

for step = 1..20:
    loss = MSE(model(x_adv), x_adv)
    loss.backward()
    grad = x_adv.grad × mask              # zero immutable features
    x_candidate = x_adv − α · sign(grad) # α = 0.1 × ε
    x_candidate = clip(x_candidate, x_orig±ε)
    x_proj = validity_filter.project(x_candidate, x_orig)
    if validity_filter.is_valid(x_proj):
        x_adv = x_proj
        if loss < best_loss:
            best_loss = loss
            best_x = x_adv

return best_x
```

**Best-iterate tracking:** Returns the valid iterate with the lowest reconstruction error seen across all steps, not the final iterate (which may be a rollback from a rejected step).

### 6.4 ValidityFilter

All constraint operations are performed in **raw (unscaled) network space**, not Z-score space, because physical constraints have no interpretable meaning after Z-score normalization.

**project(x_adv_scaled, x_orig_scaled):**
1. Invert Z-score: `x_raw = scaler.inverse_transform(x_adv_scaled)`
2. Restore immutable features from original
3. Enforce non-negativity: `x_raw[i] = max(0, x_raw[i])`
4. Round integer features: `x_raw[i] = round(x_raw[i])`
5. Re-apply Z-score: `x_proj = scaler.transform(x_raw)`

**is_valid(x_scaled):** Checks non-negativity (tolerance −1e-4 for float precision), integer integrity (atol=1e-3), and all semantic dependency rules.

### 6.5 Protocol Dependency Rules

Three hard constraints derived from TCP/IP specifications:

| Rule | Constraint |
|---|---|
| `bytes_consistency` | `Total_Bytes ≥ Fwd_Bytes + Bwd_Bytes` |
| `flow_duration_consistency` | `Flow_Duration ≥ Fwd_IAT_Mean + Bwd_IAT_Mean` |
| `protocol_flag_consistency` | Protocol 17 (UDP) → all TCP flags must be zero |

### 6.6 Robustness Evaluation Protocol

Evaluates detection performance under constrained CAPGD across ε ∈ {0.02, 0.05, 0.10, 0.15} on a balanced set of 5,000 benign + 5,000 attack samples. Reports PR-AUC and attack recall at each ε, with ΔPR-AUC quantifying degradation from the clean baseline.

---

## 7. Phase 4 — Edge Deployment

### 7.1 Feature Squeezing Defense

*Xu et al., NDSS 2018. Adapted from image inputs to tabular network features.*

CAPGD perturbations are small, precise adjustments in Z-score space. If input precision is reduced below the perturbation magnitude, the adversarial adjustment collapses to zero — the squeezed adversarial sample becomes identical to the squeezed original.

Formally: if `|x_adv[i] − x[i]| < δ/2`, then `Q_δ(x_adv)[i] = Q_δ(x)[i]`.

Three squeezing operations, applied in Z-score space:

| Operation | Applied To | Rationale |
|---|---|---|
| `round(x, 2)` — 2 decimal places | IAT features, rate features | IAT has natural clock precision limits; sub-0.005 Z-score differences are meaningless |
| `round(x)` — nearest integer | Flag counts, packet counts, header/window fields | Inherently discrete quantities; fractions are adversarial artifacts |
| `clip(x, -5, 5)` | Flow Bytes/s, Flow Packets/s, Bwd Packets/s | ±5σ covers 99.9999% of normal distributions; beyond is adversarial amplification |

### 7.2 Robust Threshold Calibration

Standard `Percentile(RE_benign, 95)` is inflated by benign outliers (large file transfers, video streams). The robust threshold:

1. **Trim** the top 2% of benign scores before quantile computation
2. Compute the **99th percentile** of the trimmed set as τ
3. Apply **hysteresis** `δ = 0.01`: alert only when `score > τ + δ`

Hysteresis prevents rapid oscillation between alert states when a score hovers near τ — common during bursty traffic.

### 7.3 EdgeNIDS

`EdgeNIDS` encapsulates the complete inference stack for P5:

```
EdgeNIDS.infer(x):
    x = scaler.transform(x)        # Z-score normalize
    x = squeezer.squeeze(x)        # precision reduction defense
    x_hat = model(x)               # autoencoder forward pass
    score = mean((x - x_hat)², dim=1)
    return score
```

The threshold decision is **not made inside EdgeNIDS** — it is delegated entirely to `ThreatEvaluator` in P5, which applies temporal correlation before raising an alert. This separation allows threshold and alerting logic to evolve independently of the inference stack.

---

## 8. Phase 5 — Linux Runtime

### 8.1 NFStream Packet Capture

```python
NFStreamer(
    source=CAPTURE_INTERFACE,
    promiscuous_mode=True,
    snapshot_length=1536,      # Ethernet MTU + headroom
    idle_timeout=30,           # seconds: expire flow after 30s idle
    active_timeout=60,         # seconds: force-expire any flow after 60s
    udps=[RawDataCollector()]  # custom per-packet plugin
)
```

`RawDataCollector` (an `NFPlugin`) accumulates per-packet timestamps, sizes, directions, and TCP flags into per-flow lists. TCP flags are encoded as a bitmask:

```
flags |= int(packet.fin) << 0   # FIN: 00000001
flags |= int(packet.syn) << 1   # SYN: 00000010
flags |= int(packet.rst) << 2   # RST: 00000100
flags |= int(packet.psh) << 3   # PSH: 00001000
flags |= int(packet.ack) << 4   # ACK: 00010000
flags |= int(packet.urg) << 5   # URG: 00100000
```

A per-flow cap of 1,000 packets prevents memory blowup during DDoS conditions.

### 8.2 CICFlowMeter-Compatible Feature Extraction

`feature_extractor.py` recomputes CICIDS2017-compatible statistics from raw packet metadata at runtime — the equivalent of running CICFlowMeter online.

**Inter-arrival time statistics** use Bessel's correction (`ddof=1`) to match CICFlowMeter's sample variance computation. NFStream timestamps are in milliseconds; differences are multiplied by 1,000 to produce microseconds, matching CICFlowMeter's IAT representation.

**Flow rates** guard against division by zero for single-packet flows:
```
safe_duration = max(duration_sec, 1e-6)
flow_bytes_s = total_len / safe_duration
```

### 8.3 Threat Evaluator — Leaky Bucket

*Adapted from Turner (1986), originally a network traffic shaping mechanism.*

The threat score accumulates anomaly evidence over time and drains when no new anomalies arrive:

**Decay:**
```
score(t) = max(0, score(t-1) − λ · Δt)      λ = 0.5 units/second
```

**Flow-level classification:**
| Reconstruction Error | Flow State |
|---|---|
| RE < 0.25 | BENIGN |
| 0.25 ≤ RE < 0.50 | SUSPICIOUS |
| RE ≥ 0.50 | ANOMALOUS |

**Logarithmic severity weighting:** Compresses the influence of extreme reconstruction errors. A flow with RE=50 should not receive 100× the weight of RE=0.51:

```
multiplier = 1 + log₁₀(error / T_CRIT)       for error > T_CRIT
weight = min(multiplier × 2.0, 5.0)
```

| Reconstruction Error | Weight |
|---|---|
| 0.50 (= T_CRIT) | 2.0 |
| 5.0 (10× T_CRIT) | 4.0 |
| 50.0 (100× T_CRIT) | 5.0 (capped) |

**Severity with ATTACK latching:**
| Score | Severity |
|---|---|
| score < 5.0 | CLEAN |
| 5.0 ≤ score < 20.0 | ELEVATED |
| score ≥ 20.0 | ATTACK (latched 10 seconds) |

The 10-second latch prevents oscillation between ATTACK and ELEVATED during bursty attack patterns with inter-burst gaps.

### 8.4 Rate-Limited Alert Display

Maximum one terminal print per 0.5 seconds, with an immediate exception for severity transitions. ANSI color scheme:

| Condition | Color | Prefix |
|---|---|---|
| ATTACK | Red Bold | `🚨 THREAT: ATTACK` |
| ELEVATED | Yellow | `⚠ SYSTEM ELEVATED ⚠` |
| SUSPICIOUS / ANOMALOUS flow | Cyan | `● Flow {state}` |
| BENIGN + CLEAN | Green | `✓ Flow BENIGN` |

### 8.5 Built-in Performance Profiler

Every 5 seconds, the inference process logs:
```
[PROF] Throughput=X.XX flows/sec | Avg Latency=Y.YY ms | Avg Inference=Z.ZZ ms | CPU=A.A% | Memory=B.B MB
```

Latency and inference time are tracked with `deque(maxlen=1000)` rolling windows.

---

## 9. Inter-Phase Artifact Contracts

All phases share a strict feature vector contract:

```
x ∈ ℝ⁵⁰
dtype:  float64
scale:  Z-score normalized (μ=0, σ≈1 per feature)
order:  frozen in feature_names.pkl
NaN/Inf: replaced with 0.0 before any operation
```

Any phase consuming this vector must not re-order features, add or remove features, or re-fit the scaler.

**Execution order:**
```
P1: data_cleaning.py → feature_engineering.py → extract_feature_names.py
P2: train_autoencoder.py → evaluate_autoencoder.py
P3: unconstrained_sanity.py → run_fgsm.py → run_capgd.py → evaluate_capgd.py
P4: evaluate_squeezed_capgd.py
P5: main.py (live runtime)
```

---

## 10. Configuration Registry

### Runtime Thresholds (`decision_config.py`)

| Parameter | Value | Description |
|---|---|---|
| `T_WARN` | 0.25 | Flow warning RE threshold (~95th percentile) |
| `T_CRIT` | 0.50 | Flow critical RE threshold (~99th percentile) |
| `DECAY_RATE` | 0.5 | Leaky bucket drain rate (score units/second) |
| `SCORE_CAP` | 200.0 | Hard maximum threat score |
| `ELEVATED_THRESHOLD` | 5.0 | Score to enter ELEVATED state |
| `ATTACK_THRESHOLD` | 20.0 | Score to enter ATTACK state |
| `ATTACK_LATCH_SECONDS` | 10.0 | Minimum ATTACK state hold duration |

### Feature Squeezing (`squeezing_config.py`)

| Group | Features | Operation |
|---|---|---|
| Decimal (2dp) | IAT features, rate features | `round(x, 2)` in Z-score space |
| Integer | Flag counts, packet counts, header fields | `round(x)` to nearest int |
| Clip (±5σ) | Flow Bytes/s, Flow Packets/s, Bwd Packets/s | `clip(x, -5, 5)` |

---

## 11. Design Decisions

| Decision | Rationale |
|---|---|
| Benign-only training | Unsupervised anomaly detection generalizes to zero-day attacks without requiring attack labels |
| MSELoss over HuberLoss | HuberLoss penalized reconstruction uniformly, reducing the RE gap between benign and attack samples |
| Latent dim = 14 (from 8) | Wider bottleneck improves reconstruction quality; 72% compression still sufficient for anomaly separation |
| CICIDS2017 as authoritative feature source | Widest benchmark adoption; CICFlowMeter feature definitions are publicly documented |
| Top 50 features | Balance between information retention, edge inference efficiency, and reasonable bottleneck ratio |
| Validity filter in raw (unscaled) space | Physical constraints (no negative bytes, integer flags) have no interpretable meaning in Z-score space |
| Scaler passed into ValidityFilter | Enables `project()` and `is_valid()` to operate in raw space while the model always receives Z-score input |
| CAPGD with best-iterate tracking | Prevents regression to a worse valid sample when a high-quality step is rejected by the validity filter |
| Feature squeezing in Z-score space | More portable than raw-space squeezing; quantization eliminates sub-precision adversarial noise without needing physical unit knowledge |
| `terminate()` instead of graceful join | NFStream C-level extensions (libpcap) can deadlock on graceful join when blocked on a packet read syscall |
| Queue size = 2048 | ~2-second buffer at ~1000 flows/sec; prevents ingest from blocking while inference processes the queue |
| ATTACK latch = 10 seconds | Prevents oscillation between ATTACK/ELEVATED during bursty attack patterns with inter-burst gaps |
| Logarithmic severity weighting | Compresses outsized influence of extreme outliers; a single flow with RE=50 should not dominate the score 100× more than RE=0.51 |

---

## 12. Known Issues

| File | Location | Issue | Impact | Severity |
|---|---|---|---|---|
| `data_cleaning.py` | `load_and_clean_usb()` | Timestamp comparison against string `"Timestamp"` always evaluates False — USB cyclical time features never computed | `hour_sin`, `hour_cos`, `Procbase` missing | Medium |
| `data_cleaning.py` | `load_and_clean_unsw()` | `df.drop_duplicates()` result not re-assigned | UNSW duplicate rows not removed | Low |
| `feature_extractor.py` | Feature dict assembly | `Init_Win_bytes_forward` and `_backward` hardcoded to `0.0` (not available from NFStream API) | Distribution shift vs training data | Medium |
| `validity_filter.py` | `project()` | Mixed tabs/spaces around `immutable_idx` block | `IndentationError` at runtime | High |
| `processes/inference.py` | `sys.path.insert` | Points to `processes/` subdirectory instead of P5 root | Import resolution may fail depending on working directory | Low |

---

## 13. References

| Concept | Citation |
|---|---|
| Autoencoder | Rumelhart, Hinton, Williams (1986). *Learning representations by back-propagating errors.* Nature, 323. |
| FGSM adversarial attack | Goodfellow et al. (2015). *Explaining and Harnessing Adversarial Examples.* ICLR 2015. arXiv:1412.6572 |
| PGD adversarial attack | Madry et al. (2018). *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018. arXiv:1706.06083 |
| Feature squeezing defense | Xu, Evans, Qi (2018). *Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks.* NDSS 2018. arXiv:1704.01155 |
| Mutual information (KSG estimator) | Kraskov, Stögbauer, Grassberger (2004). *Estimating mutual information.* Physical Review E, 69. |
| CICIDS2017 dataset | Sharafaldin et al. (2018). *Toward Generating a New Intrusion Detection Dataset.* ICISSP 2018. |
| UNSW-NB15 dataset | Moustafa, Slay (2015). *UNSW-NB15: a comprehensive data set for NIDS.* MilCIS 2015. |
| Leaky bucket algorithm | Turner (1986). *New directions in communications.* IEEE Communications Magazine, 24(10). |
| BatchNorm | Ioffe, Szegedy (2015). *Batch Normalization.* ICML 2015. arXiv:1502.03167 |
| Adam optimizer | Kingma, Ba (2015). *Adam: A Method for Stochastic Optimization.* ICLR 2015. arXiv:1412.6980 |
| PR-AUC for imbalanced data | Davis, Goadrich (2006). *The Relationship Between Precision-Recall and ROC Curves.* ICML 2006. |
| NFStream | Aouini, Pekar (2022). *NFStream: A Flexible Network Data Analysis Framework.* Computer Networks, 204. |
| Winsorization | Dixon (1960). *Simplified Estimation from Censored Normal Samples.* Annals of Mathematical Statistics, 31(2). |
| Bessel's correction | Bessel (1838). *Untersuchung über die Wahrscheinlichkeit der Beobachtungsfehler.* Astronomische Nachrichten. |
