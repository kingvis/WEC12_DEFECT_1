# WEC Defect Detection — Setup & Data Requirements Analysis

## Project Overview
This is a **Wave Energy Converter (WEC) fault detection thesis** that generates realistic faulty WEC simulations and trains ML models to detect/classify faults early.

**Two halves:**
1. **MATLAB/WEC-Sim (Data Generation)** — simulates healthy & faulty RM3 wave energy converter
2. **Python ML (Analysis)** — trains CNN/LSTM models to detect faults

---

## PART 1: MATLAB DATA GENERATION (Critical — Gate 1)

### What You Need

#### 1. **MATLAB Online or Local MATLAB**
- **Option A (Recommended first):** MATLAB Online (free, browser-based, login via mathworks.com)
- **Option B:** Local MATLAB Desktop (if you have access)

#### 2. **Required MATLAB Toolboxes** (verify these are installed)
```
✓ Simulink
✓ Simscape  
✓ Simscape Multibody
```
If **Simscape Multibody is MISSING**, WEC-Sim cannot run → you'll need local MATLAB or the toolbox license.

#### 3. **WEC-Sim (Free, Open-Source)**
- **Clone:** `https://github.com/WEC-Sim/WEC-Sim`
- **What it is:** A MATLAB/Simulink framework to simulate wave energy converters (funded by NREL)
- **RM3 Model:** The repo uses RM3 ("Reference Model 3"), a standard two-body point absorber:
  - **Float** (surface oscillator) + **Spar** (heave plate) + **PTO** (power take-off) + **Mooring**

#### 4. **Configuration Files** (Already in repo)
```
config/sea_states.yaml      — 9 wave conditions (3×3 grid: Hs/Tp)
config/faults.yaml          — 4 fault classes defined:
  • Healthy (label 0)
  • PTO damping loss (label 1)      ← seal wear / fluid loss
  • Mooring stiffness loss (label 2) ← corrosion / line degradation
  • Compound PTO+Mooring (label 4)  ← simultaneous faults
```

### Data Generation Workflow

```
1. Set up MATLAB Online with WEC-Sim
                ↓
2. Verify stock RM3 example runs unchanged (GATE 1 CHECKPOINT) ✓/✗
                ↓
3. Wire in fault injection layer (matlab/inject_fault.m)
                ↓
4. Run batch simulations: for each fault type × severity × sea state
   → Generate CSV (time-series data)
                ↓
5. Export to: data/raw/
   Filename pattern: run_00042__pto_damping_loss_sev60_Hs150_Tp080.csv
```

### Data Output Specification

**Per simulation run, you get ONE CSV file with 8 channels:**

| Channel | Meaning | Unit | Why it matters |
|---------|---------|------|---|
| `t` | Time | seconds | Synchronize events |
| `z1` | Float heave | meters | Surface oscillator position |
| `z2` | Spar heave | meters | Submerged heave plate position |
| `rel` | Relative heave (z1 - z2) | meters | **Drives the PTO** — this is the key signal |
| `vrel` | Relative velocity | m/s | Power ∝ Force × vrel |
| `Fpto` | PTO force | Newtons | **Fault signature**: damping loss → lower forces |
| `Ppto` | PTO power | Watts | **Economic metric**: fault reduces power output |
| `Tmoor` | Mooring tension | Newtons | **Fault signature**: mooring loss → different tension profile |

### Dataset Size Estimate

```
Faults: 4 classes (healthy, pto_loss, mooring_loss, compound)
Severities per fault:
  - healthy: 1 level (1.0)
  - pto_damping_loss: 4 levels (0.8, 0.6, 0.4, 0.2)
  - mooring_stiffness_loss: 3 levels (0.75, 0.5, 0.25)
  - compound: 1 level (0.5)

Sea states: 9 conditions (3×3: Hs × Tp)

Total runs ≈ (1 + 4 + 3 + 1) × 9 = 81 CSV files
Per run: 400 seconds @ 10 Hz = 4,000 samples
File size: ~80 KB per CSV
Total data: ≈6.5 MB (very manageable)
```

---

## PART 2: PYTHON ML PIPELINE (Can start immediately with synthetic data)

### What You Need

#### 1. **Python Environment**
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

#### 2. **Python Dependencies** (in `requirements.txt`)
```
numpy, pandas, scipy, scikit-learn, torch, matplotlib, pyyaml, requests, tsfresh, shap, optuna
```
- **torch (PyTorch):** CPU build is fine (no GPU needed)
- **tsfresh:** Time-series feature extraction (optional, for extra features)
- **shap:** Explainability (SHAP values to show which signals reveal faults)
- **optuna:** Hyperparameter tuning (optional)

#### 3. **Code Structure in `src/`**
```
ingest.py        — Load raw CSVs from MATLAB, basic cleaning
windowing.py     — Split signals into fixed windows (100-sample windows, no data leakage)
features.py      — Optional: extract spectral/statistical features (FFT, PSD, etc.)
datasets.py      — PyTorch Dataset/DataLoader, train/val/test splits
models.py        — 1D-CNN, LSTM, Autoencoder architectures
train.py         — Training loop with class weights (balanced loss), early stopping
evaluate.py      — Metrics (F1, ROC-AUC, confusion matrix), noise robustness sweep
anomaly.py       — Unseen-fault detection (autoencoder finds new fault patterns)
leadtime.py      — Early-detection experiment (how many minutes before hard failure is fault detectable?)
explain.py       — SHAP explainability tied to physics
```

### ML Pipeline Workflow

```
Step 1: Generate synthetic RM3-like data (no MATLAB needed yet)
        $ python -m tools.make_synthetic_data --runs-per-class 6
                ↓
Step 2: Window the data (split into 100-sample temporal windows)
        $ python -m src.windowing
                ↓
Step 3: Train/test split (respects time/grouping, no leakage)
        $ python -m src.datasets
                ↓
Step 4: Train CNN classifier
        $ python -m tools.run_pipeline --model cnn --epochs 8
        Outputs: trained_cnn.pt, confusion_matrix.png
                ↓
Step 5: Evaluate on unseen sea state/fault combinations
        Metrics: F1, precision, recall per fault class
                ↓
Step 6: Noise robustness sweep (escalating sensor noise)
        $ python -m src.evaluate --noise-sweep
        Output: robustness_curves.csv
                ↓
Step 7: Unseen-fault detection (autoencoder anomaly mode)
        Train autoencoder on healthy data only
        → Test on new compound faults never seen in training
                ↓
Step 8: SHAP explainability
        Why did CNN predict "PTO fault"?
        → Show which time steps in the signal mattered
        → Map back to physics (e.g., phase change in power, lower heave velocity)
```

---

## WHAT YOU SHOULD DOWNLOAD / PROVIDE NOW

### For MATLAB Part (Data Generation)
1. ✅ **WEC-Sim source code** → Clone `https://github.com/WEC-Sim/WEC-Sim`
2. ✅ **Config files** → Already in repo
   - `config/sea_states.yaml` (9 wave conditions)
   - `config/faults.yaml` (fault definitions)
3. ❌ **Bounce/Wave data** → You don't generate it yourself
   - Sea states are *defined* in YAML (fixed Hs/Tp combinations)
   - **If you want to derive from real buoys later:** Use NDBC (National Data Buoy Center)
     - But for now: use the pre-configured 9 states in the repo

### For Python Part (ML/Analysis)
1. ✅ **Requirements** → `pip install -r requirements.txt`
2. ⏳ **Real WEC-Sim CSVs** → Will be generated by MATLAB (goes in `data/raw/`)
3. ✅ **Synthetic starter data** → Generate locally to test pipeline
   ```bash
   python -m tools.make_synthetic_data --runs-per-class 6
   ```

---

## SETUP CHECKLIST (Priority Order)

### **Phase 0: Verification (This week — 2–3 hrs)**
- [ ] Decide: MATLAB Online vs Local MATLAB?
- [ ] Go to MATLAB Online (matlab.mathworks.com), open Command Window
- [ ] Run `ver` → confirm Simulink + Simscape Multibody are installed
- [ ] **Decision:** If Simscape Multibody is MISSING → You need local MATLAB or it's a blocker

### **Phase 1: MATLAB WEC-Sim Setup (Week 1 — 4–6 hrs)**
*Only if you pass Phase 0*
- [ ] Clone WEC-Sim into MATLAB workspace
- [ ] Run `addWecSimSource` to register it
- [ ] Run stock RM3 example: `wecSim` (should complete, no errors)
  - **GATE 1 CHECKPOINT** ✓ → you can proceed
  - **GATE 1 FAILS** ✗ → need to troubleshoot or reconsider approach
- [ ] Copy RM3 example files to `matlab/` folder
- [ ] Test one faulted run (pto_damping_loss, sev=0.4) → confirm CSV exports

### **Phase 2: Python Environment (2 hrs)**
- [ ] Create venv: `python -m venv .venv`
- [ ] Activate: `.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/bin/activate` (bash)
- [ ] Install: `pip install -r requirements.txt`
- [ ] Test: `python -m tools.make_synthetic_data --runs-per-class 2` (quick synthetic data)

### **Phase 3: Batch Run MATLAB (Week 2 — 8–12 hrs)**
*After Phase 1 Gate passes*
- [ ] Run `run_batch.m` (generates all 81 CSVs, runs ≈ 12–24 hrs on MATLAB Online depending on load)
- [ ] Confirm `data/raw/` has CSVs for all 4 faults
- [ ] Generate manifest: `data/raw/manifest.csv` listing every run

### **Phase 4: Full Python Pipeline (Week 3+ — 16–24 hrs)**
*After Phase 3 complete*
- [ ] Window the real WEC-Sim CSVs
- [ ] Train CNN classifier
- [ ] Run experiments: early-detection, unseen-fault, noise-robustness, SHAP
- [ ] Generate figures for thesis

---

## Key Decisions You Need to Make NOW

| Decision | Options | Recommendation |
|----------|---------|---|
| **MATLAB environment** | MATLAB Online vs Local Desktop | Start with Online (free, browser-based) |
| **Mooring model** | Linear stiffness matrix (simpler) vs MoorDyn (higher fidelity) | Start with linear; MoorDyn is upgrade path |
| **Sea states** | Use 9 provided or fetch from real NDBC buoys | Use 9 provided for now; NDBC derivation is optional |
| **ML model first** | 1D-CNN (simpler) vs LSTM (temporal memory) | 1D-CNN first; add LSTM if CNN plateaus |
| **Severity levels** | Use config or customize | Use config; it's extensible |
| **Compound faults** | Include in first batch (label 4) | Yes, this is the novel part of your thesis |

---

## Rough Timeline (Assuming full-time effort)

| Week | Task | Effort | Blocker? |
|------|------|--------|----------|
| W1 | MATLAB setup + Gate 1 verification | 6 hrs | YES — if fails, redesign |
| W2 | Batch WEC-Sim runs (81 CSVs) | 12 hrs | Depends on MATLAB Online queue |
| W3 | Python pipeline (window, split, train CNN) | 16 hrs | No |
| W4 | Experiments (lead-time, unseen-fault, noise, SHAP) | 12 hrs | No |
| W5 | Writing, figures, thesis draft | 12 hrs | No |

---

## Summary: What to Do Right Now

1. **Verify MATLAB Online** has Simulink + Simscape Multibody (next 30 mins)
2. **Clone WEC-Sim** into a MATLAB workspace (1 hr)
3. **Run stock RM3 example** to confirm it works (1 hr)
4. **Set up Python venv** + install requirements (30 mins)
5. **Generate synthetic data** to test ML pipeline (`python -m tools.make_synthetic_data`) (10 mins)

**Once Gate 1 passes:** Run `matlab/run_batch.m` to generate real fault data (12–24 hrs overnight).

**You do NOT need:** external bounce data, custom WEC models, proprietary software. Everything is free/open-source.
