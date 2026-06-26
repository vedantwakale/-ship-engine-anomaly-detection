# Ship Engine Anomaly Detection

Unsupervised anomaly detection on marine propulsion engine sensor data using three statistical and machine learning methods — IQR, One-Class SVM, and Isolation Forest — reconciled into a high-confidence shortlist of suspect engine cycles.

---

## Problem Statement

Unplanned engine failures at sea are among the most costly and dangerous events in commercial shipping. Modern marine engines continuously emit sensor data, but raw readings are noisy and only a small fraction of unusual values reflect a genuine developing fault.

The goal of this project is to surface a **1–5% shortlist** of engine cycles that warrant closer inspection — using method agreement as the trust signal rather than relying on any single algorithm.

---

## Dataset

- **Source:** Cambridge Data Science Programme (publicly available)
- **Size:** 19,535 engine cycles
- **Features:** 6 continuous sensor channels

| Feature | What it indicates when it drifts |
|---|---|
| Engine RPM | Over-speed → wear/overheating; under-speed → mechanical/fuel issue |
| Lubricating Oil Pressure | Low → insufficient lubrication; high → blockage |
| Fuel Pressure | High → injector/filter issue; low → pump failure |
| Coolant Pressure | Low → coolant leak; high → blockage or head-gasket failure |
| Lubricating Oil Temperature | High → lubricant degradation; low → inadequate film |
| Coolant Temperature | High → overheating; low → not yet at operating temperature |

---

## Methods Applied

### 1. IQR (Interquartile Range) — Statistical Method
- Computed IQR bounds per feature and flagged cycles breaching those bounds
- Threshold set at **2 or more features** flagged simultaneously to stay within the 1–5% goal
- Most anomalies concentrated in **Lubricating Oil Temperature** and **Fuel Pressure**
- **Flagged: 422 cycles (2.16%)**

### 2. One-Class SVM
- Hyperparameter grid search over `gamma` and `nu` values
- Best combination: `gamma=0.1`, `nu=0.05`
- PCA-based 2D visualisation showed clear separation of anomalies from the normal cluster
- **Flagged: 978 cycles (5.01%)**

### 3. Isolation Forest
- 500 trees, contamination set to 5%
- Most consistent method — robust to feature scaling and needs fewer splits
- 89% overlap with One-Class SVM (868/977 anomalies in common)
- 40% overlap with IQR (393/977) — the disagreement itself is informative
- **Flagged: 977 cycles (5.00%)**

---

## Results

| Method | Flagged | % of Dataset |
|---|---|---|
| IQR (≥2 features) | 422 | 2.16% |
| One-Class SVM | 978 | 5.01% |
| Isolation Forest | 977 | 5.00% |
| **Three-way intersection** | **233** | **1.2%** |

**233 cycles were flagged by all three methods simultaneously** — these form the high-confidence shortlist that a fleet engineer should prioritise for inspection.

Isolation Forest performed most consistently, supported by its strong agreement with One-Class SVM and its inherent robustness to feature scaling.

---

## Tech Stack

- **Language:** Python 3.13
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/ship-engine-anomaly-detection.git
cd ship-engine-anomaly-detection

# 2. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# 3. Launch the notebook
jupyter lab Ship_engine_anomaly_detection.ipynb
```

> The dataset is loaded directly from a public URL inside the notebook — no separate download needed.

---

## Key Takeaways

- **Flag rate is a tunable parameter**, not a fixed output. All three methods were configured to stay within the 1–5% operational target.
- **Method agreement is more meaningful than method choice.** The 89% overlap between Isolation Forest and One-Class SVM gives high confidence that those flagged cycles reflect real multivariate anomalies.
- **Domain interpretability matters.** Lubricating oil temperature and fuel pressure being the dominant flag drivers aligns with what a marine engineer would expect from physical reasoning.

---

## Author

**Vedant Wakale**  
B.Tech in Ocean Engineering and Naval Architecture  
Indian Institute of Technology, Kharagpur  
[GitHub](https://github.com/<your-username>) · [LinkedIn](https://linkedin.com/in/<your-linkedin>)
