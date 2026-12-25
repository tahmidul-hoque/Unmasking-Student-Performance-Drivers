# Unmasking Behavioral Drivers of Undergraduate Academic Performance

A Multi-Task Early-Warning Benchmark Comparing Parametric Models and Tree Ensembles on the 493-Student *Student Performance Metrics Dataset*.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![Statsmodels](https://img.shields.io/badge/Statsmodels-OLS%20%7C%20Logit-green)
![LaTeX](https://img.shields.io/badge/Report-IEEE%20Conference-lightgrey)

---

## Overview

Early identification of academically at-risk undergraduate students is critical for timely advising and retention, especially in technical disciplines like Computer Science and Engineering (CSE). However, many predictive models rely heavily on **Last Semester GPA**, inducing a **Past-GPA Masking Effect** that obscures modifiable daily habits and makes the models unusable for incoming first-semester students.

This repository contains the complete reproducible Jupyter Notebook and IEEE-style conference paper benchmarking **seven machine learning models** across **three aligned tasks** under two experimental regimes:
* **Setup A (With Last GPA):** Full feature set including prior semester GPA.
* **Setup B (Early-Warning Ablation):** Prior semester GPA removed to unmask behavioral predictors and simulate first-semester screening.

---

## Key Findings

1. **Past-GPA Masking Effect Quantified:** Removing `Last` GPA causes OLS Linear Regression Test $R^2$ to drop from **0.7474** to **0.2811**, while **Random Forest** recovers non-linear predictive signal to **0.4436** ($+0.1625$ gain over OLS).
2. **Strong Early-Warning Screening:** Without any university grade history (Setup B), **Random Forest** achieves **87.88% accuracy** and **0.8955 Test ROC-AUC** (**0.9711 5-Fold CV AUC**) on binary at-risk screening ($\text{CGPA} < 3.00$), while **Binary Logistic Regression** achieves the highest recall (**82.86%**).
3. **Behavioral Drivers Unmasked:** In Setup B Binary Logistic Regression, higher **Classroom Attendance** ($\text{OR} = 0.2135, p < 0.0001$) and **Daily Study Preparation** ($\text{OR} = 0.0991, p < 0.0001$) sharply reduce probation risk, whereas heavy **Daily Video Gaming** ($\text{OR} = 5.6499, p < 0.0001$) and **Part-Time Employment** ($\text{OR} = 5.9882, p = 0.0051$) substantially increase risk.
4. **Actionable 80% Attendance Threshold:** Formal interaction testing confirms a significant $\text{Gaming} \times \text{Attendance}$ moderating effect ($\beta = +0.1504, p = 0.0043$). Among heavy gamers ($>3$ hours/day, $n = 302$), maintaining **80%--100% attendance** keeps the at-risk rate at **6.3%** (mean CGPA **3.524**), compared to **62.9%--100.0%** when attendance drops below 80%.

---

## Benchmark Summary

### Task 1: Continuous CGPA Regression
| Setup | Best Model | 5-Fold CV $R^2$ | Test $R^2$ | RMSE | MAE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Setup A (With Last)** | Random Forest | 0.8887 | **0.7898** | **0.2681** | **0.1471** |
| **Setup A (With Last)** | Gradient Boosting | **0.8999** | 0.7700 | 0.2805 | 0.1650 |
| **Setup B (Early-Warn)** | Random Forest | 0.6051 | **0.4436** | **0.4363** | **0.2785** |
| **Setup B (Early-Warn)** | Gradient Boosting | **0.6206** | 0.4413 | 0.4372 | 0.2803 |

### Task 2: Binary At-Risk Classification ($\text{CGPA} < 3.00$)
| Setup | Best Model | 5-Fold CV AUC | Accuracy | Recall | F1-Score | Test ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Setup A (With Last)** | Random Forest | **0.9963** | **0.9293** | 0.8571 | 0.8955 | **0.9647** |
| **Setup B (Early-Warn)** | Random Forest | **0.9711** | **0.8788** | 0.7429 | **0.8125** | **0.8955** |
| **Setup B (Early-Warn)** | Binary LogReg | 0.9321 | 0.8081 | **0.8286** | 0.7532 | 0.8714 |

### Task 3: Multinomial 3-Tier Academic Standing
| Setup | Best Model | 5-Fold CV Macro-F1 | Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Setup A (With Last)** | Random Forest | 0.8950 | **0.8586** | **0.8506** | **0.8583** |
| **Setup A (With Last)** | Gradient Boosting | **0.9179** | 0.8384 | 0.8219 | 0.8361 |
| **Setup B (Early-Warn)** | Gradient Boosting | **0.7446** | **0.6364** | **0.6126** | **0.6340** |

---

## Methodology & Pipeline Architecture

* **Data Audit:** Cleaned trailing whitespace in `Income` (restoring 4 true brackets from 10 fragmented strings), binary-encoded `Department` as `Is_CSE` (89.86% CSE), and parsed `Semester` numerically.
* **Leakage-Free Preprocessing:** Built three dedicated column-type pipelines (`num_pipeline`, `ord_pipeline`, `nom_pipeline`) assembled into `ColumnTransformer` objects (`preprocessor_A`, `preprocessor_B`) and wrapped inside each model's scikit-learn `Pipeline`.
* **Statistical Inference:** Maintained separate unscaled `ColumnTransformer` instances (`unscaled_A`, `unscaled_B`) for VIF diagnostics ($\max \text{VIF} = 1.538$) and Statsmodels OLS/Logit inference so $\beta$ coefficients and Adjusted Odds Ratios ($e^\beta$) remain in original units.
* **Validation:** Identical stratified 80/20 train/test split (394 train / 99 test) across all three tasks, with 5-fold cross-validation (`GridSearchCV`) and `class_weight="balanced"` for imbalanced classification.

---

## Repository Structure

```text
.
├── data/
│   └── ResearchInformation3.csv              # Student Performance Metrics Dataset (N = 493)
├── notebooks/
│   └── student_performance_analysis_v3.ipynb # Complete EDA, pipelines, modeling & explainability
├── report/
│   ├── student_performance_ieee_report.tex   # IEEEtran LaTeX source
│   ├── student_performance_ieee_report.pdf   # Compiled IEEE conference paper
│   └── figures/                              # Exported ROC, Permutation Importance & Heatmap plots
└── README.md
```

---

## Getting Started

### Prerequisites
Install the required Python packages:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels jupyter
```

### Running the Analysis
1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Place `ResearchInformation3.csv` in the working directory (or update the CSV path in Cell 2 of the notebook).
3. Launch Jupyter Notebook and run all cells:
   ```bash
   jupyter notebook notebooks/student_performance_analysis_v3.ipynb
   ```

---

## Dataset Citation

The dataset used in this study is publicly available on Mendeley Data:
> T. Hasan, M. M. Hasan, and T. Manzoor, "Student Performance Metrics Dataset," Mendeley Data, V1, 2024. doi: `10.17632/5b82ytz489.1`

---

## Authors

* **S. M. Tahmidul Hoque** — Dept. of Computer Science & Engineering, BRAC University (`sm.tahmidul.hoque@g.bracu.ac.bd`)
* **Fairuz Imam** — Dept. of Computer Science & Engineering, BRAC University (`fairuz.imam@g.bracu.ac.bd`)
* **Mirza Taqi Tahmid** — Dept. of Computer Science & Engineering, BRAC University (`mirza.taqi.tahmid@g.bracu.ac.bd`)
