# Causal Feature Selection for Omics

A modular Python machine learning pipeline that applies causal inference to high-dimensional biological (omics) data to discover robust, biologically interpretable features. 

Traditional biological feature selection methods rely heavily on correlation (e.g., Mutual Information, Random Forests, LASSO), which often flags confounders and highly correlated "passenger" genes that don't directly influence the disease outcome. This project addresses the issue by constructing directed causal graphs (using `DoWhy`) to isolate variables that have a direct causal effect on the target, resulting in superior predictive generalization and more meaningful biological insights.

## Features

- **Automated Data Acquisition**: Programmatically download datasets directly from the Gene Expression Omnibus (GEO) via their ID (e.g., `GSE2034`).
- **Data Preprocessing**: Handles missing value imputation, low-variance gene filtering, and standard normalization scaling.
- **Traditional Feature Selection**: Built-in methods utilizing Random Forest Importance, Mutual Information, and L1 Regularization (LASSO).
- **Causal Feature Selection**: Filters high-dimensional spaces down to candidate pools, and performs backdoor adjustment using DoWhy to estimate direct structural causal effects.
- **Model Training & Evaluation**: Evaluates Random Forest, Support Vector Machines (SVM), and Logistic Regression across both Traditional and Causal feature sets. Reports standard ML metrics (Accuracy, Precision, Recall, F1, ROC-AUC) and generates visual bar-chart comparisons.

## Project Structure

```text
Causal-Feature-Selection-for-Omics/
├── pipeline.py                   # Main orchestration script
├── requirements.txt              # Project dependencies 
├── src/
│   ├── download_dataset.py       # GEO parsing module
│   ├── preprocessing.py          # Value imputation and scaling
│   ├── feature_selection.py      # Traditional vs Causal selection logic
│   ├── models.py                 # ML model workflows
│   └── evaluation.py             # Metrics and visualizations
└── data/                         # Folder generated on runtime for data tracking
```

## Installation

Ensure you have Python 3.8+ installed on your system.

**1. Clone the repository:**
```bash
git clone https://github.com/psMDHamdan/Causal-Feature-Selection-for-Omics.git
cd "Causal-Feature-Selection-for-Omics"
```

**2. Create and activate a Virtual Environment:**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```

**3. Install Dependencies:**
```bash
pip install -r requirements.txt
```

## Usage

You can run the full end-to-end pipeline through `pipeline.py`. 

### Running on Real Data (GEO)
To download, process, and evaluate a known GEO dataset (e.g., GSE2034 Breast Cancer expressions):

```bash
python pipeline.py --dataset GSE2034 --n_features 20
```
*Note: Due to the high-dimensionality of biological datasets, extracting causal graphs will take some computation time depending on your machine.*

### Running on Synthetic Data (Testing)
If you want to quickly verify the pipeline functionality without downloading gigabytes of data from the NCBI servers:

```bash
python pipeline.py --dataset synthetic --n_features 20
```

### Outputs
Upon completion, the pipeline will output:
- Raw expression and phenotype matrices stored in `data/`
- Command-line summaries for the ML metrics (ROC-AUC, F1, etc.)
- A comparison barplot saved to `data/metrics_comparison.png`
- Raw metrics data saved to `data/evaluation_results.csv`
