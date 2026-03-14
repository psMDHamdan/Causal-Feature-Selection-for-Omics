import argparse
import os
import logging
import warnings
import pandas as pd
from sklearn.model_selection import train_test_split

# Local imports
from src.download_dataset import download_geo_dataset
from src.preprocessing import load_data, handle_missing_values, remove_low_variance, normalize_data
from src.feature_selection import traditional_feature_selection, causal_feature_selection
from src.models import train_and_evaluate
from src.evaluation import format_results_to_df, plot_metrics_comparison

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_synthetic_data(samples=500, features=1000, n_causal=20, n_correlated=30):
    """
    Creates synthetic omics data for testing the pipeline when a GEO dataset is not used.
    """
    import numpy as np
    logging.info("Creating synthetic omics dataset...")
    np.random.seed(42)
    
    # Base expression matrix
    X_matrix = np.random.randn(samples, features)
    
    # Create target (disease status)
    # The first 'n_causal' genes will directly cause the disease
    causal_weights = np.random.uniform(0.5, 2.0, n_causal) * np.random.choice([-1, 1], n_causal)
    logits = X_matrix[:, :n_causal].dot(causal_weights)
    probs = 1 / (1 + np.exp(-logits))
    y = df_target = (probs > 0.5).astype(int)
    
    # Create correlated genes (confounders / colliders)
    # These genes are strongly correlated with y but don't cause it
    # E.g. y causes these genes
    for i in range(n_causal, n_causal + n_correlated):
        X_matrix[:, i] += y * np.random.uniform(1.0, 3.0)
        
    # Convert to DataFrame
    gene_names = [f"Gene_{i}" for i in range(features)]
    X = pd.DataFrame(X_matrix, columns=gene_names)
    y_series = pd.Series(y, name='Disease')
    
    return X, y_series

def main():
    parser = argparse.ArgumentParser(description="Causal Feature Selection Pipeline for Omics")
    parser.add_argument("--dataset", type=str, default="synthetic", help="GEO ID (e.g., GSE2034) or 'synthetic'")
    parser.add_argument("--dest", type=str, default="data", help="Directory for data")
    parser.add_argument("--n_features", type=int, default=30, help="Number of features to select")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    
    # 1. Download or Generate Data
    if args.dataset != "synthetic":
        expr_path, pheno_path = download_geo_dataset(args.dataset, args.dest)
        if expr_path is None:
            logging.error("Failed to acquire dataset. Exiting.")
            return
            
        # 2. Preprocessing from GEO
        df, pheno = load_data(expr_path, pheno_path)
        y = None
        
        # Heuristically pick the first binary column in phenotype as target, or user needs to specify
        if pheno is not None:
             for col in pheno.columns:
                 if pheno[col].nunique() == 2:
                     y = pheno[col]
                     # Map to 0/1
                     y = (y == y.unique()[0]).astype(int)
                     logging.info(f"Selected '{col}' from phenotype as binary target.")
                     break
        if y is None:
            logging.error("No valid binary target found in phenotype data for classification.")
            return
    else:
        # Synthetic data
        df, y = create_synthetic_data()

    # Shared Preprocessing
    df = handle_missing_values(df, threshold=0.3)
    df = remove_low_variance(df, threshold=0.01)
    df = normalize_data(df, method='standard')

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.3, random_state=42, stratify=y)
    
    results = {
        'Traditional (MI)': {},
        'Causal (DoWhy)': {}
    }

    # 3. Traditional Feature Selection (MI as representative)
    trad_features = traditional_feature_selection(X_train, y_train, method='mi', n_features=args.n_features)
    X_train_trad = X_train[trad_features]
    X_test_trad = X_test[trad_features]

    # Models on Traditional Features
    for m in ['rf', 'svm', 'lr']:
        metrics, _ = train_and_evaluate(X_train_trad, X_test_trad, y_train, y_test, model_name=m)
        results['Traditional (MI)'][m] = metrics

    # 4. Causal Feature Selection
    causal_features = causal_feature_selection(X_train, y_train, target_name='Disease', n_features=args.n_features)
    X_train_causal = X_train[causal_features]
    X_test_causal = X_test[causal_features]

    # Models on Causal Features
    for m in ['rf', 'svm', 'lr']:
        metrics, _ = train_and_evaluate(X_train_causal, X_test_causal, y_train, y_test, model_name=m)
        results['Causal (DoWhy)'][m] = metrics

    # 5. Evaluation and formatting
    results_df = format_results_to_df(results)
    print("\n--- Final Results ---")
    print(results_df.to_string())
    
    # Save results to CSV
    results_csv_path = os.path.join(args.dest, "evaluation_results.csv")
    results_df.to_csv(results_csv_path, index=False)
    
    plot_metrics_comparison(results_df, args.dest)
    logging.info("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
