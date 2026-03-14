import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import VarianceThreshold
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(expr_path, pheno_path=None):
    """
    Load expression and phenotype data.
    """
    logging.info(f"Loading expression data from {expr_path}")
    # Typically, rows are genes, columns are samples in GEO. 
    # We want rows=samples, cols=genes for ML.
    # GEOparse pivot_samples('VALUE') has samples as columns and genes as index.
    expr_df = pd.read_csv(expr_path, index_col=0)
    
    # Transpose so samples are rows, genes are columns
    expr_df = expr_df.T
    
    pheno_df = None
    if pheno_path:
        logging.info(f"Loading phenotype data from {pheno_path}")
        pheno_df = pd.read_csv(pheno_path, index_col=0)
        
    return expr_df, pheno_df

def handle_missing_values(df, threshold=0.3):
    """
    Drop columns with > threshold missing values.
    Impute remaining with mean.
    """
    # drop genes (columns) with too many NaNs
    missing_ratio = df.isna().mean()
    cols_to_keep = missing_ratio[missing_ratio <= threshold].index
    logging.info(f"Dropping {len(df.columns) - len(cols_to_keep)} features due to >{threshold*100}% missingness.")
    df = df[cols_to_keep]
    
    # Impute
    imputer = SimpleImputer(strategy='mean')
    df_imputed = pd.DataFrame(imputer.fit_transform(df), index=df.index, columns=df.columns)
    logging.info("Missing values imputed using mean.")
    return df_imputed

def remove_low_variance(df, threshold=0.01):
    """
    Remove genes with variance < threshold.
    """
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(df)
    cols_to_keep = df.columns[selector.get_support()]
    logging.info(f"Dropping {len(df.columns) - len(cols_to_keep)} features due to low variance (<{threshold}).")
    df_filtered = df[cols_to_keep]
    return df_filtered

def normalize_data(df, method='standard'):
    """
    Normalize expression values.
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError("Method must be 'standard' or 'minmax'")
        
    df_norm = pd.DataFrame(scaler.fit_transform(df), index=df.index, columns=df.columns)
    logging.info(f"Data normalized using {method} scaler.")
    return df_norm

def preprocess_pipeline(expr_path, missing_thresh=0.3, var_thresh=0.01, norm_method='standard'):
    """
    Execute full preprocessing pipeline on expression data.
    """
    df, _ = load_data(expr_path)
    df = handle_missing_values(df, threshold=missing_thresh)
    df = remove_low_variance(df, threshold=var_thresh)
    df = normalize_data(df, method=norm_method)
    
    # Save preprocessed
    out_path = expr_path.replace('.csv', '_preprocessed.csv')
    df.to_csv(out_path)
    logging.info(f"Preprocessed data saved to {out_path}")
    return df, out_path

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--expr", type=str, required=True, help="Path to expression CSV")
    args = parser.parse_args()
    preprocess_pipeline(args.expr)
