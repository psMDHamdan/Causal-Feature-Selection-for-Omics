import argparse
import os
import GEOparse
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def download_geo_dataset(geo_id, dest_dir="data"):
    """
    Downloads and extracts a GEO dataset into a usable matrix format.
    """
    os.makedirs(dest_dir, exist_ok=True)
    logging.info(f"Downloading dataset {geo_id} to {dest_dir}...")
    
    try:
        # download soft file and parse
        gse = GEOparse.get_GEO(geo=geo_id, destdir=dest_dir)
        logging.info(f"Successfully downloaded and parsed {geo_id}")
        
        # We will extract the expression matrix. Pivot the GSM (sample) data
        expression_data = gse.pivot_samples('VALUE')
        
        # Save expression matrix
        expr_path = os.path.join(dest_dir, f"{geo_id}_expression.csv")
        expression_data.to_csv(expr_path)
        logging.info(f"Expression matrix saved to {expr_path}")
        
        # Save phenotype metadata
        phenotype_data = gse.phenotype_data
        pheno_path = os.path.join(dest_dir, f"{geo_id}_phenotype.csv")
        phenotype_data.to_csv(pheno_path)
        logging.info(f"Phenotype metadata saved to {pheno_path}")
        
        return expr_path, pheno_path

    except Exception as e:
        logging.error(f"Failed to download or parse {geo_id}: {e}")
        return None, None

def main():
    parser = argparse.ArgumentParser(description="Download and extract omics datasets from GEO.")
    parser.add_argument("--dataset", type=str, required=True, help="The GEO ID of the dataset (e.g., GSE2034)")
    parser.add_argument("--dest", type=str, default="data", help="Destination directory for data")
    args = parser.parse_args()
    
    download_geo_dataset(args.dataset, args.dest)

if __name__ == "__main__":
    main()
