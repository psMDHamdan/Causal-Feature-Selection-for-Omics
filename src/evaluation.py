import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def plot_metrics_comparison(results_df, dest_dir="data"):
    """
    Plots a comparison of metrics across different models and feature sets.
    results_df should have columns: ['Feature_Set', 'Model', 'Metric', 'Value']
    """
    os.makedirs(dest_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    
    ax = sns.barplot(
        data=results_df,
        x="Metric", y="Value", hue="Feature_Set",
        palette="dark", alpha=.6
    )
    plt.title("Performance Comparison: Causal vs Traditional Feature Selection")
    plt.ylim(0, 1.05)
    
    out_path = os.path.join(dest_dir, "metrics_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    logging.info(f"Metrics plot saved to {out_path}")

def format_results_to_df(results_dict):
    """
    results_dict format: 
    {
        'Traditional': {'rf': {'Accuracy': 0.8...}, 'svm': {...}},
        'Causal': {'rf': {'Accuracy': 0.9...}, 'svm': {...}}
    }
    """
    rows = []
    for fset, models in results_dict.items():
        for model_name, metrics in models.items():
            for metric, value in metrics.items():
                if value is not None:
                    rows.append({
                        'Feature_Set': fset,
                        'Model': model_name,
                        'Metric': metric,
                        'Value': value
                    })
    return pd.DataFrame(rows)
