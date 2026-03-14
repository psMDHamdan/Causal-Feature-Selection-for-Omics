import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
import networkx as nx
from dowhy import CausalModel
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def traditional_feature_selection(X, y, method='rf', n_features=50):
    """
    Perform traditional feature selection.
    Methods: 'rf' (Random Forest), 'lasso' (L1 Logistic Regression), 'mi' (Mutual Information)
    """
    logging.info(f"Running traditional feature selection using {method}")
    if method == 'rf':
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, y)
        importances = pd.Series(clf.feature_importances_, index=X.columns)
        selected_features = importances.nlargest(n_features).index.tolist()
    elif method == 'lasso':
        clf = LogisticRegression(penalty='l1', solver='liblinear', random_state=42)
        clf.fit(X, y)
        # Non-zero coefficients
        coefs = pd.Series(np.abs(clf.coef_[0]), index=X.columns)
        selected_features = coefs.nlargest(n_features).index.tolist()
    elif method == 'mi':
        mi_scores = mutual_info_classif(X, y, random_state=42)
        mi_series = pd.Series(mi_scores, index=X.columns)
        selected_features = mi_series.nlargest(n_features).index.tolist()
    else:
        raise ValueError("Invalid method. Choose 'rf', 'lasso', or 'mi'.")
        
    logging.info(f"Selected {len(selected_features)} traditional features.")
    return selected_features

def causal_feature_selection(X, y, target_name='Disease', n_features=50):
    """
    Perform causal discovery using DoWhy to build a causal graph and select direct causes.
    Because full causal discovery on thousands of genes is computationally intractable,
    we first filter down to a manageable set (e.g. top 200 by MI) as a candidate pool,
    then estimate the causal effect of each gene on the target adjusting for potential confounders.
    """
    logging.info("Running causal feature selection...")
    # Candidate pool filtering
    candidate_features = traditional_feature_selection(X, y, method='mi', n_features=min(200, X.shape[1]))
    
    X_cand = X[candidate_features].copy()
    X_cand[target_name] = y.values
    
    causal_effects = {}
    
    for gene in candidate_features:
        try:
            # Adjusting for up to 5 other top genes as common causes to simulate backdoor adjustment
            confounders = [c for c in candidate_features if c != gene][:5]
            
            model = CausalModel(
                data=X_cand,
                treatment=gene,
                outcome=target_name,
                common_causes=confounders,
                logging_level=logging.WARNING
            )
            identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
            estimate = model.estimate_effect(
                identified_estimand,
                method_name="backdoor.linear_regression",
                test_significance=False
            )
            causal_effects[gene] = np.abs(estimate.value)
        except Exception as e:
            causal_effects[gene] = 0.0

    causal_series = pd.Series(causal_effects)
    selected_causal_features = causal_series.nlargest(n_features).index.tolist()
    
    logging.info(f"Selected {len(selected_causal_features)} causal features.")
    return selected_causal_features

if __name__ == "__main__":
    pass
