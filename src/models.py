import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_model(model_name):
    """
    Returns an instantiated scikit-learn model.
    """
    if model_name == 'rf':
        return RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_name == 'svm':
        return SVC(probability=True, random_state=42)
    elif model_name == 'lr':
        return LogisticRegression(max_iter=1000, random_state=42)
    else:
        raise ValueError("Invalid model name. Choose 'rf', 'svm', or 'lr'")

def train_and_evaluate(X_train, X_test, y_train, y_test, model_name='rf'):
    """
    Trains a model and returns evaluation metrics.
    """
    logging.info(f"Training {model_name}...")
    model = get_model(model_name)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    # the positive class probabilities for ROC-AUC
    # We assume y is binary (0/1)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)
        if y_prob.shape[1] > 1:
            y_prob = y_prob[:, 1]
    else:
        y_prob = model.decision_function(X_test)
        
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1 Score': f1_score(y_test, y_pred, zero_division=0)
    }
    try:
        metrics['ROC-AUC'] = roc_auc_score(y_test, y_prob)
    except Exception as e:
        metrics['ROC-AUC'] = None
        
    return metrics, model
