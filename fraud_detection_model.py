"""
AI-Based Fraud Detection System for Financial Transactions
BU7081 – Programming for Business Analytics
University of Chester

Author: [Your Name] | Student ID: [J-Number]
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
#  1. DATA GENERATION (Simulated Transaction Dataset)
# ─────────────────────────────────────────────

def generate_transaction_dataset(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic financial transaction dataset.
    In production, this would be replaced with real bank/payment data.

    Features:
        transaction_amount   : Value of the transaction in GBP
        transaction_hour     : Hour of the day (0-23)
        transaction_frequency: Number of transactions in past 24h
        unusual_location     : 1 if transaction is from unusual country/city
        new_device           : 1 if transaction is from an unrecognised device

    Target:
        is_fraud : 0 = Legitimate, 1 = Fraudulent
    """
    np.random.seed(seed)
    n_legitimate = int(n_samples * 0.85)
    n_fraud = n_samples - n_legitimate

    # --- Legitimate transactions ---
    legit = pd.DataFrame({
        'transaction_amount':    np.random.lognormal(5.5, 1.2, n_legitimate),
        'transaction_hour':      np.random.normal(13, 4, n_legitimate).clip(0, 23).astype(int),
        'transaction_frequency': np.random.poisson(3, n_legitimate).clip(1, 10),
        'unusual_location':      np.random.binomial(1, 0.05, n_legitimate),  # rarely unusual
        'new_device':            np.random.binomial(1, 0.08, n_legitimate),  # rarely new device
        'is_fraud':              np.zeros(n_legitimate, dtype=int)
    })

    # --- Fraudulent transactions (different statistical profile) ---
    fraud = pd.DataFrame({
        'transaction_amount':    np.random.lognormal(8.5, 0.8, n_fraud),   # higher amounts
        'transaction_hour':      np.random.choice([0,1,2,3,22,23], n_fraud), # late night
        'transaction_frequency': np.random.poisson(12, n_fraud).clip(5, 20), # burst activity
        'unusual_location':      np.random.binomial(1, 0.85, n_fraud),      # usually unusual
        'new_device':            np.random.binomial(1, 0.80, n_fraud),      # usually new device
        'is_fraud':              np.ones(n_fraud, dtype=int)
    })

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  2. DECISION TREE MODEL
# ─────────────────────────────────────────────

class FraudDetectionModel:
    """Decision Tree Classifier for fraud detection."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 20):
        self.clf = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            class_weight='balanced',  # Handle class imbalance
            random_state=42
        )
        self.feature_names = [
            'transaction_amount',
            'transaction_hour',
            'transaction_frequency',
            'unusual_location',
            'new_device'
        ]
        self.is_trained = False

    def train(self, df: pd.DataFrame) -> dict:
        """Train the model and return performance metrics."""
        X = df[self.feature_names]
        y = df['is_fraud']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        self.clf.fit(X_train, y_train)
        self.is_trained = True

        # Evaluate
        y_pred = self.clf.predict(X_test)
        y_prob = self.clf.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy':  round(accuracy_score(y_test, y_pred), 4),
            'auc_score': round(roc_auc_score(y_test, y_prob), 4),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(
                y_test, y_pred,
                target_names=['Legitimate', 'Fraud'],
                output_dict=True
            )
        }
        return metrics

    def predict(self, transaction: dict) -> dict:
        """
        Predict whether a single transaction is fraudulent.

        Parameters
        ----------
        transaction : dict with keys:
            amount, hour, frequency, unusual_location, new_device

        Returns
        -------
        dict with prediction and confidence score
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")

        features = np.array([[
            transaction['amount'],
            transaction['hour'],
            transaction['frequency'],
            transaction['unusual_location'],
            transaction['new_device']
        ]])

        prediction = self.clf.predict(features)[0]
        probability = self.clf.predict_proba(features)[0]

        risk_score = round(float(probability[1]) * 100, 2)
        label = 'FRAUD' if prediction == 1 else 'LEGITIMATE'

        # Risk level classification
        if risk_score >= 70:
            risk_level = 'HIGH'
        elif risk_score >= 40:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'LOW'

        return {
            'prediction': label,
            'risk_score': risk_score,
            'risk_level': risk_level,
            'legitimate_probability': round(float(probability[0]) * 100, 2),
            'fraud_probability': round(float(probability[1]) * 100, 2)
        }

    def get_decision_rules(self) -> str:
        """Return human-readable decision rules from the tree."""
        return export_text(
            self.clf,
            feature_names=self.feature_names,
            max_depth=3
        )


# ─────────────────────────────────────────────
#  3. RULE-BASED SYSTEM (Part B – Rule-Based Technique)
# ─────────────────────────────────────────────

def rule_based_check(transaction: dict) -> dict:
    """
    Rule-based association rule checks (Part B of assignment).
    Example rules derived from domain knowledge.
    """
    flags = []
    score = 0

    # Rule 1: Very high transaction amount
    if transaction['amount'] > 5000:
        flags.append("HIGH_AMOUNT: Transaction exceeds £5,000 threshold")
        score += 30

    # Rule 2: Transaction at unusual hours
    if transaction['hour'] in [0, 1, 2, 3, 22, 23]:
        flags.append("ODD_HOURS: Transaction at unusual time (late night/early morning)")
        score += 20

    # Rule 3: Burst transaction frequency
    if transaction['frequency'] > 10:
        flags.append("HIGH_FREQUENCY: More than 10 transactions in 24 hours")
        score += 25

    # Rule 4: New device + unusual location (association rule)
    if transaction['new_device'] == 1 and transaction['unusual_location'] == 1:
        flags.append("DEVICE+LOCATION: New device AND unusual location (high-risk combination)")
        score += 40

    # Rule 5: High amount + new device
    if transaction['amount'] > 2000 and transaction['new_device'] == 1:
        flags.append("AMOUNT+DEVICE: High amount from unrecognised device")
        score += 20

    return {
        'flags': flags,
        'rule_score': min(score, 100),
        'flagged': score >= 40
    }


# ─────────────────────────────────────────────
#  4. MONTE CARLO SIMULATION (Part B – Predictive Technique)
# ─────────────────────────────────────────────

def monte_carlo_fraud_simulation(n_simulations: int = 10000) -> dict:
    """
    Monte Carlo simulation to estimate expected annual fraud losses.
    Demonstrates the predictive technique discussed in Part B.
    """
    np.random.seed(42)

    annual_losses = []
    for _ in range(n_simulations):
        # Monthly transaction volume (±20% variance)
        monthly_volume = np.random.normal(50000, 10000)
        # Fraud rate (1–3%)
        fraud_rate = np.random.uniform(0.01, 0.03)
        # Average fraud transaction value (£500–£5,000)
        avg_fraud_value = np.random.uniform(500, 5000)
        # Detection rate of the system (85–98%)
        detection_rate = np.random.uniform(0.85, 0.98)

        monthly_fraud = monthly_volume * fraud_rate * avg_fraud_value
        undetected = monthly_fraud * (1 - detection_rate)
        annual_losses.append(undetected * 12)

    annual_losses = np.array(annual_losses)

    return {
        'mean_annual_loss':   round(float(np.mean(annual_losses)), 2),
        'std_annual_loss':    round(float(np.std(annual_losses)), 2),
        'p5_loss':            round(float(np.percentile(annual_losses, 5)), 2),
        'p95_loss':           round(float(np.percentile(annual_losses, 95)), 2),
        'simulations_run':    n_simulations
    }


# ─────────────────────────────────────────────
#  5. MAIN – DEMONSTRATION
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("  AI-BASED FRAUD DETECTION SYSTEM  ")
    print("  BU7081 – University of Chester    ")
    print("=" * 60)

    # Generate dataset
    print("\n[1] Generating transaction dataset...")
    df = generate_transaction_dataset(1000)
    print(f"    Total transactions: {len(df)}")
    print(f"    Legitimate: {(df['is_fraud']==0).sum()} | Fraud: {(df['is_fraud']==1).sum()}")
    print(df.describe().round(2))

    # Train model
    print("\n[2] Training Decision Tree model...")
    model = FraudDetectionModel(max_depth=5)
    metrics = model.train(df)
    print(f"    Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"    AUC Score: {metrics['auc_score']:.4f}")
    print(f"    Confusion Matrix:\n    {metrics['confusion_matrix']}")

    # Single prediction examples
    print("\n[3] Sample predictions:")

    test_cases = [
        {'amount': 150.00,  'hour': 14, 'frequency': 3, 'unusual_location': 0, 'new_device': 0},
        {'amount': 8500.00, 'hour': 2,  'frequency': 15, 'unusual_location': 1, 'new_device': 1},
        {'amount': 3200.00, 'hour': 11, 'frequency': 6, 'unusual_location': 0, 'new_device': 1},
    ]
    labels = ["Typical legitimate", "Classic fraud", "Borderline case"]

    for txn, lbl in zip(test_cases, labels):
        result = model.predict(txn)
        rules  = rule_based_check(txn)
        print(f"\n  {lbl}:")
        print(f"    ML Decision  : {result['prediction']} (Risk: {result['risk_score']}% – {result['risk_level']})")
        print(f"    Rule Flags   : {len(rules['flags'])} | Flagged: {rules['flagged']}")

    # Decision rules
    print("\n[4] Decision Tree Rules (first 3 levels):")
    print(model.get_decision_rules())

    # Monte Carlo
    print("\n[5] Monte Carlo Simulation – Annual Fraud Loss Estimate:")
    mc = monte_carlo_fraud_simulation()
    print(f"    Mean annual undetected loss : £{mc['mean_annual_loss']:,.2f}")
    print(f"    Std deviation              : £{mc['std_annual_loss']:,.2f}")
    print(f"    5th percentile             : £{mc['p5_loss']:,.2f}")
    print(f"    95th percentile            : £{mc['p95_loss']:,.2f}")
    print(f"    Simulations run            : {mc['simulations_run']:,}")

    print("\n[DONE] All components executed successfully.")
