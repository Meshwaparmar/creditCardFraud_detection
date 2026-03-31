import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the credit card fraud dataset from a CSV file."""
    return pd.read_csv(csv_path)


def train_test_split_data(df: pd.DataFrame, target_col: str = "Class", test_size: float = 0.2, random_state: int = 42):
    """Split the dataset into train and test sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def apply_smote(X_train, y_train, random_state: int = 42):
    """Apply SMOTE to handle class imbalance on the training data."""
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    return X_res, y_res

