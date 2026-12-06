from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
class DataSetManager:
    def __init__(self, file_path, target_column):
        self.file_path = Path(file_path)
        self.target_column = target_column
        self.data = None
        self.X_train = self.X_test = None
        self.y_train = self.y_test = None

    def load_data(self):
        if not self.file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.file_path}")
        self.data = pd.read_csv(self.file_path)
        if self.target_column not in self.data.columns:
            raise ValueError(
                f"Target '{self.target_column}' not found. "
                f"Available columns: {list(self.data.columns)}"
            )
        self.data = self.data.replace([np.inf, -np.inf], np.nan)
        self.data = self.data.dropna(subset=[self.target_column])
        return self.data

    def inspect_data(self):
        if self.data is None:
            self.load_data()
        print("Shape:", self.data.shape)
        print("\\nData types:\\n", self.data.dtypes)
        print("\\nMissing values:\\n", self.data.isna().sum().sort_values(ascending=False).head(15))
        print("\\nDuplicate rows:", self.data.duplicated().sum())
        print("\\nClass counts:\\n", self.data[self.target_column].value_counts())

    def split_data(self, test_size=0.2, random_state=42):
        if self.data is None:
            self.load_data()
        X = self.data.drop(columns=[self.target_column])
        y = self.data[self.target_column]
        stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            stratify=stratify
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def make_preprocessor(self, scaled=True):
        if self.X_train is None:
            raise RuntimeError("Call split_data() before make_preprocessor().")
        nums = self.X_train.select_dtypes(include=np.number).columns.tolist()
        cats = self.X_train.select_dtypes(exclude=np.number).columns.tolist()
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scaled:
            num_steps.append(("scaler", StandardScaler()))
        num_pipe = Pipeline(num_steps)
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        return ColumnTransformer([
            ("numeric", num_pipe, nums),
            ("categorical", cat_pipe, cats)
        ])