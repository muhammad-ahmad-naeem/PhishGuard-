import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
class DataSetManager:
    def __init__(self, path="data/dataset_phishing.csv", target="status", test_size=0.2, random_state=42):
        self.path = path
        self.target = target
        self.test_size = test_size
        self.random_state = random_state
        self.df = None
        self.cleaned = False
    def load_data(self):
        self.df = pd.read_csv(self.path)
        return self.df
    def inspect(self):
        print("Shape:", self.df.shape)
        print(self.df.dtypes.value_counts())
        print("Missing values:", int(self.df.isnull().sum().sum()))
        print("Duplicate rows:", int(self.df.duplicated().sum()))
        print(self.df[self.target].value_counts())
    def outlier_summary(self, top=10):
        numeric = self.df.select_dtypes("number").drop(columns=[self.target], errors="ignore")
        q1 = numeric.quantile(0.25)
        q3 = numeric.quantile(0.75)
        iqr = q3 - q1
        mask = (numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)
        return mask.sum().sort_values(ascending=False).head(top)
    def clean(self):
        if self.cleaned:
            return self.df
        self.df = self.df.drop(columns=["url"], errors="ignore").drop_duplicates()
        self.df[self.target] = self.df[self.target].map({"phishing": 1, "legitimate": 0})
        constant = [c for c in self.df.columns if self.df[c].nunique() <= 1]
        self.df = self.df.drop(columns=constant).reset_index(drop=True)
        self.cleaned = True
        return self.df
    def prepare_data(self, scale=False):
        if self.df is None:
            self.load_data()
        self.clean()
        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=self.test_size, stratify=y, random_state=self.random_state)
        imputer = SimpleImputer(strategy="median").fit(X_train)
        X_train = pd.DataFrame(imputer.transform(X_train), columns=X.columns, index=X_train.index)
        X_test = pd.DataFrame(imputer.transform(X_test), columns=X.columns, index=X_test.index)
        if scale:
            scaler = StandardScaler().fit(X_train)
            X_train = pd.DataFrame(scaler.transform(X_train), columns=X.columns, index=X_train.index)
            X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
        return X_train, X_test, y_train, y_test