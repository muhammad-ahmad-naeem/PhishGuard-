from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
class DataSetManager:
    TARGETS={"status":{"legitimate":0,"phishing":1},"class":{"B":0,"S":1}}
    CLASS_NAMES={"status":["Legitimate","Phishing"],"class":["Benign","Malware"]}
    def __init__(self,file_path="data/dataset_phishing.csv",test_size=0.2,random_state=42,drop_duplicates=True):
        self.file_path=Path(file_path)
        self.name=self.file_path.stem
        self.test_size=test_size
        self.random_state=random_state
        self.drop_duplicates=drop_duplicates
        self.data=None
        self.df=None
        self.target=None
        self.class_names=None
        self.feature_names=None
        self.imputer=None
        self.scaler=None
    def load_data(self):
        self.data=pd.read_csv(self.file_path,low_memory=False)
        found=[column for column in self.TARGETS if column in self.data.columns]
        if not found:
            raise ValueError("Target column 'status' or 'class' not found")
        self.target=found[0]
        self.class_names=self.CLASS_NAMES[self.target]
        return self.data
    def inspect(self):
        if self.data is None:
            self.load_data()
        print("Dataset:",self.name)
        print("Shape:",self.data.shape)
        print("Data types:")
        print(self.data.dtypes.value_counts())
        print("Missing values:",int(self.data.replace("?",np.nan).isna().sum().sum()))
        print("Duplicate rows:",int(self.data.duplicated().sum()))
        print("Class distribution:")
        print(self.data[self.target].value_counts())
    def clean(self):
        if self.data is None:
            self.load_data()
        data=self.data.drop_duplicates() if self.drop_duplicates else self.data
        y=data[self.target].map(self.TARGETS[self.target])
        if y.isna().any():
            raise ValueError("Unknown label in target column")
        X=data.drop(columns=[self.target,"url"],errors="ignore")
        X=X.apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
        self.df=X.assign(**{self.target:y.astype(int)})
        return self.df
    def outlier_summary(self):
        if self.df is None:
            self.clean()
        X=self.df.drop(columns=self.target)
        X=X.loc[:,X.nunique()>2]
        if X.empty:
            return "No outlier check needed: all features are binary"
        q1=X.quantile(0.25)
        q3=X.quantile(0.75)
        outliers=((X<q1-1.5*(q3-q1))|(X>q3+1.5*(q3-q1))).sum()
        return outliers.sort_values(ascending=False).head(10)
    def split_data(self):
        if self.df is None:
            self.clean()
        X=self.df.drop(columns=self.target)
        y=self.df[self.target]
        return train_test_split(X,y,test_size=self.test_size,random_state=self.random_state,stratify=y)
    def prepare_data(self,scale=True):
        X_train,X_test,y_train,y_test=self.split_data()
        self.imputer=SimpleImputer(strategy="most_frequent",keep_empty_features=True)
        self.feature_names=list(X_train.columns)
        train=self.imputer.fit_transform(X_train)
        test=self.imputer.transform(X_test)
        if scale:
            self.scaler=StandardScaler()
            train=self.scaler.fit_transform(train)
            test=self.scaler.transform(test)
        X_train=pd.DataFrame(train,columns=self.feature_names,index=X_train.index)
        X_test=pd.DataFrame(test,columns=self.feature_names,index=X_test.index)
        return X_train,X_test,y_train,y_test