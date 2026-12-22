from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
class Visualizer:
    DATASETS={"status":("dataset_phishing",["Legitimate","Phishing"]),"class":("android_malware",["Benign","Malware"])}
    def __init__(self,df,output_dir="outputs"):
        self.df=df
        self.target=[column for column in self.DATASETS if column in df.columns][0]
        dataset_name,self.class_names=self.DATASETS[self.target]
        self.eda_dir=Path(output_dir)/"eda"/dataset_name
        self.matrix_dir=Path(output_dir)/"confusion_matrices"/dataset_name
        self.comparison_dir=Path(output_dir)/"comparisons"/dataset_name
        for folder in (self.eda_dir,self.matrix_dir,self.comparison_dir):
            folder.mkdir(parents=True,exist_ok=True)
    def _save(self,figure,path):
        figure.tight_layout()
        figure.savefig(path,dpi=150)
        plt.close(figure)
    def _top_features(self,X,y,count):
        varying=X.loc[:,X.nunique()>1]
        return varying.corrwith(y).abs().sort_values(ascending=False).head(count).index.tolist()
    def plot_class_distribution(self,y):
        counts=y.value_counts().sort_index()
        figure,axis=plt.subplots(figsize=(6,4))
        bars=axis.bar([self.class_names[i] for i in counts.index],counts.values,color=["tab:blue","tab:red"])
        axis.bar_label(bars)
        axis.set_title("Class Distribution")
        axis.set_ylabel("Samples")
        self._save(figure,self.eda_dir/"class_distribution.png")
    def plot_correlation_heatmap(self,X,y,count=15):
        data=X[self._top_features(X,y,count)].assign(target=y)
        matrix=data.corr()
        figure,axis=plt.subplots(figsize=(11,9))
        image=axis.imshow(matrix,cmap="coolwarm",vmin=-1,vmax=1)
        axis.set_xticks(range(len(matrix)),matrix.columns,rotation=90,fontsize=8)
        axis.set_yticks(range(len(matrix)),matrix.columns,fontsize=8)
        axis.set_title("Correlation of Top Features")
        figure.colorbar(image)
        self._save(figure,self.eda_dir/"correlation_heatmap.png")
    def plot_feature_distributions(self,X,y,count=4):
        features=self._top_features(X,y,count)
        figure,axes=plt.subplots(2,2,figsize=(11,8))
        for axis,feature in zip(axes.flat,features):
            values=X[feature].dropna()
            labels=y.loc[values.index]
            if values.nunique()<=2:
                means=values.groupby(labels).mean()
                axis.bar([self.class_names[i] for i in means.index],means.values,color=["tab:blue","tab:red"])
                axis.set_ylabel("Mean value")
            else:
                bins=np.histogram_bin_edges(values,bins=30)
                for label,name in enumerate(self.class_names):
                    axis.hist(values[labels==label],bins=bins,alpha=0.6,label=name)
                axis.legend()
            axis.set_title(feature,fontsize=9)
        self._save(figure,self.eda_dir/"feature_distributions.png")
    def plot_top_correlations(self,X,y,count=15):
        features=self._top_features(X,y,count)
        values=X[features].corrwith(y)[::-1]
        figure,axis=plt.subplots(figsize=(10,7))
        axis.barh(values.index,values.values)
        axis.set_title("Top Features Correlated with Target")
        axis.set_xlabel("Correlation")
        self._save(figure,self.eda_dir/"top_correlations.png")
    def run_all(self):
        X=self.df.drop(columns=self.target)
        y=self.df[self.target]
        self.plot_class_distribution(y)
        self.plot_correlation_heatmap(X,y)
        self.plot_feature_distributions(X,y)
        self.plot_top_correlations(X,y)
    def plot_confusion_matrix(self,matrix,model_name):
        matrix=np.asarray(matrix)
        figure,axis=plt.subplots(figsize=(5,4))
        image=axis.imshow(matrix,cmap="Blues")
        axis.set_xticks(range(len(self.class_names)),self.class_names)
        axis.set_yticks(range(len(self.class_names)),self.class_names)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(model_name)
        for (row,column),value in np.ndenumerate(matrix):
            axis.text(column,row,str(value),ha="center",va="center",color="white" if value>matrix.max()/2 else "black")
        figure.colorbar(image)
        self._save(figure,self.matrix_dir/(model_name.replace(" ","_")+".png"))
    def plot_model_comparison(self,results):
        table=pd.DataFrame(results)
        figure,axis=plt.subplots(figsize=(11,6))
        table.plot(kind="bar",ax=axis)
        axis.set_title("Model Comparison")
        axis.set_ylabel("Score")
        axis.set_ylim(0,1.05)
        axis.tick_params(axis="x",rotation=30)
        axis.legend(loc="lower right")
        self._save(figure,self.comparison_dir/"model_comparison.png")