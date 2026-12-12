import matplotlib.pyplot as plt
class Visualizer:
    def __init__(self, df, target="status", out_dir="outputs/eda"):
        self.df = df
        self.target = target
        self.out_dir = out_dir

    def _save(self, name):
        plt.tight_layout()
        plt.savefig(self.out_dir + "/" + name, dpi=150)
        plt.close()

    def _top_features(self, n):
        corr = self.df.corr(numeric_only=True)[self.target].drop(self.target)
        return corr.abs().sort_values(ascending=False).head(n).index.tolist()
    
    def plot_class_distribution(self):
        counts = self.df[self.target].value_counts().sort_index()
        plt.figure(figsize=(5, 4))
        plt.bar(["Legitimate", "Phishing"], counts.values, color=["tab:green", "tab:red"])
        plt.title("Class Distribution")
        plt.ylabel("Count")
        self._save("class_distribution.png")

    def plot_correlation_heatmap(self, top_n=15):
        cols = self._top_features(top_n) + [self.target]
        corr = self.df[cols].corr()
        plt.figure(figsize=(10, 8))
        plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar()
        plt.xticks(range(len(cols)), cols, rotation=90)
        plt.yticks(range(len(cols)), cols)
        for i in range(len(cols)):
            for j in range(len(cols)):
                plt.text(j, i, format(corr.iloc[i, j], ".2f"), ha="center", va="center", fontsize=6)
        plt.title("Correlation of Top Features with Target")
        self._save("correlation_heatmap.png")

    def plot_top_correlations(self, top_n=15):
        corr = self.df.corr(numeric_only=True)[self.target].drop(self.target)
        top = corr.reindex(corr.abs().sort_values(ascending=False).head(top_n).index)
        plt.figure(figsize=(8, 6))
        plt.barh(top.index[::-1], top.values[::-1])
        plt.title("Top Feature Correlations with Phishing")
        plt.xlabel("Correlation")
        self._save("top_correlations.png")

    def plot_feature_boxplots(self, top_n=6):
        features = self._top_features(top_n)
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for ax, f in zip(axes.flatten(), features):
            ax.boxplot([self.df[self.df[self.target] == 0][f], self.df[self.df[self.target] == 1][f]], showfliers=False)
            ax.set_xticks([1, 2])
            ax.set_xticklabels(["Legitimate", "Phishing"])
            ax.set_title(f)
        self._save("feature_boxplots.png")
        
    def run_all(self):
        self.plot_class_distribution()
        self.plot_correlation_heatmap()
        self.plot_top_correlations()
        self.plot_feature_boxplots()