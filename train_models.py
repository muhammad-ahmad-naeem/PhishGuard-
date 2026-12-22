from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


class AndroidBenchmark:
    def __init__(self, X_train, X_test, y_train, y_test, random_state=42):
        if set(y_train) != {0, 1} or set(y_test) != {0, 1}:
            raise ValueError('Both splits must contain 0 (benign) and 1 (malware).')

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.random_state = random_state

        # Fit the scaler on training data only.
        scaler = StandardScaler()
        self.X_train_scaled = scaler.fit_transform(X_train)
        self.X_test_scaled = scaler.transform(X_test)
        self.rows = []
        self.matrices = []

    def logistic_regression(self):
        model1 = LogisticRegression(max_iter=2000, random_state=self.random_state)
        self.evaluate('Logistic Regression (Unscaled)', model1, scaled=False)

        model2 = LogisticRegression(max_iter=2000, random_state=self.random_state)
        self.evaluate('Logistic Regression (Scaled)', model2, scaled=True)

    def knn(self):
        model1 = KNeighborsClassifier(n_neighbors=3)
        self.evaluate('KNN (k=3)', model1, scaled=True)

        model2 = KNeighborsClassifier(n_neighbors=5)
        self.evaluate('KNN (k=5)', model2, scaled=True)

    def decision_tree(self):
        model1 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=self.random_state)
        self.evaluate('Decision Tree (depth=4, min_leaf=10)', model1, scaled=False)

        model2 = DecisionTreeClassifier(random_state=self.random_state)
        self.evaluate('Decision Tree (Unconstrained)', model2, scaled=False)

    def random_forest(self):
        model = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        self.evaluate('Random Forest (100 trees)', model, scaled=False)

    def gradient_boosting(self):
        model = GradientBoostingClassifier(random_state=self.random_state)
        self.evaluate('Gradient Boosting (Bonus)', model, scaled=False)

    def evaluate(self, name, model, scaled):
        X_train = self.X_train
        X_test = self.X_test
        if scaled:
            X_train = self.X_train_scaled
            X_test = self.X_test_scaled

        model.fit(X_train, self.y_train)
        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)

        train_accuracy = accuracy_score(self.y_train, pred_train)
        test_accuracy = accuracy_score(self.y_test, pred_test)
        gap = train_accuracy - test_accuracy
        precision = precision_score(self.y_test, pred_test, zero_division=0)
        recall = recall_score(self.y_test, pred_test, zero_division=0)
        f1 = f1_score(self.y_test, pred_test, zero_division=0)
        cm = confusion_matrix(self.y_test, pred_test, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        depth = model.get_depth() if isinstance(model, DecisionTreeClassifier) else None
        self.rows.append([name, scaled, train_accuracy, test_accuracy, gap,
                          precision, recall, f1, tp, tn, fp, fn, depth])
        self.matrices.append((name, cm))

    def run(self, include_bonus=False):
        self.rows = []
        self.matrices = []

        self.logistic_regression()
        self.knn()
        self.decision_tree()
        self.random_forest()
        if include_bonus:
            self.gradient_boosting()

        columns = ['Model', 'Scaled', 'Train Accuracy', 'Test Accuracy',
                   'Overfit Gap', 'Precision', 'Recall', 'F1-Score',
                   'TP', 'TN', 'FP', 'FN', 'Tree Depth']
        results = pd.DataFrame(self.rows, columns=columns)
        return results.sort_values('F1-Score', ascending=False, kind='stable').reset_index(drop=True)

    def save_confusion_matrices(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)

        for name, cm in self.matrices:
            display = ConfusionMatrixDisplay(cm, display_labels=['Benign (0)', 'Malware (1)'])
            display.plot(cmap='Blues', colorbar=False)
            display.ax_.set_title(name)

            filename = name.lower().replace(' ', '_')
            for symbol in '(),=':
                filename = filename.replace(symbol, '')

            display.figure_.tight_layout()
            display.figure_.savefig(out_dir / (filename + '.png'), dpi=150)
            plt.close(display.figure_)


def train_and_evaluate(data_manager, out_dir=None, include_bonus=False):
    """Run the Android benchmark using the split from the Android data manager."""
    X_train, X_test, y_train, y_test = data_manager.prepare_data(scale=False)
    benchmark = AndroidBenchmark(X_train, X_test, y_train, y_test)
    results = benchmark.run(include_bonus=include_bonus)

    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / 'outputs' / 'android_benchmark'
    out_dir = Path(out_dir)
    benchmark.save_confusion_matrices(out_dir / 'confusion_matrices')

    comparison_dir = out_dir / 'comparisons'
    comparison_dir.mkdir(parents=True, exist_ok=True)
    table = results.round(4)
    table.to_csv(comparison_dir / 'model_comparison.csv', index=False)

    # Compare training accuracy, test accuracy, and F1 for each model.
    scores = results.set_index('Model')[['Train Accuracy', 'Test Accuracy', 'F1-Score']]
    ax = scores.plot.bar(figsize=(12, 6), color=['blue', 'orange', 'green'])
    ax.set_title('Android Malware Model Comparison')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.1)
    ax.tick_params(axis='x', labelrotation=30)
    plt.setp(ax.get_xticklabels(), ha='right')
    ax.figure.tight_layout()
    ax.figure.savefig(comparison_dir / 'model_comparison.png', dpi=150)
    plt.close(ax.figure)

    print('\nAndroid Malware Model Comparison')
    print(table.to_string(index=False))
    print('\nBest Model by F1 Score:', results.loc[0, 'Model'])
    return results


def main(out_dir=None):
    from src.dataset_manager import DataSetManager

    project_dir = Path(__file__).resolve().parent
    manager = DataSetManager(project_dir / 'data' / 'android_malware.csv')
    return train_and_evaluate(manager, out_dir)


if __name__ == '__main__':
    main()
