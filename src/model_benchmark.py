import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


class ModelBenchmark:

    # Trains, Predicts and evaluates multiple classification models 
    # on the shared train/test split from DataSetManager.

    def __init__(self, data_manager=None, X_train=None, X_test=None, y_train=None, y_test=None, X_train_scaled=None, X_test_scaled=None, pos_label=1, random_state=42):
        
        self.pos_label = pos_label
        if pos_label == 1:
            self.neg_label = 0
        else:
            self.neg_label = 1
        self.random_state = random_state

        if data_manager is not None:
            self.X_train, self.X_test, self.y_train, self.y_test = data_manager.prepare_data(scale=False)
            self.X_train_scaled, self.X_test_scaled, _, _ = data_manager.prepare_data(scale=True)
        else:
            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test
            self.X_train_scaled = X_train_scaled if X_train_scaled is not None else X_train
            self.X_test_scaled = X_test_scaled if X_test_scaled is not None else X_test

        self.models = {}
        self.trained_models = {}
        self.confusion_matrices = {}
        self.results_df = None

    def build_models(self, include_bonus=False):

        # creates all required classification models and stores them in self.models

        self.models = {
            # 1. Logistic Regression: compare unscaled vs scaled
            "Logistic Regression (Unscaled)": (
                LogisticRegression(max_iter=2000, random_state=self.random_state),
                False,
            ),
            "Logistic Regression (Scaled)": (
                LogisticRegression(max_iter=2000, random_state=self.random_state),
                True,
            ),
            # 2. K-Nearest Neighbors (KNN): distance-based, uses scaled features
            "KNN (k=3)": (KNeighborsClassifier(n_neighbors=3), True),
            "KNN (k=5)": (KNeighborsClassifier(n_neighbors=5), True),
            "KNN (k=7)": (KNeighborsClassifier(n_neighbors=7), True),
            # 3. Decision Tree: compare depth-constrained vs unconstrained (overfitting check)
            "Decision Tree (depth=4, min_leaf=10)": (
                DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=self.random_state),
                False,
            ),
            "Decision Tree (depth=10)": (
                DecisionTreeClassifier(max_depth=10, random_state=self.random_state),
                False,
            ),
            "Decision Tree (unconstrained)": (
                DecisionTreeClassifier(max_depth=None, random_state=self.random_state),
                False,
            ),
            # 4. Random Forest: ensemble bagging compared against a single Decision Tree
            "Random Forest (100 trees)": (
                RandomForestClassifier(n_estimators=100, random_state=self.random_state),
                False,
            ),
        }

        # Optional 5th Bonus Model: Gradient Boosting
        if include_bonus:
            self.models["Gradient Boosting (Bonus)"] = (
                GradientBoostingClassifier(random_state=self.random_state),
                False,
            )

        return self.models

    def _evaluate_predictions(self, y_true, y_pred):

        # calcultate confusion matrix and tn fp fn tp and metrics (accuracy, precision, recall, f1-score)

        cm = confusion_matrix(y_true, y_pred, labels=[self.neg_label, self.pos_label])
        tn, fp, fn, tp = cm.ravel()

        return {
            "cm": cm,
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, pos_label=self.pos_label, zero_division=0),
            "Recall": recall_score(y_true, y_pred, pos_label=self.pos_label, zero_division=0),
            "F1-Score": f1_score(y_true, y_pred, pos_label=self.pos_label, zero_division=0),
        }

    def run(self, include_bonus=False, verbose=True):

        # Trains, predicts and evaluates all models on the shared train/test split, returning a comparison DataFrame.
        if not self.models:
            self.build_models(include_bonus=include_bonus)

        rows = []

        for name, (model, use_scaled) in self.models.items():
            X_tr = self.X_train_scaled if use_scaled else self.X_train
            X_te = self.X_test_scaled if use_scaled else self.X_test

            # 3. train
            model.fit(X_tr, self.y_train)

            # 4. predict (train + test to inspect overfitting/underfitting)
            train_predicted = model.predict(X_tr)
            test_predicted = model.predict(X_te)

            # 5. evaluate
            train_metrics = self._evaluate_predictions(self.y_train, train_predicted)
            test_metrics = self._evaluate_predictions(self.y_test, test_predicted)

            self.trained_models[name] = model
            self.confusion_matrices[name] = test_metrics["cm"]

            rows.append({
                "Model": name,
                "Scaled": use_scaled,
                "Train Accuracy": round(train_metrics["Accuracy"], 4),
                "Test Accuracy": round(test_metrics["Accuracy"], 4),
                "Overfit Gap": round(train_metrics["Accuracy"] - test_metrics["Accuracy"], 4),
                "Precision": round(test_metrics["Precision"], 4),
                "Recall": round(test_metrics["Recall"], 4),
                "F1-Score": round(test_metrics["F1-Score"], 4),
                "TP": test_metrics["TP"],
                "TN": test_metrics["TN"],
                "FP": test_metrics["FP"],
                "FN": test_metrics["FN"],
            })

            if verbose:
                print(f"\n=== {name} ===")
                print(
                    f"TP: {test_metrics['TP']}  TN: {test_metrics['TN']}  "
                    f"FP: {test_metrics['FP']}  FN: {test_metrics['FN']}"
                )
                print(f"Train Accuracy : {train_metrics['Accuracy']:.4f}")
                print(f"Test  Accuracy : {test_metrics['Accuracy']:.4f}")
                print(f"Precision      : {test_metrics['Precision']:.4f}")
                print(f"Recall         : {test_metrics['Recall']:.4f}")
                print(f"F1-Score       : {test_metrics['F1-Score']:.4f}")
                print("Confusion Matrix:\n", test_metrics["cm"])
                if isinstance(model, DecisionTreeClassifier):
                    print("Tree Depth:", model.get_depth())
                    print("Leaf Count:", model.get_n_leaves())

        self.results_df = pd.DataFrame(rows).sort_values(
            by="F1-Score", ascending=False
        ).reset_index(drop=True)

        return self.results_df

    def get_comparison_table(self):

        if self.results_df is None:
            self.run(verbose=False)
        return self.results_df

    def get_best_model(self, metric="F1-Score"):
        """Return (best_model_name, fitted_model) according to the chosen metric."""
        table = self.get_comparison_table()
        best_name = table.sort_values(by=metric, ascending=False).iloc[0]["Model"]
        return best_name, self.trained_models[best_name]

    def save_confusion_matrices(self, out_dir="outputs/confusion_matrices"):

        # Save a confusion matrix plot for each evaluated model.

        if not self.confusion_matrices:
            self.run(verbose=False)
        os.makedirs(out_dir, exist_ok=True)

        labels = ["Legitimate (0)", "Phishing (1)"]
        for name, cm in self.confusion_matrices.items():
            fig, ax = plt.subplots(figsize=(4.5, 4))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(labels)
            ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(name)

            thresh = cm.max() / 2.0
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j, i, str(cm[i, j]),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=12, fontweight="bold",
                    )

            safe_name = (
                name.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace(",", "")
                .replace("=", "")
            )
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"{safe_name}.png"), dpi=150)
            plt.close()

    def save_comparison_outputs(self, out_dir="outputs/comparisons"):

        #Save comparison CSV and model comparison charts.
        
        table = self.get_comparison_table()
        os.makedirs(out_dir, exist_ok=True)

        # Save CSV table
        table.to_csv(os.path.join(out_dir, "model_comparison.csv"), index=False)

        # 1. Test metrics comparison chart
        plt.figure(figsize=(11, 6))
        y_pos = range(len(table))
        plt.barh(y_pos, table["F1-Score"][::-1], color="tab:blue", label="F1-Score")
        plt.yticks(y_pos, table["Model"][::-1])
        plt.xlim(0, 1.05)
        plt.xlabel("F1-Score")
        plt.title("Model Comparison by Test F1-Score")
        for idx, val in enumerate(table["F1-Score"][::-1]):
            plt.text(val + 0.01, idx, f"{val:.4f}", va="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "model_f1_comparison.png"), dpi=150)
        plt.close()

        # 2. Train vs Test Accuracy chart (overfitting comparison)
        plt.figure(figsize=(11, 6))
        height = 0.35
        positions = list(range(len(table)))
        plt.barh([p + height / 2 for p in positions], table["Train Accuracy"][::-1], height=height, label="Train Accuracy", color="tab:orange")
        plt.barh([p - height / 2 for p in positions], table["Test Accuracy"][::-1], height=height, label="Test Accuracy", color="tab:green")
        plt.yticks(positions, table["Model"][::-1])
        plt.xlim(0, 1.05)
        plt.xlabel("Accuracy")
        plt.title("Train vs Test Accuracy (Overfitting Check)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "train_vs_test_accuracy.png"), dpi=150)
        plt.close()
