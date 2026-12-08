import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


class ModelBenchmark:

    def __init__(self, data_manager, pos_label="phishing", random_state=42):

        self.data_manager = data_manager
        self.pos_label = pos_label
        self.random_state = random_state

        if data_manager.X_train is None:
            data_manager.split_data(random_state=random_state)

        self.X_train = data_manager.X_train
        self.X_test = data_manager.X_test
        self.y_train = data_manager.y_train
        self.y_test = data_manager.y_test

        unique_labels = list(pd.Series(self.y_train).unique())
        if pos_label not in unique_labels:
            self.pos_label = unique_labels[-1]
        self.neg_label = [lbl for lbl in unique_labels if lbl != self.pos_label][0]

        self.models = {}
        self.trained_models = {}
        self.confusion_matrices = {}
        self.results_df = None

    def build_models(self, include_bonus=False):

        prep_scaled = self.data_manager.make_preprocessor(scaled=True)
        prep_unscaled = self.data_manager.make_preprocessor(scaled=False)

        self.models = {
            "Logistic Regression (Unscaled)": Pipeline([
                ("prep", prep_unscaled),
                ("model", LogisticRegression(max_iter=1000, random_state=self.random_state)),
            ]),
            "Logistic Regression (Scaled)": Pipeline([
                ("prep", prep_scaled),
                ("model", LogisticRegression(max_iter=1000, random_state=self.random_state)),
            ]),

            # 2. K-Nearest Neighbors (KNN): distance-based, needs scaling, test multiple k values
            "KNN (k=3)": Pipeline([
                ("prep", prep_scaled),
                ("model", KNeighborsClassifier(n_neighbors=3)),
            ]),
            "KNN (k=5)": Pipeline([
                ("prep", prep_scaled),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]),
            "KNN (k=7)": Pipeline([
                ("prep", prep_scaled),
                ("model", KNeighborsClassifier(n_neighbors=7)),
            ]),

            # 3. Decision Tree: compare unpruned vs depth-constrained (like lab_13)
            "Decision Tree (depth=4, min_leaf=10)": Pipeline([
                ("prep", prep_unscaled),
                ("model", DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=self.random_state)),
            ]),
            "Decision Tree (depth=10)": Pipeline([
                ("prep", prep_unscaled),
                ("model", DecisionTreeClassifier(max_depth=10, random_state=self.random_state)),
            ]),
            "Decision Tree (unconstrained)": Pipeline([
                ("prep", prep_unscaled),
                ("model", DecisionTreeClassifier(max_depth=None, random_state=self.random_state)),
            ]),

            # 4. Random Forest: ensemble bagging compared against a single Decision Tree
            "Random Forest (100 trees)": Pipeline([
                ("prep", prep_unscaled),
                ("model", RandomForestClassifier(n_estimators=100, random_state=self.random_state)),
            ]),
        }

        # Optional 5th Bonus Model: Gradient Boosting
        if include_bonus:
            self.models["Gradient Boosting (Bonus)"] = Pipeline([
                ("prep", prep_unscaled),
                ("model", GradientBoostingClassifier(random_state=self.random_state)),
            ])

        return self.models

    def _evaluate_predictions(self, y_true, y_pred):

        cm = confusion_matrix(
            y_true, y_pred, labels=[self.neg_label, self.pos_label]
        )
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

        if not self.models:
            self.build_models(include_bonus=include_bonus)

        rows = []

        for name, model in self.models.items():
            # 3. train
            model.fit(self.X_train, self.y_train)

            # 4. predict (on both train and test to check overfitting/underfitting)
            train_predicted = model.predict(self.X_train)
            test_predicted = model.predict(self.X_test)

            # 5. evaluate
            train_metrics = self._evaluate_predictions(self.y_train, train_predicted)
            test_metrics = self._evaluate_predictions(self.y_test, test_predicted)

            self.trained_models[name] = model
            self.confusion_matrices[name] = test_metrics["cm"]

            row = {
                "Model": name,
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
            }
            rows.append(row)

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
                estimator = model.named_steps["model"]
                if isinstance(estimator, DecisionTreeClassifier):
                    print("Tree Depth:", estimator.get_depth())
                    print("Leaf Count:", estimator.get_n_leaves())

        self.results_df = pd.DataFrame(rows).sort_values(
            by="F1-Score", ascending=False
        ).reset_index(drop=True)

        return self.results_df

    def get_comparison_table(self):

        if self.results_df is None:
            self.run(verbose=False)
        return self.results_df

    def get_best_model(self, metric="F1-Score"):

        table = self.get_comparison_table()
        best_row = table.sort_values(by=metric, ascending=False).iloc[0]
        best_name = best_row["Model"]
        return best_name, self.trained_models[best_name]
