import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


class ModelBenchmark:
    #Train and compare phishing classifiers on the same data split.

    def __init__(self, data_manager=None, X_train=None, X_test=None,
                 y_train=None, y_test=None, X_train_scaled=None,
                 X_test_scaled=None, pos_label=1, random_state=42):
        if data_manager is not None:
            X_train, X_test, y_train, y_test = data_manager.prepare_data(scale=False)
            X_train_scaled, X_test_scaled, _, _ = data_manager.prepare_data(scale=True)

        if X_train_scaled is None or X_test_scaled is None:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

        self.X_train = X_train
        self.X_test = X_test
        self.X_train_scaled = X_train_scaled
        self.X_test_scaled = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        self.random_state = random_state
        self.pos_label = pos_label
        self.verbose = True
        self.rows = []
        self.models = []
        self.matrices = []
        self.results_df = None

    def logistic_regression(self):
        # Logistic Regression (Unscaled)
        model1 = LogisticRegression(max_iter=2000, random_state=self.random_state)
        model1.fit(self.X_train, self.y_train)

        pred1_train = model1.predict(self.X_train)
        pred1_test = model1.predict(self.X_test)
        self.evaluate("Logistic Regression (Unscaled)", model1, pred1_train, pred1_test, False)

        # Logistic Regression (Scaled)
        model2 = LogisticRegression(max_iter=2000, random_state=self.random_state)
        model2.fit(self.X_train_scaled, self.y_train)

        pred2_train = model2.predict(self.X_train_scaled)
        pred2_test = model2.predict(self.X_test_scaled)
        self.evaluate("Logistic Regression (Scaled)", model2, pred2_train, pred2_test, True)

    def knn(self):
        # KNN (k=3)
        model1 = KNeighborsClassifier(n_neighbors=3)
        model1.fit(self.X_train_scaled, self.y_train)

        pred1_train = model1.predict(self.X_train_scaled)
        pred1_test = model1.predict(self.X_test_scaled)
        self.evaluate("KNN (k=3)", model1, pred1_train, pred1_test, True)

        # KNN (k=5)
        model2 = KNeighborsClassifier(n_neighbors=5)
        model2.fit(self.X_train_scaled, self.y_train)

        pred2_train = model2.predict(self.X_train_scaled)
        pred2_test = model2.predict(self.X_test_scaled)
        self.evaluate("KNN (k=5)", model2, pred2_train, pred2_test, True)

        # KNN (k=7)
        model3 = KNeighborsClassifier(n_neighbors=7)
        model3.fit(self.X_train_scaled, self.y_train)

        pred3_train = model3.predict(self.X_train_scaled)
        pred3_test = model3.predict(self.X_test_scaled)
        self.evaluate("KNN (k=7)", model3, pred3_train, pred3_test, True)

    def decision_tree(self):
        # Decision Tree (depth=4, min_leaf=10)
        model1 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=self.random_state)
        model1.fit(self.X_train, self.y_train)

        pred1_train = model1.predict(self.X_train)
        pred1_test = model1.predict(self.X_test)
        self.evaluate("Decision Tree (depth=4, min_leaf=10)", model1, pred1_train, pred1_test, False)

        # Decision Tree (depth=10)
        model2 = DecisionTreeClassifier(max_depth=10, random_state=self.random_state)
        model2.fit(self.X_train, self.y_train)

        pred2_train = model2.predict(self.X_train)
        pred2_test = model2.predict(self.X_test)
        self.evaluate("Decision Tree (depth=10)", model2, pred2_train, pred2_test, False)

        # Decision Tree (unconstrained)
        model3 = DecisionTreeClassifier(random_state=self.random_state)
        model3.fit(self.X_train, self.y_train)

        pred3_train = model3.predict(self.X_train)
        pred3_test = model3.predict(self.X_test)
        self.evaluate("Decision Tree (unconstrained)", model3, pred3_train, pred3_test, False)

    def random_forest(self):
        # Random Forest (100 trees)
        model = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        model.fit(self.X_train, self.y_train)

        pred_train = model.predict(self.X_train)
        pred_test = model.predict(self.X_test)
        self.evaluate("Random Forest (100 trees)", model, pred_train, pred_test, False)

    def gradient_boosting(self):
        # Gradient Boosting (Bonus)
        model = GradientBoostingClassifier(random_state=self.random_state)
        model.fit(self.X_train, self.y_train)

        pred_train = model.predict(self.X_train)
        pred_test = model.predict(self.X_test)
        self.evaluate("Gradient Boosting (Bonus)", model, pred_train, pred_test, False)

    def evaluate(self, name, model, pred_train, pred_test, scaled):
        # Calculate the scores and keep one result row for each model.
        train_accuracy = accuracy_score(self.y_train, pred_train)
        test_accuracy = accuracy_score(self.y_test, pred_test)
        gap = train_accuracy - test_accuracy
        precision = precision_score(self.y_test, pred_test, pos_label=self.pos_label, zero_division=0)
        recall = recall_score(self.y_test, pred_test, pos_label=self.pos_label, zero_division=0)
        f1 = f1_score(self.y_test, pred_test, pos_label=self.pos_label, zero_division=0)

        labels = [1 - self.pos_label, self.pos_label]
        cm = confusion_matrix(self.y_test, pred_test, labels=labels)
        tn, fp, fn, tp = cm.ravel()

        self.models.append(model)
        self.matrices.append(cm)
        self.rows.append([name, scaled, train_accuracy, test_accuracy, gap,
                          precision, recall, f1, tp, tn, fp, fn])

        if self.verbose:
            print("\n", name)
            print("Train Accuracy:", round(train_accuracy, 4))
            print("Test Accuracy:", round(test_accuracy, 4))
            print("Precision:", round(precision, 4))
            print("Recall:", round(recall, 4))
            print("F1 Score:", round(f1, 4))
            print("Confusion Matrix:\n", cm)
            print("TP:", tp, "TN:", tn, "FP:", fp, "FN:", fn)
            if isinstance(model, DecisionTreeClassifier):
                print("Tree Depth:", model.get_depth())
                print("Leaf Count:", model.get_n_leaves())

    def run(self, include_bonus=False, verbose=True):
        """Start a fresh comparison each time main.py calls run()."""
        self.verbose = verbose
        self.rows = []
        self.models = []
        self.matrices = []

        self.logistic_regression()
        self.knn()
        self.decision_tree()
        self.random_forest()
        if include_bonus:
            self.gradient_boosting()

        columns = ["Model", "Scaled", "Train Accuracy", "Test Accuracy",
                   "Overfit Gap", "Precision", "Recall", "F1-Score",
                   "TP", "TN", "FP", "FN"]
        self.results_df = pd.DataFrame(self.rows, columns=columns)
        return self.get_comparison_table()

    def get_comparison_table(self):
        if self.results_df is None:
            return self.run(verbose=False)
        table = self.results_df.sort_values(by="F1-Score", ascending=False, kind="stable")
        return table.reset_index(drop=True).round(4)

    def get_best_model(self, metric="F1-Score"):
        if self.results_df is None:
            self.run(verbose=False)
        # The original row number matches the fitted model in self.models.
        index = self.results_df[metric].idxmax()
        name = self.results_df.loc[index, "Model"]
        return name, self.models[index]

    def save_confusion_matrices(self, out_dir="outputs/confusion_matrices"):
        if self.results_df is None:
            self.run(verbose=False)

        os.makedirs(out_dir, exist_ok=True)
        labels = ['Legitimate (0)', 'Phishing (1)']
        if self.pos_label == 0:
            labels.reverse()

        for i in range(len(self.matrices)):
            name = self.results_df.loc[i, 'Model']
            cm = self.matrices[i]

            plt.figure(figsize=(6, 5))
            plt.imshow(cm, cmap='Blues', vmin=0, vmax=cm.max() * 2)
            plt.title(name)
            plt.xlabel('Predicted Class')
            plt.ylabel('Actual Class')
            plt.xticks([0, 1], labels)
            plt.yticks([0, 1], labels)

            # plt.text takes the column first and then the row
            plt.text(0, 0, cm[0, 0], ha='center', va='center', fontsize=14)
            plt.text(1, 0, cm[0, 1], ha='center', va='center', fontsize=14)
            plt.text(0, 1, cm[1, 0], ha='center', va='center', fontsize=14)
            plt.text(1, 1, cm[1, 1], ha='center', va='center', fontsize=14)

            filename = name.lower().replace(' ', '_')
            for symbol in '(),=':
                filename = filename.replace(symbol, '')

            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, filename + '.png'), dpi=150)
            plt.close()

    def save_comparison_outputs(self, out_dir="outputs/comparisons"):
        import numpy as np

        os.makedirs(out_dir, exist_ok=True)
        table = self.get_comparison_table()
        table.to_csv(os.path.join(out_dir, 'model_comparison.csv'), index=False)

        models = table['Model']
        f1_scores = table['F1-Score']
        train_accuracy = table['Train Accuracy']
        test_accuracy = table['Test Accuracy']
        x = np.arange(len(models))

        # F1 score comparison
        plt.figure(figsize=(10, 6))
        plt.bar(x, f1_scores, color=['blue', 'orange', 'green', 'red', 'purple'])

        avg_f1 = np.mean(f1_scores)
        plt.axhline(y=avg_f1, color='black', linestyle='--', label='Average F1 Score')

        plt.title('F1 Score of Each Model')
        plt.xlabel('Models')
        plt.ylabel('F1 Score')
        plt.xticks(x, models, rotation=35, ha='right')
        plt.ylim(0, 1.15)
        plt.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'model_f1_comparison.png'), dpi=150)
        plt.close()

        # Training and testing accuracy
        plt.figure(figsize=(10, 6))
        plt.bar(x - 0.2, train_accuracy, width=0.4, color='blue', label='Train Accuracy')
        plt.bar(x + 0.2, test_accuracy, width=0.4, color='orange', label='Test Accuracy')

        plt.title('Train vs Test Accuracy')
        plt.xlabel('Models')
        plt.ylabel('Accuracy')
        plt.xticks(x, models, rotation=35, ha='right')
        plt.ylim(0, 1.15)
        plt.grid(True, axis='y', linestyle=':', alpha=0.7)
        plt.legend(loc='upper right', ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'train_vs_test_accuracy.png'), dpi=150)
        plt.close()
