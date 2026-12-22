from sklearn.preprocessing import StandardScaler
from src.dataset_manager import DataSetManager
from src.dataset_manager import DataSetManager
from src.visualizer import Visualizer
from src.model_benchmark import ModelBenchmark


if __name__ == "__main__":
    # Load and clean the dataset
    manager = DataSetManager()
    manager.load_data()
    manager.inspect()
    manager.clean()
    print(manager.outlier_summary())

    # Draw the dataset graphs
    visualizer = Visualizer(manager.df)
    visualizer.run_all()

    # Use the same split for every model
    X_train, X_test, y_train, y_test = manager.prepare_data(scale=False)

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    # Keep the original data for the unscaled models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train and evaluate the models
    benchmark = ModelBenchmark(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled
    )

    results = benchmark.run(include_bonus=True)

    print("\nModel Comparison")
    print(results.to_string(index=False))

    # Save the graphs and comparison table
    benchmark.save_confusion_matrices()
    benchmark.save_comparison_outputs()

    best_name, best_model = benchmark.get_best_model()
    print("\nBest Model by F1 Score:", best_name)
