from src.dataset_manager import DataSetManager
from src.model_benchmark import ModelBenchmark
from src.visualizer import Visualizer

if __name__ == "__main__":
    manager = DataSetManager()
    manager.load_data()
    manager.inspect()
    manager.clean()
    print(manager.outlier_summary())
    Visualizer(manager.df).run_all()
    X_train, X_test, y_train, y_test = manager.prepare_data()
    X_train_s, X_test_s, _, _ = manager.prepare_data(scale=True)
    print(X_train.shape, X_test.shape, X_train_s.shape)

    benchmark = ModelBenchmark(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_scaled=X_train_s,
        X_test_scaled=X_test_s,
    )
    results = benchmark.run(include_bonus=True, verbose=True)
    print("\n=== Final Model Comparison Table ===")
    print(results.to_string(index=False))

    benchmark.save_confusion_matrices()
    benchmark.save_comparison_outputs()
    best_name, _ = benchmark.get_best_model()
    print("\nBest Model (by F1-Score):", best_name)