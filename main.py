from src.dataset_manager import DataSetManager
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