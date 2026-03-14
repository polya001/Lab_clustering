import os
import numpy as np
import argparse
import mlflow
import mlflow.tensorflow
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

from nn_model import create_mlp
from utils import normalized_to_rubles  # только для справки

# Устанавливаем tracking URI на удалённый сервер
MLFLOW_TRACKING_URI = "http://kamnsv.com:55000/"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def load_data(x_path: str, y_path: str):
    X = np.load(x_path)
    y = np.load(y_path)
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--x-data', type=str, default='x_data.npy')
    parser.add_argument('--y-data', type=str, default='y_data.npy')
    parser.add_argument('--output-dir', type=str, default='models')
    parser.add_argument('--experiment-name', type=str, default='LIne Regression HH')
    parser.add_argument('--fio', type=str, required=True,
                        help='ФИО на латинице, например ivanov_ivan')
    parser.add_argument('--hidden-layers', type=int, nargs='+', default=[128, 64, 32])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--l2-reg', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Загрузка данных
    X, y = load_data(args.x_data, args.y_data)

    # 2. Разделение на train/val/test (60/20/20)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, shuffle=True
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, shuffle=True
    )

    # 3. Инициализация MLflow
    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run() as run:
        # Логируем параметры
        mlflow.log_params({
            'hidden_layers': args.hidden_layers,
            'dropout': args.dropout,
            'l2_reg': args.l2_reg,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'learning_rate': args.learning_rate,
            'input_dim': X.shape[1],
            'fio': args.fio
        })

        # 4. Создание и компиляция модели
        model = create_mlp(
            input_dim=X.shape[1],
            hidden_layers=args.hidden_layers,
            dropout_rate=args.dropout,
            l2_reg=args.l2_reg
        )
        optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

        # 5. Колбэки
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
        )

        # 6. Обучение
        history = model.fit(
            X_train, y_train,
            batch_size=args.batch_size,
            epochs=args.epochs,
            validation_data=(X_val, y_val),
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )

        # 7. Оценка на тесте
        y_pred = model.predict(X_test).flatten()
        r2 = r2_score(y_test, y_pred)
        test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

        mlflow.log_metrics({
            'test_loss': test_loss,
            'test_mae': test_mae,
            'r2_score_test': r2
        })

        # Логируем кривые обучения
        for metric in ['loss', 'mae', 'val_loss', 'val_mae']:
            if metric in history.history:
                for epoch, value in enumerate(history.history[metric]):
                    mlflow.log_metric(metric, value, step=epoch)

        # 8. Сохранение модели локально (на всякий случай)
        model_path = os.path.join(args.output_dir, f"model_{run.info.run_id}.h5")
        model.save(model_path)
        mlflow.log_artifact(model_path, artifact_path="models")

        # Регистрация модели в MLflow Model Registry с нужным именем
        model_name = f"{args.fio}_FCN"
        mlflow.tensorflow.log_model(
            model,
            artifact_path="tf_model",
            registered_model_name=model_name
        )

        print(f"✅ Модель обучена. Run ID: {run.info.run_id}")
        print(f"Тестовая R2: {r2:.4f}")
        print(f"Тестовая MAE: {test_mae:.4f} (в нормализованных единицах)")


if __name__ == '__main__':
    main()