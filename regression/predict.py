import os
import numpy as np
import argparse
import sys
import mlflow
import mlflow.tensorflow
import tensorflow as tf
from utils import normalized_to_rubles

mlflow.set_tracking_uri("http://kamnsv.com:55000/")

def get_best_run_id(output_dir='models'):
    run_id_file = os.path.join(output_dir, 'best_run_id.txt')
    if os.path.exists(run_id_file):
        with open(run_id_file, 'r') as f:
            return f.read().strip()
    else:
        raise RuntimeError("Файл с run_id не найден. Обучите модель сначала.")

def load_model(output_dir='models'):
    run_id = get_best_run_id(output_dir)
    model_uri = f"runs:/{run_id}/tf_model"
    model = mlflow.tensorflow.load_model(model_uri)
    return model

def predict_salaries(x_path: str, model=None) -> list:
    if model is None:
        model = load_model()
    X = np.load(x_path)
    y_pred_norm = model.predict(X).flatten()
    salaries = normalized_to_rubles(y_pred_norm)
    return salaries.tolist()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('x_data', type=str, help='Path to x_data.npy')
    args = parser.parse_args()

    if not os.path.exists(args.x_data):
        print(f"Файл {args.x_data} не найден", file=sys.stderr)
        sys.exit(1)

    salaries = predict_salaries(args.x_data)
    print("[")
    for s in salaries:
        print(f"  {s:.2f},")
    print("]")

if __name__ == '__main__':
    main()