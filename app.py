#!/usr/bin/env python3
"""
Основной скрипт для обработки данных hh.csv
Использует паттерн "Цепочка ответственности"
"""

import sys
import os
import argparse
from typing import Dict, Any

from handlers.data_loader import DataLoader
from handlers.data_cleaner import DataCleaner
from handlers.feature_extractor import FeatureExtractor
from handlers.categorical_encoder import CategoricalEncoder
from handlers.normalizer import Normalizer
from handlers.data_saver import DataSaver


def setup_pipeline() -> DataLoader:
    """Создает и настраивает цепочку обработчиков."""
    # Создаем обработчики
    loader = DataLoader()
    cleaner = DataCleaner()
    extractor = FeatureExtractor()
    encoder = CategoricalEncoder()
    normalizer = Normalizer()
    saver = DataSaver()

    # Строим цепочку
    loader.set_next(cleaner) \
        .set_next(extractor) \
        .set_next(encoder) \
        .set_next(normalizer) \
        .set_next(saver)

    return loader


def main() -> None:
    """Точка входа в приложение."""
    parser = argparse.ArgumentParser(
        description='Обработка данных hh.csv с использованием паттерна "Цепочка ответственности"'
    )
    parser.add_argument(
        'input_file',
        type=str,
        help='Путь к CSV файлу (hh.csv)'
    )
    parser.add_argument(
        '-o', '--output-dir',
        type=str,
        default='.',
        help='Директория для сохранения результатов (по умолчанию: текущая директория)'
    )

    args = parser.parse_args()

    # Проверяем существование файла
    if not os.path.exists(args.input_file):
        print(f" Ошибка: Файл '{args.input_file}' не найден")
        sys.exit(1)

    # Создаем контекст
    context: Dict[str, Any] = {
        'input_file': args.input_file,
        'output_dir': args.output_dir,
        'df': None,
        'X': None,
        'y': None,
        'metadata': {}
    }

    print("=" * 60)
    print(" ПАЙПЛАЙН ОБРАБОТКИ ДАННЫХ HH.RU")
    print("=" * 60)

    try:
        # Создаем и запускаем пайплайн
        pipeline = setup_pipeline()
        result = pipeline.handle(context)

        if result.get('success', False):
            print("\n" + "=" * 60)
            print(" ОБРАБОТКА УСПЕШНО ЗАВЕРШЕНА!")
            print("=" * 60)
            print(f" Результаты сохранены в директории: {args.output_dir}")
            print(f"   • x_data.npy - матрица признаков ({result['X'].shape})")
            print(f"   • y_data.npy - целевая переменная ({result['y'].shape})")
            print(f"   • metadata.json - метаданные обработки")
            print(f"\n Статистика:")
            print(f"   Количество образцов: {result['X'].shape[0]:,}")
            print(f"   Количество признаков: {result['X'].shape[1]}")
            print(f"   Целевая переменная: min={result['y'].min():.4f}, "
                  f"max={result['y'].max():.4f}, mean={result['y'].mean():.4f}")
            sys.exit(0)
        else:
            print(f"\n Ошибка: {result.get('error', 'Неизвестная ошибка')}")
            sys.exit(1)

    except Exception as e:
        print(f"\n Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()