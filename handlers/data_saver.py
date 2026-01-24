"""
Обработчик для сохранения данных в файлы.
"""

import numpy as np
import json
import os
import pandas as pd
from typing import Dict, Any

from .base_handler import BaseHandler


class DataSaver(BaseHandler):
    """Сохраняет данные в .npy файлы и метаданные в JSON."""

    def __init__(self):
        super().__init__("Сохранение данных")

    def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Сохраняет данные в файлы."""
        X = context['X']
        y = context['y']
        output_dir = context['output_dir']

        # Создаем директорию, если не существует
        os.makedirs(output_dir, exist_ok=True)

        # Пути к файлам
        x_path = os.path.join(output_dir, 'x_data.npy')
        y_path = os.path.join(output_dir, 'y_data.npy')
        metadata_path = os.path.join(output_dir, 'metadata.json')

        # Сохраняем данные
        np.save(x_path, X)
        np.save(y_path, y)

        # Сохраняем метаданные
        if 'metadata' in context:
            # Преобразуем numpy типы в стандартные Python типы
            serializable_metadata = self._make_serializable(context['metadata'])
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_metadata, f, ensure_ascii=False, indent=2)

        # Проверяем, что файлы созданы
        files_created = all(os.path.exists(p) for p in [x_path, y_path, metadata_path])

        if not files_created:
            raise IOError("Не удалось создать выходные файлы")

        context['success'] = True
        context['output_files'] = {
            'x_data': x_path,
            'y_data': y_path,
            'metadata': metadata_path
        }

        print(f"    Данные сохранены:")
        print(f"     • x_data.npy: {X.shape}")
        print(f"     • y_data.npy: {y.shape}")
        print(f"     • metadata.json: создан")

        return context

    def _make_serializable(self, obj: Any) -> Any:
        """Рекурсивно преобразует объект в сериализуемый формат."""
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._make_serializable(item) for item in obj)
        elif isinstance(obj, set):
            return list(self._make_serializable(item) for item in obj)
        elif pd.isna(obj):  # Обработка NaN
            return None
        else:
            return obj