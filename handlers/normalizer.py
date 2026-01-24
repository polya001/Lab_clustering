"""
Обработчик для нормализации числовых признаков.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any

from .base_handler import BaseHandler


class Normalizer(BaseHandler):
    """Нормализует числовые признаки."""

    def __init__(self):
        super().__init__("Нормализация признаков")

    def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Нормализует числовые признаки."""
        df = context['df']

        # Разделяем числовые и бинарные признаки
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        # Исключаем бинарные признаки из нормализации
        binary_cols = [col for col in numeric_cols if set(df[col].unique()).issubset({0, 1})]
        numeric_cols_to_normalize = [col for col in numeric_cols if col not in binary_cols]

        print(f"    Нормализация {len(numeric_cols_to_normalize)} числовых признаков...")

        # Min-Max нормализация
        for col in numeric_cols_to_normalize:
            min_val = df[col].min()
            max_val = df[col].max()

            if max_val > min_val:
                df[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                df[col] = 0.5

        # Преобразуем в numpy массивы
        X = df.values.astype(np.float32)

        context['X'] = X
        context['metadata']['final_feature_count'] = X.shape[1]
        context['metadata']['binary_features'] = binary_cols
        context['metadata']['normalized_features'] = numeric_cols_to_normalize

        print(f"    Признаки нормализованы. Размерность X: {X.shape}")

        return context