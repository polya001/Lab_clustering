"""
Обработчик для кодирования категориальных признаков.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any

from .base_handler import BaseHandler


class CategoricalEncoder(BaseHandler):
    """Кодирует категориальные признаки в числовые."""

    def __init__(self):
        super().__init__("Кодирование категориальных данных")

    def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Кодирует категориальные признаки."""
        df = context['df']

        # Сохраняем информацию о категориальных колонках
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        context['metadata']['categorical_columns'] = categorical_cols

        print(f"   Обработка {len(categorical_cols)} категориальных колонок...")

        for col in categorical_cols:
            unique_count = df[col].nunique()

            if unique_count == 1:
                # Удаляем колонку с одним значением
                df = df.drop(columns=[col])
                print(f"       Удалена колонка '{col}' (1 уникальное значение)")

            elif unique_count == 2:
                # Бинарное кодирование
                df[col] = pd.factorize(df[col])[0]
                print(f"      Бинарное кодирование: '{col}'")

            elif 3 <= unique_count <= 10:
                # One-Hot кодирование для небольшого количества категорий
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
                print(f"      One-Hot кодирование: '{col}' → {dummies.shape[1]} признаков")

            elif 11 <= unique_count <= 50:
                # Частотное кодирование для среднего количества категорий
                freq = df[col].value_counts(normalize=True)
                df[col] = df[col].map(freq)
                df[col] = df[col].fillna(0)
                print(f"      Частотное кодирование: '{col}' ({unique_count} категорий)")

            else:
                # Для признаков с высокой кардинальностью - оставляем только топ-N
                top_n = 10
                top_values = df[col].value_counts().head(top_n).index
                df[col] = df[col].apply(lambda x: x if x in top_values else 'Other')

                # Теперь применяем One-Hot кодирование
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
                print(f"     One-Hot для топ-{top_n}: '{col}' → {dummies.shape[1]} признаков")

        # Преобразуем оставшиеся нечисловые колонки
        non_numeric = df.select_dtypes(exclude=[np.number]).columns
        for col in non_numeric:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            except:
                df = df.drop(columns=[col])

        # Заполняем пропуски
        df = df.fillna(0)

        context['df'] = df
        context['metadata']['final_columns_before_normalization'] = list(df.columns)

        print(f"    После кодирования: {df.shape[1]} признаков")

        return context