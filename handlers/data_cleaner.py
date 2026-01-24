"""
Обработчик для очистки и предобработки данных.
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, Any

from .base_handler import BaseHandler


class DataCleaner(BaseHandler):
    """Выполняет очистку данных: удаление спецсимволов, обработка пропусков."""

    def __init__(self):
        super().__init__("Очистка данных")

    def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Выполняет очистку данных."""
        df = context['df']

        # 1. Удаление специальных символов
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].apply(lambda x: self._clean_text(x) if isinstance(x, str) else x)

        # 2. Обработка пропусков
        missing_before = df.isnull().sum().sum()

        # Заполняем числовые колонки медианой
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)

        # Заполняем категориальные колонки модой
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Не указано'
                df[col] = df[col].fillna(mode_val)

        missing_after = df.isnull().sum().sum()

        # 3. Удаление дубликатов
        rows_before = len(df)
        df = df.drop_duplicates()
        rows_after = len(df)

        context['df'] = df
        context['metadata']['missing_fixed'] = missing_before - missing_after
        context['metadata']['duplicates_removed'] = rows_before - rows_after

        print(f"    Исправлено пропусков: {missing_before - missing_after}")
        print(f"    Удалено дубликатов: {rows_before - rows_after}")
        print(f"    Текущий размер: {df.shape[0]:,} строк, {df.shape[1]} колонок")

        return context

    def _clean_text(self, text: str) -> str:
        """Очищает текст от специальных символов."""
        if not isinstance(text, str):
            return text


        text = text.replace('\ufeff', '').replace('\xa0', ' ')

        text = re.sub(r'[\x00-\x1F\x7F]', '', text)

        text = re.sub(r'\s+', ' ', text)

        return text.strip()