"""
Обработчик для загрузки данных из CSV файла.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any

from .base_handler import BaseHandler


class DataLoader(BaseHandler):
    """Загружает данные из CSV файла с поддержкой разных кодировок."""

    def __init__(self):
        super().__init__("Загрузчик данных")

    def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Загружает CSV файл с автоматическим определением кодировки."""
        file_path = context['input_file']

        # Пробуем разные кодировки для русских символов
        encodings = ['utf-8', 'cp1251', 'windows-1251', 'ISO-8859-1']

        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
                print(f"   Файл загружен с кодировкой: {encoding}")
                break
            except (UnicodeDecodeError, LookupError):
                continue
        else:
            # Последняя попытка с указанием engine
            df = pd.read_csv(file_path, encoding='utf-8', engine='python', low_memory=False)

        # Удаляем столбец с ID если он есть
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
            print("    Удален столбец 'Unnamed: 0' (ID)")

        original_columns = list(df.columns)

        column_mapping = {}
        for col in df.columns:
            if 'Пол, возраст' in str(col):
                column_mapping[col] = 'personal_info'
            elif col == 'ЗП':
                column_mapping[col] = 'salary'
            elif 'Ищет работу' in str(col):
                column_mapping[col] = 'desired_position'
            elif col == 'Город':
                column_mapping[col] = 'city_info'
            elif col == 'Занятость':
                column_mapping[col] = 'employment_type'
            elif col == 'График':
                column_mapping[col] = 'schedule'
            elif 'Опыт' in str(col):
                column_mapping[col] = 'experience'
            elif 'место работы' in str(col):
                column_mapping[col] = 'last_workplace'
            elif 'должность' in str(col):
                column_mapping[col] = 'last_position'
            elif 'Образование' in str(col):
                column_mapping[col] = 'education'
            elif 'Обновление' in str(col):
                column_mapping[col] = 'resume_update'
            elif col == 'Авто':
                column_mapping[col] = 'car'

        df = df.rename(columns=column_mapping)

        context['df'] = df
        context['metadata']['original_columns'] = original_columns
        context['metadata']['renamed_columns'] = column_mapping
        context['metadata']['initial_shape'] = df.shape

        print(f"    Загружено: {df.shape[0]:,} строк, {df.shape[1]} колонок")

        return context