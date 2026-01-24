"""
Обработчик для извлечения признаков из сырых данных.
"""

import pandas as pd
import numpy as np
import re
from datetime import datetime
from typing import Dict, Any

from .base_handler import BaseHandler


class FeatureExtractor(BaseHandler):
    """Извлекает признаки из текстовых полей."""

    def __init__(self):
        super().__init__("Извлечение признаков")

    def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Извлекает признаки из данных."""
        df = context['df']

        # 1. Извлечение целевой переменной - зарплаты
        df['salary_numeric'] = df['salary'].apply(self._extract_salary)

        # Удаляем строки с нулевой зарплатой
        df = df[df['salary_numeric'] > 0]

        # Логарифмируем зарплату для нормализации распределения
        df['salary_log'] = np.log1p(df['salary_numeric'])

        # Нормализуем зарплату
        min_salary = df['salary_log'].min()
        max_salary = df['salary_log'].max()
        df['salary_normalized'] = (df['salary_log'] - min_salary) / (max_salary - min_salary)

        # Сохраняем целевую переменную
        context['y'] = df['salary_normalized'].values

        # Удаляем исходные колонки зарплаты
        df = df.drop(columns=['salary', 'salary_numeric', 'salary_log', 'salary_normalized'])

        # 2. Извлечение признаков из personal_info
        df['age'] = df['personal_info'].apply(self._extract_age)
        df['gender'] = df['personal_info'].apply(self._extract_gender)
        df = df.drop(columns=['personal_info'])

        # 3. Извлечение признаков из city_info
        df['city'] = df['city_info'].apply(self._extract_city)
        df['willing_to_relocate'] = df['city_info'].apply(self._extract_relocation_willingness)
        df['willing_to_business_trips'] = df['city_info'].apply(self._extract_business_trips_willingness)
        df = df.drop(columns=['city_info'])

        # 4. Извлечение опыта работы
        df['experience_months'] = df['experience'].apply(self._extract_experience)
        df = df.drop(columns=['experience'])

        # 5. Извлечение уровня образования
        df['education_level'] = df['education'].apply(self._extract_education_level)
        df['education_year'] = df['education'].apply(self._extract_education_year)
        df = df.drop(columns=['education'])

        # 6. Обработка даты обновления резюме
        df['resume_update_days'] = df['resume_update'].apply(self._extract_days_since_update)
        df = df.drop(columns=['resume_update'])

        # 7. Наличие автомобиля
        df['has_car'] = df['car'].apply(lambda x: 1 if 'Имеется' in str(x) else 0)
        df = df.drop(columns=['car'])

        # 8. Текстовые признаки
        text_columns = ['desired_position', 'last_workplace', 'last_position']
        for col in text_columns:
            if col in df.columns:
                df[f'{col}_length'] = df[col].astype(str).apply(len)
                df[f'{col}_word_count'] = df[col].astype(str).apply(lambda x: len(str(x).split()))

        context['df'] = df
        context['metadata']['extracted_features'] = list(df.columns)

        print(f"    Извлечено {len(df.columns)} признаков")

        return context

    def _extract_salary(self, value: Any) -> float:
        """Извлекает числовое значение зарплаты."""
        if pd.isna(value):
            return 0.0

        text = str(value)

        # Убираем пробелы между цифрами (для тысяч)
        text = text.replace(' ', '')

        # Ищем все числа в тексте
        numbers = re.findall(r'[\d,]+', text)

        if numbers:
            # Берем первое найденное число
            num_str = numbers[0].replace(',', '')
            try:
                salary = float(num_str)
                # Если зарплата меньше 100, возможно это в тысячах
                if salary < 100:
                    salary *= 1000
                return salary
            except:
                return 0.0

        return 0.0

    def _extract_age(self, text: str) -> float:
        """Извлекает возраст из текста."""
        if pd.isna(text):
            return np.nan

        match = re.search(r'(\d+)\s*год', str(text))
        if match:
            try:
                return float(match.group(1))
            except:
                pass

        return np.nan

    def _extract_gender(self, text: str) -> str:
        """Извлекает пол из текста."""
        if pd.isna(text):
            return 'unknown'

        text_lower = str(text).lower()
        if 'муж' in text_lower:
            return 'male'
        elif 'жен' in text_lower:
            return 'female'
        return 'unknown'

    def _extract_city(self, text: str) -> str:
        """Извлекает город из текста."""
        if pd.isna(text):
            return 'unknown'

        parts = str(text).split(',')
        return parts[0].strip() if parts else 'unknown'

    def _extract_relocation_willingness(self, text: str) -> int:
        """Определяет готовность к переезду."""
        if pd.isna(text):
            return 0

        text_lower = str(text).lower()
        if 'не готов к переезду' in text_lower:
            return 0
        elif 'готов к переезду' in text_lower:
            return 1
        return 0

    def _extract_business_trips_willingness(self, text: str) -> int:
        """Определяет готовность к командировкам."""
        if pd.isna(text):
            return 0

        text_lower = str(text).lower()
        if 'не готов к командировкам' in text_lower:
            return 0
        elif 'готов к командировкам' in text_lower:
            return 1
        return 0

    def _extract_experience(self, text: str) -> float:
        """Извлекает опыт работы в месяцах."""
        if pd.isna(text):
            return 0.0

        # Ищем годы и месяцы
        years_match = re.search(r'(\d+)\s*лет', str(text))
        months_match = re.search(r'(\d+)\s*месяц', str(text))

        years = int(years_match.group(1)) if years_match else 0
        months = int(months_match.group(1)) if months_match else 0

        return years * 12 + months

    def _extract_education_level(self, text: str) -> str:
        """Определяет уровень образования."""
        if pd.isna(text):
            return 'unknown'

        text_lower = str(text).lower()
        if 'высшее' in text_lower:
            return 'higher'
        elif 'среднее' in text_lower:
            return 'secondary'
        elif 'неполное' in text_lower:
            return 'incomplete'
        return 'other'

    def _extract_education_year(self, text: str) -> float:
        """Извлекает год окончания образования."""
        if pd.isna(text):
            return np.nan

        # Ищем 4-значные годы
        match = re.search(r'(19|20)\d{2}', str(text))
        if match:
            try:
                return float(match.group())
            except:
                pass

        return np.nan

    def _extract_days_since_update(self, text: str) -> float:
        """Вычисляет количество дней с обновления резюме."""
        if pd.isna(text):
            return np.nan

        try:
            # Пробуем разные форматы дат
            date_formats = ['%d.%m.%Y %H:%M', '%Y-%m-%d %H:%M:%S', '%d/%m/%Y']

            for fmt in date_formats:
                try:
                    date_obj = datetime.strptime(str(text).strip(), fmt)
                    days_since = (datetime.now() - date_obj).days
                    return float(days_since)
                except ValueError:
                    continue
        except:
            pass

        return np.nan