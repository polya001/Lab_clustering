import numpy as np

def normalized_to_rubles(y_norm: np.ndarray,
                         min_salary_rub: float = 15000,
                         max_salary_rub: float = 300000) -> np.ndarray:
    """
    Преобразует нормализованные предсказания (0-1) в рубли.
    Предполагается, что в пайплайне использовалось:
        log_salary = np.log1p(real_salary)
        y_norm = (log_salary - log_min) / (log_max - log_min)

    Args:
        y_norm: массив нормализованных значений
        min_salary_rub: минимальная разумная зарплата (руб)
        max_salary_rub: максимальная разумная зарплата (руб)

    Returns:
        Массив зарплат в рублях
    """
    log_min = np.log1p(min_salary_rub)
    log_max = np.log1p(max_salary_rub)
    log_range = log_max - log_min

    log_salary = y_norm * log_range + log_min
    salaries = np.expm1(log_salary)
    return np.clip(salaries, min_salary_rub, max_salary_rub)