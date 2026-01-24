"""
Базовый класс для всех обработчиков в цепочке ответственности.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseHandler(ABC):
    """Абстрактный базовый класс обработчика."""

    def __init__(self, name: str = None):
        self.name = name or self.__class__.__name__
        self._next_handler: Optional['BaseHandler'] = None

    def set_next(self, handler: 'BaseHandler') -> 'BaseHandler':
        """
        Устанавливает следующий обработчик в цепочке.

        Args:
            handler: Следующий обработчик

        Returns:
            Следующий обработчик для fluent interface
        """
        self._next_handler = handler
        return handler

    def handle(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Обрабатывает контекст и передает следующему обработчику.

        Args:
            context: Контекст выполнения с данными

        Returns:
            Обновленный контекст
        """
        self._log_start()
        try:
            context = self._process(context)
            self._log_success()
        except Exception as e:
            self._log_error(e)
            raise

        if self._next_handler:
            return self._next_handler.handle(context)

        return context

    @abstractmethod
    def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Основная логика обработки. Должен быть реализован в подклассах.

        Args:
            context: Контекст выполнения

        Returns:
            Обновленный контекст
        """
        pass

    def _log_start(self) -> None:
        """Логирует начало обработки."""
        print(f"  [{self.name}] Начало обработки...")

    def _log_success(self) -> None:
        """Логирует успешное завершение обработки."""
        print(f"    [{self.name}] Обработка завершена")

    def _log_error(self, error: Exception) -> None:
        """Логирует ошибку обработки."""
        print(f"    [{self.name}] Ошибка: {error}")