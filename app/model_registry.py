from typing import Callable, Protocol

'''
Не обязательный кусок, но в рамках изучения fluent python
хотелось где-нибудь реализовать Protocol+register паттерн для закрепления
'''


class SklearnModel(Protocol):
    def predict(self, X): ...
    def predict_proba(self, X): ...


class ModelRegistry:
    _registry: dict[str, Callable[[],SklearnModel]] = {}

    @classmethod
    def register(cls, version: str):
        def decorator(pipeline_builder: Callable[[], SklearnModel]):
            cls._registry[version] = pipeline_builder
            return pipeline_builder
        return decorator

    @classmethod
    def get(cls, version: str) -> SklearnModel:
        if version not in cls._registry:
            raise KeyError(f"версия {version!r} не зарегистрирована. доступны: {cls.available()}")
        return cls._registry[version]()

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry.keys())
