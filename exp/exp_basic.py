from __future__ import annotations

from abc import ABC, abstractmethod


class Exp_Basic(ABC):
    """Base experiment class.

    Responsibilities:
    - Build model (self._build_model)
    - Provide data interface (self._get_data)
    - Define train/test/predict entrypoints
    """

    def __init__(self, args):
        self.args = args
        self.model = self._build_model()

    @abstractmethod
    def _build_model(self):
        raise NotImplementedError

    @abstractmethod
    def _get_data(self, flag: str):
        raise NotImplementedError

    @abstractmethod
    def train(self):
        raise NotImplementedError

    @abstractmethod
    def test(self):
        raise NotImplementedError

    @abstractmethod
    def predict(self):
        raise NotImplementedError

