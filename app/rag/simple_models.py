"""Modelos livianos y deterministas que reemplazan a sentence-transformers y al cross-encoder.

Se usan en los tests y en la evaluación offline (sin descargar modelos). No son
equivalentes en calidad: sirven para probar el pipeline, no para medir su techo.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from app.rag.documents import tokenize


class HashEmbedder:
    """Bolsa de palabras con hashing a `dim` dimensiones."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return out


class LexicalOverlapReranker:
    """Puntaje = cantidad de términos de la consulta presentes en el fragmento."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(t)))) for t in texts]
