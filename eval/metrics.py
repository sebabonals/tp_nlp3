"""Métricas de evaluación sin dependencias externas.

IR (P@k, R@k, nDCG@k, MRR) siguen la definición de Teoria1/Codigo/RAG/raglib/metrics.py.
BLEU y ROUGE-L se implementan acá para no depender de nltk/rouge-score.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np


def precision_at_k(pred: Sequence[str], rel: set[str], k: int) -> float:
    return 0.0 if k == 0 else sum(d in rel for d in pred[:k]) / k


def recall_at_k(pred: Sequence[str], rel: set[str], k: int) -> float:
    return 0.0 if not rel else sum(d in rel for d in pred[:k]) / len(rel)


def ndcg_at_k(pred: Sequence[str], rel: set[str], k: int) -> float:
    dcg = sum((1.0 if d in rel else 0.0) / math.log2(i + 2) for i, d in enumerate(pred[:k]))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return 0.0 if idcg == 0 else dcg / idcg


def mrr(pred: Sequence[str], rel: set[str]) -> float:
    for i, d in enumerate(pred, 1):
        if d in rel:
            return 1.0 / i
    return 0.0


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(candidate: list[str], reference: list[str], max_n: int = 4) -> float:
    """BLEU de oración con suavizado add-one (Lin & Och, 2004)."""
    if not candidate:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        cand, ref = _ngrams(candidate, n), _ngrams(reference, n)
        overlap = sum(min(c, ref[g]) for g, c in cand.items())
        total = max(sum(cand.values()), 0)
        log_p += math.log((overlap + 1) / (total + 1))
    bp = 1.0 if len(candidate) > len(reference) else math.exp(1 - len(reference) / len(candidate))
    return bp * math.exp(log_p / max_n)


def rouge_l(candidate: list[str], reference: list[str]) -> float:
    """ROUGE-L F1 basado en la subsecuencia común más larga."""
    if not candidate or not reference:
        return 0.0
    m, n = len(candidate), len(reference)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            dp[i + 1][j + 1] = dp[i][j] + 1 if candidate[i] == reference[j] else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    p, r = lcs / m, lcs / n
    return 2 * p * r / (p + r)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0
