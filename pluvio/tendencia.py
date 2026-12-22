"""Ficha 5.5 · Tendencia: Mann-Kendall y Sen."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mann_kendall(serie: pd.Series, alfa: float = 0.05) -> dict:
    """Prueba de Mann-Kendall (con corrección por empates) y pendiente de Sen por año.

    No corrige la autocorrelación: si ``memoria`` es True, usa la versión modificada
    de Hamed y Rao (1998) o la de Yue y Wang (2004).
    """
    s = pd.Series(serie).dropna().astype(float)
    x, t, n = s.to_numpy(), s.index.to_numpy(float), len(s)
    i, j = np.triu_indices(n, 1)
    S = np.sign(x[j] - x[i]).sum()
    emp = np.unique(x, return_counts=True)[1]
    var = (n * (n - 1) * (2 * n + 5) - (emp * (emp - 1) * (2 * emp + 5)).sum()) / 18
    z = (S - np.sign(S)) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    r1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    return {"S": int(S), "Z": float(z), "p": float(p), "sen": float(np.median((x[j] - x[i]) / (t[j] - t[i]))),
            "tendencia": bool(p < alfa), "r1": float(r1), "memoria": bool(abs(r1) > 1.96 / np.sqrt(n))}
