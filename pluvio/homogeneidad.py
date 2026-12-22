"""Unidad 5 · Consistencia y homogeneidad (fichas 5.1 a 5.4 y 5.6)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# Valores críticos: Campos-Aranda (2020), tabla 1. SNHT: Khaliq y Ouarda (2007), citados allí.
# Columnas: Von Neumann, Pettitt, R/√n (Buishand), SNHT.
CRITICOS = {
    0.05: {20: (1.30, 64.8, 1.43, 7.09), 30: (1.42, 118.0, 1.50, 7.75), 40: (1.49, 181.0, 1.53, 8.15),
           50: (1.54, 252.3, 1.55, 8.43), 70: (1.61, 416.8, 1.59, 8.81), 100: (1.67, 710.1, 1.62, 9.17)},
    0.01: {20: (1.04, 80.3, 1.60, 9.56), 30: (1.20, 146.3, 1.70, 10.45), 40: (1.29, 224.4, 1.74, 11.01),
           50: (1.36, 312.8, 1.78, 11.38), 70: (1.45, 516.7, 1.81, 11.89), 100: (1.54, 880.5, 1.86, 12.32)},
}
_COL = {"Von Neumann": 0, "Pettitt": 1, "Buishand": 2, "SNHT": 3}


def critico(prueba: str, n: int, alfa: float = 0.05) -> float:
    """Ficha 5.4. Valor crítico interpolado entre n = 20 y n = 100."""
    if not 20 <= n <= 100:
        raise ValueError("La tabla cubre de 20 a 100 años.")
    t = CRITICOS[alfa]
    return float(np.interp(n, sorted(t), [t[k][_COL[prueba]] for k in sorted(t)]))


def _limpia(serie: pd.Series) -> pd.Series:
    s = pd.Series(serie).astype(float)
    if s.isna().any():
        raise ValueError("La serie tiene años sin dato. Complétala o usa un tramo continuo.")
    return s


def doble_masa(estacion: pd.Series, patron: pd.Series, ultimo_anio: int) -> dict:
    """Ficha 5.1. Pendientes antes y después de ``ultimo_anio``, y factor hacia el tramo reciente."""
    d = pd.concat({"e": estacion, "p": patron}, axis=1).dropna()
    m = [float(g["e"].sum() / g["p"].sum()) for g in (d[d.index <= ultimo_anio], d[d.index > ultimo_anio])]
    return {"pendiente_1": m[0], "pendiente_2": m[1], "factor": m[1] / m[0],
            "tramo_corto": int(min((d.index <= ultimo_anio).sum(), (d.index > ultimo_anio).sum()))}


def prueba_t_f(serie: pd.Series, ultimo_anio: int, alfa: float = 0.05) -> dict:
    """Ficha 5.2. Compara media (t) y desviación (F) antes y después de un año conocido.

    Solo es válida si el año viene de los metadatos. Si se elige mirando la serie,
    los falsos positivos se multiplican: usa resumen().
    """
    s = _limpia(serie)
    a, b = s[s.index <= ultimo_anio], s[s.index > ultimo_anio]
    n1, n2, s1, s2 = len(a), len(b), a.std(), b.std()
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    t = abs(a.mean() - b.mean()) / (sp * np.sqrt(1 / n1 + 1 / n2))
    gl = (n1 - 1, n2 - 1) if s1 >= s2 else (n2 - 1, n1 - 1)
    f = max(s1, s2) ** 2 / min(s1, s2) ** 2
    tc, fc = stats.t.ppf(1 - alfa / 2, n1 + n2 - 2), stats.f.ppf(1 - alfa, *gl)
    return {"media_1": a.mean(), "media_2": b.mean(), "s_1": s1, "s_2": s2, "Sp": sp, "t": t, "t_critico": tc,
            "salto_media": bool(t > tc), "F": f, "F_critico": fc, "cambio_desviacion": bool(f > fc)}


@dataclass
class Resultado:
    prueba: str
    estadistico: float
    critico: float
    rechaza: bool
    anio: int | None
    curva: np.ndarray | None = None


def snht(serie, alfa=0.05) -> Resultado:
    """Ficha 5.3. T_k = k·z̄₁² + (n−k)·z̄₂². Sensible a cambios cerca de los extremos."""
    s = _limpia(serie)
    n, k = len(s), np.arange(1, len(s))
    z = np.cumsum((s - s.mean()) / s.std()).to_numpy()[:-1]
    t = z**2 / k + z**2 / (n - k)
    c = critico("SNHT", n, alfa)
    return Resultado("SNHT", t.max(), c, bool(t.max() > c), int(s.index[t.argmax()]), t)


def buishand(serie, alfa=0.05) -> Resultado:
    """Ficha 5.3. Rango R/√n de las sumas parciales."""
    s = _limpia(serie)
    n = len(s)
    acum = np.concatenate([[0], np.cumsum(s - s.mean())])
    r = (acum.max() - acum.min()) / (s.std() * np.sqrt(n))
    c = critico("Buishand", n, alfa)
    return Resultado("Buishand", r, c, bool(r > c), int(s.index[np.abs(acum[1:]).argmax()]), acum[1:])


def pettitt(serie, alfa=0.05) -> Resultado:
    """Ficha 5.3. P_k = 2·Σr_i − k·(n+1), con r_i = RANGO del año i.

    Cuidado: ``numpy.argsort`` devuelve posiciones, no rangos. Aquí se usa ``rankdata``,
    que además promedia los empates (ficha 5.4).
    """
    s = _limpia(serie)
    n = len(s)
    p = 2 * np.cumsum(stats.rankdata(s)) - np.arange(1, n + 1) * (n + 1)
    c = critico("Pettitt", n, alfa)
    m = np.abs(p)
    return Resultado("Pettitt", m.max(), c, bool(m.max() > c), int(s.index[m.argmax()]), p)


def von_neumann(serie, alfa=0.05) -> Resultado:
    """Ficha 5.3. Razón de Von Neumann. Se rechaza si es MENOR que el crítico; no da el año."""
    s = _limpia(serie)
    v = float((np.diff(s) ** 2).sum() / ((s - s.mean()) ** 2).sum())
    c = critico("Von Neumann", len(s), alfa)
    return Resultado("Von Neumann", v, c, bool(v < c), None)


def resumen(serie, alfa=0.05) -> tuple[pd.DataFrame, str]:
    """Ficha 5.4. Aplica las cuatro pruebas y clasifica: útil (0-1), dudosa (2), sospechosa (3-4)."""
    r = [f(serie, alfa) for f in (snht, buishand, pettitt, von_neumann)]
    tabla = pd.DataFrame([{k: getattr(x, k) for k in ("prueba", "estadistico", "critico", "rechaza", "anio")} for x in r])
    tabla["anio"] = tabla["anio"].astype("Int64")
    k = int(tabla["rechaza"].sum())
    return tabla.set_index("prueba"), "útil" if k <= 1 else "dudosa" if k == 2 else "sospechosa"


def corregir(serie: pd.Series, ultimo_anio: int, con_desviacion: bool = False) -> pd.Series:
    """Ficha 5.6. Lleva el tramo antiguo al nivel del reciente. Úsala solo con una causa documentada."""
    s = _limpia(serie).copy()
    a = s.index <= ultimo_anio
    if con_desviacion:
        s[a] = ((s[a] - s[a].mean()) / s[a].std() * s[~a].std() + s[~a].mean()).clip(lower=0)
    else:
        s[a] = s[a] * s[~a].mean() / s[a].mean()
    return s


def falsos_positivos_t(n: int = 47, repeticiones: int = 4000, margen: int = 5, semilla: int = 1) -> float:
    """Ficha 5.2. Fracción de series SIN salto en que la prueba t lo «detecta» si el año se elige mirando."""
    rng = np.random.default_rng(semilla)
    c = 0
    for _ in range(repeticiones):
        x = pd.Series(rng.standard_normal(n))
        z = np.cumsum((x - x.mean()) / x.std()).to_numpy()[:-1]
        k = np.arange(1, n)
        t = (z**2 / k + z**2 / (n - k))[margen - 1:-margen]
        corte = t.argmax() + margen
        c += stats.ttest_ind(x[:corte], x[corte:]).pvalue < 0.05
    return c / repeticiones
