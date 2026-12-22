"""Unidad 6 · Usar y entregar."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import calidad, homogeneidad, lectura, tendencia


def persistencia(valores, p: float = 0.75) -> float:
    """Ficha 6.1. Valor igualado o superado con probabilidad p (Weibull, m = p·(n+1))."""
    x = np.sort(np.asarray(pd.Series(valores).dropna(), float))[::-1]
    return float(np.interp(p, np.arange(1, len(x) + 1) / (len(x) + 1), x))


def persistencia_mensual(df: pd.DataFrame, p: float = 0.75) -> pd.DataFrame:
    """Ficha 6.1. Media y persistencia de cada mes. No sumes las persistencias mensuales."""
    m = lectura.matriz(df)
    return pd.DataFrame({"media": m.mean(), f"P{p:.0%}": m.apply(persistencia, p=p)})


def indices_diarios(diaria) -> dict:
    """Ficha 6.2. PRCPTOT, Rx1day, Rx5day, CDD y SDII de un periodo sin días faltantes."""
    x = np.asarray(diaria, float)
    if np.isnan(x).any():
        raise ValueError("Hay días sin dato: una racha rota por un vacío parece más corta.")
    humedo = x >= 1
    racha = maxima = 0
    for h in humedo:
        racha = 0 if h else racha + 1
        maxima = max(maxima, racha)
    return {"PRCPTOT": x[humedo].sum(), "Rx1day": x.max(),
            "Rx5day": np.convolve(x, np.ones(5), "valid").max() if len(x) >= 5 else np.nan,
            "CDD": maxima, "SDII": x[humedo].mean() if humedo.any() else 0.0}


def spi_anual(anual: pd.Series) -> pd.Series:
    """Ficha 6.2. SPI de 12 meses a partir de totales anuales, con gamma (método de Thom)."""
    x = pd.Series(anual).dropna().astype(float)
    if len(x) < 30:
        raise ValueError("El SPI pide al menos 30 años.")
    if (x <= 0).any():
        raise ValueError("Hay años con lluvia cero: se necesita la forma mixta del SPI.")
    A = np.log(x.mean()) - np.log(x).mean()
    alfa = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)
    return pd.Series(stats.norm.ppf(stats.gamma.cdf(x, alfa, scale=x.mean() / alfa)), index=x.index, name="SPI")


def informe(df: pd.DataFrame) -> pd.Series:
    """Ficha 6.3. Cuadro de calidad de una estación, listo para el informe."""
    inv, anual = calidad.inventario(df), lectura.totales_anuales(df)
    tabla, clase = homogeneidad.resumen(anual)
    mk = tendencia.mann_kendall(anual)
    return pd.Series({
        "Periodo": f"{anual.index.min()}–{anual.index.max()}", "Años": len(anual),
        "Meses no observados": f"{inv['no_observados']} ({inv['porcentaje']:.1f} %)",
        "Precipitación media anual (mm)": round(anual.mean(), 1),
        "Precipitación anual al 75 % (mm)": round(persistencia(anual), 1),
        "Homogeneidad": f"{clase} ({int(tabla['rechaza'].sum())} de 4)",
        "Tendencia": f"{mk['sen']:+.2f} mm/año, significativa" if mk["tendencia"] else f"no significativa (p = {mk['p']:.2f})"}, name="Resultado")
