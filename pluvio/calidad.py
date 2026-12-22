"""Unidad 2 · Control de calidad, y ficha 3.2 · Inventario de faltantes."""
from __future__ import annotations

import numpy as np
import pandas as pd


def atipicos(serie: pd.Series, k_ric: float = 3.0, k_med: float = 4.0, z_lim: float = 3.5) -> pd.DataFrame:
    """Ficha 2.3. Marca valores altos con tres criterios. No borra nada.

    Límites: Q3 + k_ric·RIC, mediana + k_med·RIC y puntaje z robusto (MAD).
    """
    x = serie.dropna().astype(float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    ric, mad = q3 - q1, np.median(np.abs(x - med))
    z = (x - med) / (1.4826 * mad) if mad > 0 else x * np.nan
    out = pd.DataFrame({"valor": x, "z": z, "sobre_q3": x > q3 + k_ric * ric,
                        "sobre_p50": x > med + k_med * ric, "sobre_z": z > z_lim})
    out["criterios"] = out[["sobre_q3", "sobre_p50", "sobre_z"]].sum(axis=1)
    out.attrs = {"Q1": q1, "mediana": med, "Q3": q3, "limite_q3": q3 + k_ric * ric, "limite_p50": med + k_med * ric}
    return out


def dias_por_semana(diaria: pd.Series, umbral: float = 1.0) -> pd.Series:
    """Ficha 2.2. Fracción de días con lluvia por día de la semana (índice de fechas).

    La lluvia no conoce el calendario: un domingo muy distinto delata un problema de lectura.
    """
    d = diaria.dropna()
    nombres = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
    r = (d >= umbral).groupby(d.index.dayofweek).mean().reindex(range(7))
    r.index = nombres
    return r


def rachas_iguales(diaria: pd.Series, minimo: int = 3) -> pd.DataFrame:
    """Ficha 2.1. Rachas de un mismo valor distinto de cero, señal de un registro copiado."""
    d = diaria.dropna()
    grupo = (d != d.shift()).cumsum()
    r = pd.DataFrame([{"inicio": g.index[0], "dias": len(g), "valor": g.iloc[0]} for _, g in d.groupby(grupo)])
    return r[(r["dias"] >= minimo) & (r["valor"] > 0)].reset_index(drop=True)


def inventario(df: pd.DataFrame) -> dict:
    """Ficha 3.2. Resumen de meses observados y no observados."""
    anios = int(df["anio"].max() - df["anio"].min() + 1)
    obs = df[(df["bandera"] == "O") & df["pp_mm"].notna()]
    por_anio = obs.groupby("anio").size().reindex(range(df["anio"].min(), df["anio"].max() + 1), fill_value=0)
    return {"meses": anios * 12, "observados": len(obs), "no_observados": anios * 12 - len(obs),
            "porcentaje": 100 * (1 - len(obs) / (anios * 12)), "anios_completos": int((por_anio == 12).sum()),
            "anios_vacios": [int(a) for a in por_anio.index[por_anio == 0]]}
