"""Unidad 4 · Completar datos, y ficha 3.3 · Elegir estaciones vecinas."""
from __future__ import annotations

import numpy as np
import pandas as pd


def pares_observados(estacion: pd.DataFrame, vecina: pd.DataFrame) -> pd.DataFrame:
    """Ficha 3.3. Meses observados (bandera O) en ambas estaciones."""
    a, b = (d[d["bandera"] == "O"][["anio", "mes", "pp_mm"]] for d in (estacion, vecina))
    return a.merge(b, on=["anio", "mes"], suffixes=("_est", "_vec")).rename(columns={"pp_mm_est": "y", "pp_mm_vec": "x"})


def razon_normal(n_x: float, n_vecinas, p_vecinas) -> float:
    """Ficha 4.1. Promedio de (Nx/Ni)·Pi, con N = precipitación media anual."""
    n, p = np.asarray(n_vecinas, float), np.asarray(p_vecinas, float)
    ok = ~(np.isnan(n) | np.isnan(p))
    return float(np.mean(n_x / n[ok] * p[ok]))


def idw(distancias, p_vecinas, k: float = 2.0) -> float:
    """Ficha 4.1. Inverso de la distancia. Ignora la altitud y las divisorias."""
    d, p = np.asarray(distancias, float), np.asarray(p_vecinas, float)
    ok = ~np.isnan(p)
    if (d[ok] == 0).any():
        return float(p[ok][d[ok] == 0][0])
    w = d[ok] ** -k
    return float((w * p[ok]).sum() / w.sum())


class Regresion:
    """Ficha 4.2. Recta y = a + b·x; los estimados negativos se llevan a cero."""

    def __init__(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        self.b, self.a = np.polyfit(x, y, 1)
        self.r, self.x_max = np.corrcoef(x, y)[0, 1], x.max()

    def estimar(self, x):
        return np.maximum(0, self.a + self.b * np.asarray(x, float))


def vector_regional(anuales: pd.DataFrame) -> pd.Series:
    """Ficha 4.3. Versión simplificada: promedio de los índices P/media de cada estación.

    No es el método de Hiez ni el de Brunet-Moret, que ponderan las estaciones.
    """
    return (anuales / anuales.mean()).mean(axis=1).rename("vector")


def escalar_sesgo(malla, media_obs: float, media_malla: float):
    """Ficha 4.4. Escalamiento lineal; usa medias del mismo mes y los mismos años."""
    return np.asarray(malla, float) * media_obs / media_malla


def mapeo_cuantiles(malla, obs_ref, malla_ref):
    """Ficha 4.4. Mapeo empírico de cuantiles. Fuera del rango usado para calibrar, toma el extremo."""
    q = np.linspace(0, 1, 101)
    p = np.interp(malla, np.quantile(malla_ref, q), q)
    return np.interp(p, q, np.quantile(obs_ref, q))


def metricas(obs, sim) -> dict:
    """Ficha 4.5. MAE, RMSE, PBIAS (positivo = sobrestima), NSE y KGE."""
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    ok = ~(np.isnan(o) | np.isnan(s))
    o, s = o[ok], s[ok]
    e, r = s - o, np.corrcoef(o, s)[0, 1]
    return {"n": len(o), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e**2).mean()), "PBIAS": 100 * e.sum() / o.sum(),
            "NSE": 1 - (e**2).sum() / ((o - o.mean()) ** 2).sum(),
            "KGE": 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)}


def deteccion(obs, sim, umbral: float = 1.0) -> dict:
    """Ficha 4.5. POD, FAR y CSI para días con lluvia."""
    o, s = np.asarray(obs, float) >= umbral, np.asarray(sim, float) >= umbral
    h, m, f = (o & s).sum(), (o & ~s).sum(), (~o & s).sum()
    div = lambda a, b: a / b if b else np.nan
    return {"POD": div(h, h + m), "FAR": div(f, h + f), "CSI": div(h, h + m + f)}


def validar(pares: pd.DataFrame) -> pd.DataFrame:
    """Ficha 4.5. Oculta un año cada vez, lo estima con los demás y mide el error de cuatro métodos."""
    est = {k: [] for k in ("Media del mes", "Razón normal", "Razón por mes", "Regresión lineal")}
    obs = []
    for anio, prueba in pares.groupby("anio"):
        t = pares[pares["anio"] != anio]
        mes = t.groupby("mes")[["x", "y"]].mean()
        reg = Regresion(t["x"], t["y"])
        obs += list(prueba["y"])
        est["Media del mes"] += list(prueba["mes"].map(mes["y"]))
        est["Razón normal"] += list(prueba["x"] * t["y"].mean() / t["x"].mean())
        est["Razón por mes"] += list(prueba["x"] * prueba["mes"].map(mes["y"] / mes["x"]))
        est["Regresión lineal"] += list(reg.estimar(prueba["x"]))
    return pd.DataFrame({k: metricas(obs, v) for k, v in est.items()}).T


def completar(estacion: pd.DataFrame, vecina: pd.DataFrame) -> pd.DataFrame:
    """Completa por regresión los meses no observados que la vecina sí midió.

    Los valores nuevos llevan bandera E. Los que no se pueden estimar quedan como NaN y F.
    """
    p = pares_observados(estacion, vecina)
    reg = Regresion(p["x"], p["y"])
    x = vecina[vecina["bandera"] == "O"].set_index(["anio", "mes"])["pp_mm"]
    out = estacion.set_index(["anio", "mes"]).copy()
    falta = out["bandera"] != "O"
    nuevo = pd.Series(reg.estimar(x.reindex(out.index)), index=out.index)
    out.loc[falta, "pp_mm"] = nuevo[falta]
    out.loc[falta, "bandera"] = np.where(nuevo[falta].notna(), "E", "F")
    return out.reset_index()
