"""Unidad 1 · Conocer los datos, y ficha 3.1 · ¿Se puede sumar el mes?"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATOS = Path(__file__).resolve().parent.parent / "datos"


def leer_mensual(archivo) -> pd.DataFrame:
    """Lee un CSV con las columnas anio, mes, pp_mm y bandera (O, S, F, E, C, T).

    ``archivo`` puede ser una ruta o el nombre de un ejemplo: "la_quinua" o "huanta".
    """
    ejemplo = DATOS / f"{archivo}_mensual.csv"
    df = pd.read_csv(ejemplo if ejemplo.exists() else archivo)
    faltan = {"anio", "mes", "pp_mm", "bandera"} - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan columnas: {sorted(faltan)}")
    if df.duplicated(["anio", "mes"]).any():
        raise ValueError("Hay meses repetidos: corrige el archivo antes de seguir.")
    if (df["pp_mm"] < 0).any():
        raise ValueError("Hay valores negativos: usa traducir_codigos() primero.")
    return df.sort_values(["anio", "mes"]).reset_index(drop=True)


def matriz(df: pd.DataFrame, solo_observados: bool = False) -> pd.DataFrame:
    """Tabla de años (filas) por meses (columnas). Los meses sin dato quedan como NaN."""
    d = df[df["bandera"] == "O"] if solo_observados else df
    anios = range(int(df["anio"].min()), int(df["anio"].max()) + 1)
    return d.pivot(index="anio", columns="mes", values="pp_mm").reindex(index=anios, columns=range(1, 13))


def totales_anuales(df: pd.DataFrame, solo_observados: bool = False) -> pd.Series:
    """Suma anual. Un año sin sus doce meses queda como NaN: nunca se suma incompleto."""
    return matriz(df, solo_observados).sum(axis=1, min_count=12).rename("pp_anual")


def traducir_codigos(valores) -> pd.DataFrame:
    """Ficha 1.4. Convierte S/D, -99.9 y T en valor y bandera."""
    filas = []
    for v in valores:
        texto = str(v).strip().upper()
        if texto == "T":
            filas.append((0.0, "T"))
            continue
        try:
            x = float(texto.replace(",", "."))
        except ValueError:
            x = np.nan
        if np.isnan(x) or x <= -99:
            filas.append((np.nan, "F"))
        elif x < 0:
            filas.append((np.nan, "S"))
        else:
            filas.append((x, "O"))
    return pd.DataFrame(filas, columns=["pp_mm", "bandera"])


def anio_hidrologico(fechas, mes_inicio: int = 9) -> pd.Series:
    """Ficha 1.4. Año hidrológico, por defecto de setiembre a agosto: "2004-2005"."""
    f = pd.to_datetime(pd.Series(fechas)).reset_index(drop=True)
    ini = f.dt.year - (f.dt.month < mes_inicio).astype(int)
    return ini.astype(str) + "-" + (ini + 1).astype(str)


def total_mensual(diarios, acumulado_documentado: bool = False) -> float:
    """Ficha 3.1. Regla de la OMM para precipitación.

    ``diarios`` debe traer un elemento por cada día del mes, con NaN donde falte.
    Devuelve NaN si falta algún día, salvo que esté en un acumulado documentado.
    """
    x = np.asarray(diarios, float)
    if not 28 <= len(x) <= 31:
        raise ValueError("Entrega un valor por cada día del mes (28 a 31); usa NaN si falta.")
    if np.isnan(x).any() and not acumulado_documentado:
        return np.nan
    return float(np.nansum(x))
