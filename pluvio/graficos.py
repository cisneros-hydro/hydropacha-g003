"""Gráficos de la guía. Cada función devuelve los ejes para que puedas ajustarlos o guardarlos."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from . import calidad, homogeneidad, lectura, relleno, uso

AZUL, VERDE, ROJO, GRIS, CLARO = "#102B3A", "#167C80", "#B5452B", "#A7B3B0", "#AAD3D6"
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"]


def estilo() -> None:
    """Aplica el estilo de HydroPacha a los gráficos de la sesión."""
    plt.rcParams.update({"figure.figsize": (9, 3.8), "figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": AZUL, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 11,
                         "axes.axisbelow": True, "grid.color": "#E3E7E5", "legend.frameon": False, "figure.constrained_layout.use": True})


def ciclo_anual(df, p=0.75, ax=None):
    """Ficha 6.1."""
    ax = ax or plt.subplots()[1]
    t = uso.persistencia_mensual(df, p)
    ax.bar(MESES, t["media"], color=CLARO, label="media")
    ax.hlines(t.iloc[:, 1], np.arange(12) - .4, np.arange(12) + .4, color=ROJO, lw=2.5, label=f"persistencia {100*p:.0f} %")
    ax.set(ylabel="mm/mes", title="Ciclo anual"); ax.grid(axis="y"); ax.legend()
    return ax


def mapa_faltantes(df, ax=None):
    """Ficha 3.2. Rojo: mes no observado."""
    ax = ax or plt.subplots(figsize=(9, 2.8))[1]
    m = lectura.matriz(df, solo_observados=True)
    ax.pcolormesh(np.arange(m.index[0], m.index[-1] + 2) - .5, np.arange(13) - .5, m.isna().T, cmap=ListedColormap([VERDE, ROJO]), vmin=0, vmax=1, edgecolors="white", lw=.6)
    ax.set_yticks(range(12), MESES, fontsize=8); ax.invert_yaxis()
    i = calidad.inventario(df)
    ax.set_title(f"Meses no observados (rojo): {i['no_observados']} de {i['meses']} ({i['porcentaje']:.1f} %)")
    return ax


def atipicos(serie, nombre="", ax=None):
    """Ficha 2.3."""
    ax = ax or plt.subplots(figsize=(9, 2.6))[1]
    a = calidad.atipicos(serie)
    y = np.random.default_rng(0).uniform(-.12, .12, len(a))
    ax.scatter(a["valor"], y, c=np.where(a["criterios"] > 0, ROJO, VERDE), s=26)
    for (anio, f), yy in zip(a.iterrows(), y):
        if f["criterios"] > 0:
            ax.annotate(f"{anio}: {f['valor']:.0f}", (f["valor"], yy), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=ROJO)
    for k, ls in (("limite_q3", "--"), ("limite_p50", ":")):
        ax.axvline(a.attrs[k], color=AZUL, ls=ls, lw=1.2, label={"limite_q3": "Q3 + 3 RIC", "limite_p50": "P50 + 4 RIC"}[k])
    ax.set(yticks=[], ylim=(-.3, .3), xlabel="mm", title=f"Valores atípicos {nombre}".strip()); ax.spines["left"].set_visible(False); ax.legend(loc="upper right")
    return ax


def regresion(pares, ax=None):
    """Fichas 3.3 y 4.2."""
    ax = ax or plt.subplots(figsize=(5.5, 4.2))[1]
    g = relleno.Regresion(pares["x"], pares["y"]); u = np.array([0, g.x_max])
    ax.scatter(pares["x"], pares["y"], s=16, color=VERDE); ax.plot(u, g.estimar(u), color=ROJO, lw=2)
    ax.set(xlabel="Vecina (mm/mes)", ylabel="Estación (mm/mes)", title=f"y = {g.a:.1f} + {g.b:.2f}·x · r = {g.r:.2f} · n = {len(pares)}"); ax.grid()
    return ax


def validacion(tabla, ax=None):
    """Ficha 4.5."""
    ax = ax or plt.subplots(figsize=(8, 2.6))[1]
    b = ax.barh(tabla.index, tabla["RMSE"], color=[VERDE if v == tabla["RMSE"].min() else GRIS for v in tabla["RMSE"]])
    ax.bar_label(b, fmt="%.1f", padding=4); ax.invert_yaxis(); ax.set(xlabel="RMSE (mm/mes)", title="Error al estimar meses ocultados")
    return ax


def doble_masa(estacion, patron, ultimo_anio, ax=None):
    """Ficha 5.1."""
    ax = ax or plt.subplots(figsize=(5.5, 4.2))[1]
    d = pd.concat({"e": estacion, "p": patron}, axis=1).dropna().cumsum()
    ax.plot(d["p"], d["e"], "o-", color=VERDE, ms=5)
    f = d.loc[ultimo_anio]; m = f["e"] / f["p"]; ax.plot([0, d["p"].iloc[-1]], [0, m * d["p"].iloc[-1]], "--", color=ROJO, lw=1.3, label=f"pendiente hasta {ultimo_anio}: {m:.2f}")
    for a in (d.index[0], ultimo_anio, d.index[-1]):
        ax.annotate(a, d.loc[a, ["p", "e"]], xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=9)
    ax.set(xlabel="Patrón acumulado (mm)", ylabel="Estación acumulada (mm)", title="Doble masa"); ax.grid(); ax.legend(loc="lower right")
    return ax


def pruebas(serie, alfa=0.05):
    """Ficha 5.3. Serie anual y recorrido de tres pruebas."""
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
    ax[0].plot(serie.index, serie, "o-", ms=3, color=AZUL, lw=1); ax[0].axhline(serie.mean(), color=GRIS); ax[0].set_title("Serie anual (mm)")
    for e, f, c in zip(ax[1:], (homogeneidad.snht, homogeneidad.buishand, homogeneidad.pettitt), (VERDE, "#2F5F98", "#7A5C99")):
        r = f(serie, alfa); y = r.curva if r.prueba == "SNHT" else np.abs(r.curva); e.plot(serie.index[: len(y)], y, color=c)
        if r.prueba != "Buishand":
            e.axhline(r.critico, color=ROJO, ls="--", lw=1.2)
        e.set_ylim(0); e.set_title({"SNHT": "SNHT: T", "Buishand": "Buishand: |S*|", "Pettitt": "Pettitt: |P|"}[r.prueba] + f" · {r.anio}")
    return ax


def spi(anual, ax=None):
    """Ficha 6.2."""
    ax = ax or plt.subplots()[1]
    s = uso.spi_anual(anual)
    ax.bar(s.index, s, color=np.select([s <= -1.5, s <= -1, s < 1], [ROJO, "#C99A2E", GRIS], "#2F5F98"))
    ax.axhline(0, color=AZUL, lw=1); ax.set(ylabel="SPI", title="SPI anual (enero a diciembre)"); ax.grid(axis="y")
    return ax
