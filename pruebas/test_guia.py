"""Cada prueba reproduce una cifra impresa en la guía G003 (tolerancia: el redondeo publicado)."""
import numpy as np
import pandas as pd
import pytest
from pytest import approx

from pluvio import calidad, homogeneidad as h, lectura as l, relleno as r, tendencia, uso


@pytest.fixture(scope="module")
def lq():
    return l.leer_mensual("la_quinua")


@pytest.fixture(scope="module")
def pares(lq):
    return r.pares_observados(lq, l.leer_mensual("huanta"))


@pytest.fixture(scope="module")
def anual(lq):
    return l.totales_anuales(lq)


def test_1_4_codigos():
    d = l.traducir_codigos([4.2, "T", "S/D", -99.9, -2.4])
    assert list(d.bandera) == ["O", "T", "F", "F", "S"] and d.pp_mm[1] == 0
    assert list(l.anio_hidrologico(["2004-11-15", "1967-03-10"])) == ["2004-2005", "1966-1967"]


def test_2_3_atipicos(lq):
    a = calidad.atipicos(l.matriz(lq)[3])
    assert a.attrs["limite_q3"] == approx(296.4, abs=.1) and a.attrs["limite_p50"] == approx(318.2, abs=.1)
    assert a.z[1967] == approx(8.7, abs=.05) and a.criterios[1967] == 3
    assert list(a.index[a.criterios > 0]) == [1967, 1972, 1973]


def test_2_1_y_2_2_diarios():
    f = pd.date_range("2001-01-01", periods=28)
    d = pd.Series(np.where(f.dayofweek == 6, 0, 5.0), f)
    assert calidad.dias_por_semana(d)["dom"] == 0
    assert (calidad.rachas_iguales(d).dias == 6).all()


def test_3_1_total():
    x = np.ones(31)
    assert l.total_mensual(x) == 31
    x[3] = np.nan
    assert np.isnan(l.total_mensual(x)) and l.total_mensual(x, True) == 30
    with pytest.raises(ValueError):
        l.total_mensual([1, 2, 3])


def test_3_2_inventario(lq):
    i = calidad.inventario(lq)
    assert (i["meses"], i["no_observados"], i["anios_completos"]) == (564, 103, 29)
    assert i["porcentaje"] == approx(18.3, abs=.05) and i["anios_vacios"] == [1984, 1985, 1986, 1987]


def test_4_1_mano():
    assert r.razon_normal(800, [950, 700, 1000], [120, 85, 140]) == approx(103.4, abs=.05)
    assert r.idw([5, 10, 20], [30, 20, 10]) == approx(27.1, abs=.05)


def test_4_2_regresion(pares):
    g = r.Regresion(pares.x, pares.y)
    assert len(pares) == 114 and g.r == approx(.94, abs=.005)
    assert (g.a, g.b) == (approx(10.9, abs=.05), approx(1.32, abs=.005)) and g.estimar(119.8) == approx(169, abs=.5)


def test_4_3_y_4_4():
    an = pd.DataFrame({"A": [1.1, .85, 1.2, .95, 1.05, .85], "B": [1.14, .88, 1.12, .92, 1.1, .84], "C": [1.06, .8, 1.25, .98, 1.02, .89]}) * [720, 540, 910]
    assert 640 * r.vector_regional(an)[2] == approx(762, abs=.5)
    assert r.escalar_sesgo(80, 124, 100) == approx(99.2)
    ref = np.linspace(0, 100, 101)
    assert r.mapeo_cuantiles(50, ref * 1.2, ref) == approx(60)


def test_4_5_validacion(pares):
    m = r.metricas([10, 0, 5, 20], [8, 1, 6, 15])
    assert [round(m[k], 2) for k in ("MAE", "RMSE", "NSE")] == [2.25, 2.78, .86] and m["PBIAS"] == approx(-14.3, abs=.05)
    v = r.validar(pares)
    assert list(v.RMSE.round(1)) == [29.9, 23.4, 23.4, 20.6] and list(v.NSE.round(2)) == [.73, .83, .83, .87]


def test_completar(lq):
    c = r.completar(lq, l.leer_mensual("huanta")).set_index(["anio", "mes"])
    assert c.loc[(2005, 3), "bandera"] == "E" and c.loc[(2005, 3), "pp_mm"] == approx(169, abs=.5)
    assert c.loc[(1985, 1), "bandera"] == "F"
    o = lq.bandera == "O"
    assert (c.reset_index().pp_mm[o].to_numpy() == lq.pp_mm[o].to_numpy()).all()


def test_5_1_doble_masa(anual):
    d = h.doble_masa(anual.loc[2000:2009], l.totales_anuales(l.leer_mensual("huanta")), 2005)
    assert (round(d["pendiente_1"], 2), round(d["pendiente_2"], 2), d["tramo_corto"]) == (1.48, 1.80, 4)


def test_5_2_t_f(anual):
    d = h.prueba_t_f(anual, 1974)
    assert (round(d["t"], 2), round(d["t_critico"], 2), round(d["F"], 1), round(d["F_critico"], 1)) == (3.06, 2.01, 6.3, 2.1)


def test_5_2_trampa():
    assert h.falsos_positivos_t() == approx(.34, abs=.02)


def test_5_3_cuatro_pruebas(anual):
    t, clase = h.resumen(anual)
    # La guía usa los totales anuales publicados; aquí se suman los meses (difieren hasta 0,1 mm).
    assert list(t.estadistico) == approx([7.92, 1.51, 166, 1.56], abs=.01) and clase == "útil" and not t.rechaza.any()
    assert list(t.anio.dropna()) == [1974, 1974, 1982]


def test_5_4_rango_no_es_posicion():
    from scipy.stats import rankdata
    assert list(rankdata([30, 10, 20])) == [3, 1, 2] and list(np.argsort([30, 10, 20]) + 1) == [2, 3, 1]
    x = pd.Series(np.r_[np.linspace(0, 1, 15), np.linspace(10, 11, 15)], index=range(1980, 2010))
    assert h.pettitt(x).anio == 1994 and h.pettitt(x).estadistico == 225 and h.resumen(x)[1] == "sospechosa"


def test_5_5_tendencia(anual):
    m = tendencia.mann_kendall(anual)
    assert (round(m["Z"], 2), round(m["p"], 2), round(m["sen"], 1), m["tendencia"]) == (-.73, .46, -1.2, False)


def test_5_6_corregir(anual):
    for desv in (False, True):
        c = h.corregir(anual, 1974, desv)
        assert c.loc[:1974].mean() == approx(c.loc[1975:].mean()) and (c.loc[1975:] == anual.loc[1975:]).all()


def test_6_1_persistencia(lq, anual):
    p = uso.persistencia_mensual(lq)
    assert p.media[1] == approx(143.9, abs=.05) and p["P75%"][1] == approx(105.5) and uso.persistencia(anual) == approx(670, abs=.5)
    assert p["P75%"].sum() == approx(536, abs=.5)


def test_6_2_indices_spi(anual):
    i = uso.indices_diarios([0, 4.2, .6, 0, 12, 8.4, 0, 0, .2, 3])
    assert (round(i["PRCPTOT"], 1), i["Rx1day"], i["CDD"], round(i["SDII"], 1)) == (27.6, 12, 3, 6.9)
    s = uso.spi_anual(anual)
    assert (round(s[1967], 1), round(s[1991], 1), round(s[1992], 1)) == (3.3, -1.7, -1.5)


def test_6_3_informe(lq):
    i = uso.informe(lq)
    assert i["Homogeneidad"] == "útil (0 de 4)" and "no significativa" in i["Tendencia"]
