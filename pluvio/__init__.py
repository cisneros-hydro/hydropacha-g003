"""pluvio: código de la guía HydroPacha G003, Procesamiento de datos pluviométricos.

Cada módulo corresponde a una unidad de la guía y cada función indica su ficha.
"""
from . import calidad, graficos, homogeneidad, lectura, relleno, tendencia, uso

__version__ = "1.0.0"
__all__ = ["lectura", "calidad", "relleno", "homogeneidad", "tendencia", "uso", "graficos"]
