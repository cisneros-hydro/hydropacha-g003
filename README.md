# HydroPacha G003 · Procesamiento de datos pluviométricos

Código de Python de la guía G003. Lleva una serie mensual de lluvia desde el archivo descargado hasta su informe de calidad: control, relleno, homogeneidad, tendencia, persistencia y SPI.

Usa una estación real, **La Quinua** (Ayacucho, Perú; 1964–2010), con **Huanta** como vecina.

## Empieza aquí

**Sin instalar nada:** abre un cuaderno en Google Colab.

| Unidad | Cuaderno | Qué harás |
|---|---|---|
| 1 | [Conocer los datos](cuadernos/01_conocer_los_datos.ipynb) | Leer la serie, traducir códigos, ordenar por año hidrológico |
| 2 | [Control de calidad](cuadernos/02_control_de_calidad.ipynb) | Marcar atípicos y descubrir un error de lectura |
| 3 | [Completitud y vecinas](cuadernos/03_completitud_y_vecinas.ipynb) | Contar faltantes y evaluar una vecina |
| 4 | [Completar datos](cuadernos/04_completar_datos.ipynb) | Comparar cuatro métodos ocultando datos conocidos |
| 5 | [Consistencia y homogeneidad](cuadernos/05_consistencia_y_homogeneidad.ipynb) | Doble masa, t y F, y cuatro pruebas de homogeneidad |
| 6 | [Usar y entregar](cuadernos/06_usar_y_entregar.ipynb) | Persistencia al 75 %, SPI y cuadro de calidad |

Cada cuaderno tiene arriba un botón «Open in Colab» y termina con un reto.

**En tu computadora** (Python 3.10 o posterior):

```bash
git clone https://github.com/cisneros-hydro/hydropacha-g003.git
cd hydropacha-g003
pip install -r requirements.txt jupyter
jupyter notebook cuadernos
```

## Con tu estación

Prepara un CSV con cuatro columnas:

```csv
anio,mes,pp_mm,bandera
1990,1,142.5,O
1990,2,,F
```

Banderas: `O` observado, `S` sospechoso, `F` faltante, `E` estimado, `C` corregido, `T` traza.

```python
from pluvio import lectura, uso

mia = lectura.leer_mensual("mi_estacion.csv")
print(uso.informe(mia))
```

`uso.informe` necesita entre 20 y 100 años seguidos con sus doce meses. Si faltan datos, complétalos antes con el cuaderno 4.

## Qué hay en cada carpeta

- `pluvio/`: las funciones, un módulo por tema. Cada una indica su ficha en la guía.
- `cuadernos/`: seis cuadernos ya ejecutados, uno por unidad.
- `datos/`: las dos series y su [procedencia](datos/README.md).
- `pruebas/`: comprueban que el código reproduce las cifras impresas en la guía. Se ejecutan con `pip install pytest` y `pytest`.

## Límites

- La prueba t solo vale si el año del cambio viene de los metadatos. Elegido mirando la serie, da falsos saltos en cerca de un tercio de los casos.
- Los valores críticos cubren de 20 a 100 años.
- El vector regional es una versión simplificada, no el método de Hiez ni el de Brunet-Moret.
- Mann-Kendall no corrige la autocorrelación; la función avisa cuando la hay.
- Es material de aprendizaje. Para un expediente, usa datos de la fuente oficial y justifica cada método.

## Fuentes de los métodos

Alexandersson (1986, SNHT); Buishand (1982); Pettitt (1979); Wijngaard et al. (2003); Campos-Aranda (2020, valores críticos, [doi:10.24850/j-tyca-2020-03-04](https://doi.org/10.24850/j-tyca-2020-03-04)); Gupta et al. (2009, KGE); Paulhus y Kohler (1952, razón normal). Las referencias completas están en la guía.

## Cómo citar

Cisneros Aguirre, Y. (2027). *Procesamiento de datos pluviométricos: código de la guía G003* (versión 1.0.0) [Software]. HydroPacha.

## Licencia

El código y los cuadernos tienen [licencia MIT](LICENSE): puedes usarlos y modificarlos si conservas el aviso de autoría. La licencia no cubre los datos de `datos/`, que pertenecen a sus fuentes, ni la guía en PDF, que tiene todos los derechos reservados.
