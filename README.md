# Análisis crítico de la detección de puntos de cambio por intervalos (Zhao et al., 2020)

Análisis crítico de un artículo que usa **estadística bayesiana** en la verificación probabilística de
software. Incluye una reimplementación independiente del método en Python, con la que se reproducen los
resultados publicados y se miden sus límites.

| | |
|---|---|
| **Autor** | Armando Morales Carmona (trabajo individual) |
| **Programa** | Doctorado en Investigación e Inteligencia Artificial, COCID |
| **Materia** | DI103 · Modelos probabilísticos y estadística bayesiana |
| **Proyecto** | Proyecto final: análisis crítico de un artículo científico |
| **Reporte** | [`reports/analisis_critico.pdf`](reports/analisis_critico.pdf) (23 páginas, en español) |
| **Exposición** | [`docs/presentacion/exposicion_icpd.pdf`](docs/presentacion/exposicion_icpd.pdf) (18 diapositivas) |

## Artículo analizado

Zhao, X., Calinescu, R., Gerasimou, S., Robu, V. y Flynn, D. (2020). *Interval change-point detection for
runtime probabilistic model checking.* ASE 2020, ACM, pp. 163–174.
DOI [10.1145/3324884.3416565](https://doi.org/10.1145/3324884.3416565). El PDF no se incluye (ver
[`docs/articulo.md`](docs/articulo.md)); la versión aceptada está en acceso abierto.

## Objetivo

Explicar con palabras propias qué problema resuelve el artículo, cómo usa la probabilidad y la inferencia
bayesiana (priors por intervalos, actualización Beta-binomial, posterior del punto de cambio, Metropolis-
Hastings), relacionarlo con el temario del curso y evaluar críticamente sus alcances. La reimplementación
permite comprobar cada afirmación con cifras propias.

## Contenido del reporte

1. Ficha bibliográfica e introducción.
2. Explicación del artículo: problema, método y resultados según los autores.
3. Relación con el programa: tabla de 7 subtemas numerados del temario (unidades 1 a 5), con la ecuación o sección donde aparece cada uno.
4. Análisis matemático: la Ec. 3 (cotas de la media posterior con priors por intervalos), sus símbolos y
   supuestos, y un ejemplo numérico propio.
5. Utilidad y discusión crítica: limitaciones, los dos puntos ciegos medidos con datos e intento de reproducción.
6. Conclusiones, referencias y anexos: bitácora de búsqueda, código de los autores y bitácora del
   desarrollo del problema.

## Requisitos e instalación

Python 3.12 (fijado en `.python-version`) y las versiones exactas de `requirements.txt` (NumPy y Matplotlib).

```bash
git clone https://github.com/amc42357/interval-change-point-critical-analysis.git
cd interval-change-point-critical-analysis
python3.12 -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No hace falta descargar datos: las observaciones se simulan con la configuración de los escenarios del
artículo y semillas fijas.

## Ejecución

```bash
python main.py          # regenera results/ y figures/ (unos 15 s)
python main.py --list   # muestra los pasos y qué escribe cada uno
```

| orden | script | qué hace | salida |
|---|---|---|---|
| 1 | `src/icpd_repro.py` | reimplementa el método (Ecs. 3, 9–17) y simula los escenarios A, B, C, H y sin cambio, con 200 réplicas cada uno | `results/reproduction.json`, `figures/escenario_A.*` |
| 2 | `src/critical_checks.py` | posterior exacta frente a MCMC, falsas alarmas y costo computacional | `results/critical_checks.json` |
| 3 | `src/plots.py` | figuras del reporte: disparo, posterior, réplicas y falsas alarmas | `figures/fig_*.{pdf,png}` |
| 4 | `src/blind_spots.py` | puntos ciegos: comparación con CUSUM calibrado e incertidumbre de las priors | `results/blind_spots.json`, `figures/fig_punto_ciego.*`, `figures/fig_priors_incertidumbre.*` |

Con las semillas fijas, una nueva ejecución reproduce exactamente las cifras de `results/` y las figuras.
La única excepción son los tiempos de cómputo (`ms_*` en `results/critical_checks.json`), que dependen de
la máquina; el repositorio conserva los medidos para el reporte. El reporte se compila con LuaLaTeX
(`cd reports && latexmk -lualatex analisis_critico.tex`) y toma las figuras de `figures/`.

## Estructura del repositorio

```text
.
├── README.md                    este documento
├── LICENSE                      licencia MIT del código
├── LICENSE-CONTENIDO.md         licencia CC BY 4.0 del texto y las figuras; material de terceros
├── main.py                      punto de entrada: corre los cuatro scripts en orden
├── requirements.txt             dependencias con versiones exactas
├── src/                         código del análisis (en inglés)
│   ├── icpd_repro.py            reimplementación del método y simulación de escenarios
│   ├── critical_checks.py       verificaciones de la discusión crítica
│   ├── plots.py                 estilo y figuras del reporte
│   └── blind_spots.py           medición de los dos puntos ciegos
├── results/                     cifras citadas en el reporte (JSON, generadas)
├── figures/                     figuras del reporte (PDF y PNG, generadas)
├── reports/
│   ├── analisis_critico.tex     fuente del reporte
│   └── analisis_critico.pdf     reporte final
└── docs/
    ├── articulo.md              referencia y acceso al artículo analizado
    └── presentacion/            diapositivas de la exposición (.pptx y .pdf)
```

## Resultados principales

- La reimplementación reproduce los disparos publicados de los escenarios A, B y H: caen dentro del rango
  del 5 al 95 % de 200 réplicas. Su Metropolis-Hastings coincide con la posterior exacta del punto de
  cambio cuando la cadena mezcla bien (desviación de la propuesta 32: las 100 cadenas coinciden).
- El núcleo bayesiano del artículo (priors por intervalos, Ecs. 3 y 9) se sostiene y tiene forma cerrada.
- La parte del punto de cambio se apoya en atajos que se pueden sustituir. La posterior exacta del punto de
  cambio cuesta $O(w)$, unas 70 veces menos que el MCMC.
- El disparo no está calibrado: según desde dónde se vigile, las falsas alarmas sin cambio van de 47 a 1 en
  200 corridas, y en el escenario C acierta en 1 de 200 (otros 6 disparos son falsas alarmas).

## Cómo citar

Morales Carmona, A. (2026). *Análisis crítico de la detección de puntos de cambio por intervalos (Zhao et
al., 2020)* [repositorio]. https://github.com/amc42357/interval-change-point-critical-analysis

## Licencia

Código bajo MIT ([`LICENSE`](LICENSE)); reporte, figuras, resultados y diapositivas bajo CC BY 4.0. El
artículo analizado no se redistribuye. Detalle en [`LICENSE-CONTENIDO.md`](LICENSE-CONTENIDO.md).
