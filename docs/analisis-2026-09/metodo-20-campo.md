# Método 20: la cercanía de cada sondeo se mide sobre sus días de campo (01-12-2026)

Cambios:
- `mtpy/core/utils/stat.py`: `Kernel(spans=)` (un entero de al menos 1 por observación, `check_spans`; `get_weights` promedia la campana sobre los pasos de cada observación y los anchos de banda no los leen) y `LocalKernelEstimator(spans=)`, que los valida contra `nobs` y se los pasa al `Kernel`. Sin `spans`, todo lo que usa el estimador se comporta como antes.
- `mtpy/lib/forecaster.py`: `reg_params['field_days']` (booleano, lo lee el `Forecaster` y no llega al estimador; **activo por defecto desde el 01-12-2026**), `Forecaster.field_days(polls)` (días entre `start_date` y `end_date`, ambos incluidos; 1 sin fechas válidas) y `Forecaster._estimator(values, polls)`, el único sitio donde se construye el estimador: por él pasan `_fit_column` (todos los ajustes: promedio, grupos, efectos de casa, dispersión y rebaño) y `weights_at` (la tabla de pesos de un día).
- `mtpy/jobs/Backtest.py`: `field_days` entra en `CONFIG_PARAMS['reg_params']` y la configuración rechaza un valor que no sea booleano.
- `mtpy/lib/mtypes.py`: `MTYPE_WEIGHTS = {}` (ningún tipo de metodología lleva descuento; se va el ×0,13 de `ivr`, que nunca se desplegó) y `STUDY_DROP_MTYPES` nombra `ivr` de forma expresa. La maquinaria del factor se queda dormida (`mtype_weights`, la columna `weight_mtype`, la columna «Método» del ejemplo, la frase del perfil de la casa y la del detalle del sondeo).
- Web, sólo textos: `web/templates/metodo_promedio.html` (la cercanía sobre los días de campo con su fórmula, la tarjeta del ejemplo y la nota técnica «Días de campo»; el punto de las llamadas automáticas desaparece de las reglas), `web/templates/metodo_rating.html` (se va la frase sobre las llamadas automáticas) y `web/templates/sondeo.html`. Ningún gráfico cambia: cada sondeo se sigue dibujando en el último día de su campo.
- Documentación: `docs/web/contrato.md` (enmiendas del 01-12-2026: significado de `weight_kernel`; `weight_mtype` vale 1 en todos los sondeos), `deploy/README.md` y `backtest/README.md`.

Tests: `tests/test_stat.py` (diez del núcleo: con `spans` a 1 los pesos son los de antes, la media de la campana sobre el tramo, los anchos no cambian, errores de forma), `tests/test_forecaster_unit.py` (nueve: interruptor, días de campo, apagado = resultado de antes, un campo largo pesa menos y ningún otro sondeo cambia, invariante de `weights_at`, los días de campo de cada ajuste, un campo de 150 días sale de la recta sin romperla, los efectos de casa se ajustan con la regla), `tests/test_jobs_backtest.py`, `tests/test_mtypes.py`, `tests/test_pages.py` y `tests/test_pages_ejemplo.py` (los textos). Suite entera: 2.956 pasan, 81 se saltan y falla la que ya fallaba (`tests/test_pages.py::test_shy_page_structure_and_wording`, que depende de la fecha). Al encender la regla por defecto no hubo que mover ninguna cifra fijada en los tests: ninguno fijaba un promedio sobre campos de varios días.

Diseño y plan: `docs/superpowers/specs/2026-11-30-promedio-cercania-dias-de-campo-design.md` y `docs/superpowers/plans/2026-11-30-promedio-cercania-dias-de-campo.md`.

## Problema

El promedio de cada día es una recta ajustada a los sondeos cercanos, y la cercanía de un sondeo era la altura de la campana de ese día en la fecha del sondeo, que es siempre el último día de su trabajo de campo. Un sondeo contaba, por tanto, como si todas sus entrevistas fueran de ese último día.

Para un sondeo de cuatro o cinco días da igual. Para una serie que acumula entrevistas durante semanas, no: la regla de solape anula sus entregas anteriores y deja sólo la última, que entraba con la cercanía máxima y con toda la muestra acumulada (hasta el tope de 5.000). En las generales de 2026 lo hacían SW Demoscopia (19 entregas, 13.000 entrevistas en 29 días), SocioMétrica (7 entregas, 7.781 en 84 días; comprobado contra Wikipedia el 30-11, no es un error de carga) y 40dB (5 entregas, 7.500 en 12 días); en 2023, GAD3 (15 entregas, 8.001 en 19 días), 40dB y Target Point. Los trackings de ventana móvil ya quedaban bien con la regla de solape.

Luis lo abrió el 30-11-2026: «después de 15 días te queda una encuesta única con una muestra de 15.000. Y eso es ridículo».

## Método

Para el promedio del día `t`, con el ancho de banda `h_t` de ese día, la cercanía del sondeo `i` es la media de la campana sobre los días de su trabajo de campo:

```
cercanía_i(t) = (1 / L_i) · Σ_{j=0..L_i−1} K( t − (fin_i − j), h_t )
```

`K` es la campana de siempre (gaussiana, 1 en el propio día), `fin_i` el último día de campo y `L_i = fin_i − inicio_i + 1` los días de campo (mínimo 1). La media da el mismo peso a cada día natural: las encuestadoras no publican cuántas entrevistas hicieron cada día. Vale igual para los días anteriores al sondeo, que la serie histórica usa una campana a dos lados.

Es una regla general: todos los sondeos, todos los ámbitos, todos los días de la serie, sin lista de trackings ni ningún número nuevo (ni días de ventana ni umbral de «campo largo»).

No cambian la posición del sondeo en la recta (su último día de campo), su peso propio (solape × muestra × rating), el tope de la muestra, el ancho de banda de cada día (se sigue calculando con los sondeos colocados en su último día) ni el umbral de entrada en la recta, que ahora se aplica a la cercanía nueva. Los efectos de casa, la dispersión y el rebaño no cambian de regla, pero se ajustan sobre el promedio nuevo.

Cuánto vale, leído el último día de campo del sondeo y con el ancho del 23-N (5,44 días):

| Días de campo | 1 | 3 | 5 | 8 | 15 | 29 | 84 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cercanía antes | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |
| Cercanía ahora | 1,00 | 0,97 | 0,91 | 0,77 | 0,48 | 0,25 | 0,09 |

Un sondeo de un día pesa exactamente lo mismo que antes. Uno de campo normal baja algo en la recta final de una campaña (0,91 con cinco días y 0,77 con ocho, con ese ancho; lejos de una elección, con anchos de 30 días o más, menos de una centésima), pero bajan igual todos los de su duración, de modo que su parte del peso casi no cambia: la de Sigma Dos, con ocho días, pasa del 10,4% al 11,9%.

Un tracking de 500 entrevistas al día frente a un sondeo normal de la misma casa (1.500 en 3 días = 1,00), medido en el diseño con un ancho de 6,09 días (con el de 5,44 las cifras nuevas salen algo más bajas): antes subía a 1,81 a los 10 días y ahí se quedaba; con la regla llega a 1,33 entre los 7 y los 10 días, vuelve a 1,00 hacia los 15 y queda en 0,52 a los 29.

## Evidencia

**Cuánto duran los campos.** En toda la base (6.820 sondeos, todos con inicio y fin de campo): mediana 5 días, percentil 90 15, percentil 99 44, máximo 144; más de 7 días, 2.092 (31%); más de 14, 744; más de 30, 193. En las generales de 2015 a 2026 (2.023 sondeos, sin agregadores ni paneles online), el 67% dura entre 3 y 8 días y el 79%, 8 o menos. En el ciclo de 2026, de 370 sondeos con peso, 66 pasan de 7 días y 10, de 14.

**Qué pesa en el promedio del 23-N.** Recta del PSOE de `es` leída el 23-11-2026, con el modelo reajustado entero con la regla y sin ella (31 sondeos en la recta; el ancho del día pasa de 5,41 a 5,44: la regla no lo lee, pero el modelo se reajusta sobre el promedio nuevo):

| Sondeo (campo) | Entrevistas | Cercanía antes | Cercanía ahora | Peso antes | Peso ahora | Parte antes | Parte ahora |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sigma Dos (8 días, hasta el 23-N) | 5.252 | 1,00 | 0,77 | 3,85 | 2,96 | 10,4% | 11,9% |
| 40dB (12 días, hasta el 21-N) | 7.500 | 0,93 | 0,44 | 3,61 | 1,70 | 9,8% | 6,8% |
| SocioMétrica (84 días, hasta el 23-N) | 7.781 | 1,00 | 0,09 | 3,26 | 0,28 | 8,8% | 1,1% |
| SW Demoscopia (29 días, hasta el 23-N) | 13.000 | 1,00 | 0,25 | 2,06 | 0,52 | 5,6% | 2,1% |
| CIS (8 días, hasta el 17-N) | 8.034 | 0,54 | 0,25 | 0,27 | 0,12 | 0,7% | 0,5% |
| Los cuatro de más de 10 días de campo | | | | | | 26,1% | 11,3% |

**Cuánto cambia el promedio de cada ámbito publicado.** Cada uno de los doce ámbitos que publica la web, reconstruido en memoria con los argumentos de su último run y el código final, con la regla apagada (`field_days: false`) y encendida; nada se publica ni se guarda. `es`, leído el 23-11-2026:

| Partido | Promedio del día: antes | ahora | Cambio | Prolongación al 29-N: antes | ahora | Cambio |
|---|---:|---:|---:|---:|---:|---:|
| PP | 31,71 | 31,66 | −0,05 | 32,11 | 32,06 | −0,05 |
| PSOE | 29,59 | 29,62 | +0,03 | 30,75 | 30,85 | +0,10 |
| VOX | 17,53 | 17,46 | −0,07 | 16,82 | 16,60 | −0,22 |
| FA | 6,55 | 6,64 | +0,10 | 6,38 | 6,62 | +0,24 |
| UP | 0,94 | 0,85 | −0,08 | 0,59 | 0,45 | −0,14 |
| ERC | 2,65 | 2,68 | +0,03 | 2,69 | 2,73 | +0,04 |
| JxCat | 1,28 | 1,31 | +0,03 | 1,26 | 1,30 | +0,04 |
| EHB | 1,51 | 1,53 | +0,02 | 1,55 | 1,59 | +0,04 |
| AA, PNV, BNG, SALF, CC | | | ≤ 0,01 | | | ≤ 0,01 |

La prolongación de la recta hasta el día de la elección (`max_fc`) no es la cifra de cabecera.

La curva histórica de `es` tampoco se mueve. La regla da a un tracking largo cercanía en todos los días de su campo, no sólo en el último, así que podía cambiar los días pasados de la serie: comparada día a día desde agosto de 2023 (1.205 días, el mismo modelo con la regla y sin ella), el mayor cambio de todo el ciclo es de 0,11 puntos (PSOE, el 30-10-2026), sólo tres días pasan de 0,1 y el cambio medio de cada partido es de una centésima o menos.

En los once ámbitos autonómicos publicados (último promedio de cada uno, entre abril y octubre de 2026) ninguna cifra se mueve más de 0,011 puntos: PSOE de `es-mc` −0,011, ERC de `es-ct` −0,007, PSOE de `es-vc` +0,005 y el resto (`es-as`, `es-ib`, `es-cn`, `es-cm`, `es-ga`, `es-md`, `es-nc`, `es-pv`) 0,003 o menos. Sus sondeos son pocos, espaciados y de campo corto.

**El titular de `es`.** Simulado en memoria con los argumentos del run publicado (`20261130-111946`: leído el 23-N, 10.000 simulaciones, semilla 42, modo `nowcast`), sin publicar nada:

| | Publicado (30-11) | Árbol de trabajo, regla apagada | Código final |
|---|---:|---:|---:|
| PP | 31,42 · 127 | 31,71 · 129 | 31,66 · 128 |
| PSOE | 29,88 · 123 | 29,59 · 120 | 29,62 · 120 |
| VOX | 17,42 · 60 | 17,53 · 61 | 17,46 · 61 |
| FA | 6,62 · 9 | 6,55 · 9 | 6,64 · 9 |
| JxCat | 1,28 · 4 | 1,28 · 4 | 1,31 · 5 |
| P(PP primero) | 68,2% | 73,2% | 72,6% |
| Mayoría de la Derecha | 85,6% | 88,8% | 87,3% |

El primer paso no es de este método: el run publicado se hizo la mañana del 30-11 con el código confirmado (c95caef), antes de la regla de las entregas solapadas en los efectos de casa (`count_overlapped`, de la tarde del 30-11, sin commit). El método 20 es el segundo paso: un escaño del PP a JxCat y la mayoría de la Derecha del 88,8% al 87,3%. Los demás partidos conservan sus escaños en los tres casos (ERC 11, EHB 7, PNV 3, AA 3, BNG 2, CC 1, UP y SALF 0).

**Lo que no sirve.** Restar entregas para recuperar «la última ola» de una serie acumulada: el redondeo a una décima se amplifica por N/Δn y salen olas absurdas (SW Demoscopia: PSOE 41,3 y VOX 7,1 el 20-11; GAD3 en 2023: VOX 4,5).

## Backtest

La configuración por defecto con `reg_params.field_days` en `false` y en `true` (`backtest/results_field_off` y `backtest/results_field_on`, carpetas locales sin versionar; `python backtest/run_backtest.py --scopes ... --config <carpeta>/config.json --out <carpeta>`): `es` (cinco elecciones de 2015 a 2023, horizontes de 6, 14, 30, 60, 90 y 180 días) y los 17 ámbitos autonómicos, 1.000 simulaciones, semilla 42, los mismos 195 casos en las dos carpetas. `backtest/compare_results.py` entre ambas:

| Población | Métrica | Casos | Apagada | Encendida | Diferencia | Mejor / peor (empates) |
|---|---|---:|---:|---:|---:|---:|
| Generales | MAE de voto (puntos) | 28 | 2,3729 | 2,3707 | −0,1% | 14 / 14 (0) |
| Generales | CRPS de escaños | 22 | 7,2765 | 7,2934 | +0,2% | 11 / 11 (0) |
| Generales | Brier de mayorías | 22 | 0,0809 | 0,0814 | +0,6% | 7 / 14 (1) |
| Generales | Cobertura del 95% | 28 | 0,8560 | 0,8560 | 0,0% | 0 / 0 (28) |
| Autonómicas | MAE de voto (puntos) | 167 | 2,2869 | 2,2876 | +0,03% | 82 / 85 (0) |
| Autonómicas | CRPS de escaños | 149 | 1,7884 | 1,7890 | +0,04% | 74 / 64 (11) |
| Autonómicas | Brier de mayorías | 149 | 0,0479 | 0,0479 | −0,1% | 20 / 12 (117) |
| Autonómicas | Cobertura del 95% | 167 | 0,9004 | 0,9004 | 0,0% | 0 / 0 (167) |
| Todas | MAE de voto (puntos) | 195 | 2,2992 | 2,2995 | 0,0% | 96 / 99 (0) |
| Todas | CRPS de escaños | 171 | 2,4944 | 2,4972 | +0,1% | 85 / 75 (11) |
| Todas | Brier de mayorías | 171 | 0,0522 | 0,0522 | +0,1% | 27 / 26 (118) |
| Todas | Cobertura del 95% | 195 | 0,8940 | 0,8940 | 0,0% | 0 / 0 (195) |

**Regla de aceptación** (del diseño): la regla pasa a ser el valor por defecto si, en generales y en autonómicas por separado, ninguna de las cuatro métricas empeora más del 2%, el ruido que el proyecto viene aceptando. No se le pide mejorar: es una regla de estructura. Se cumple con mucho margen (lo que más se mueve es el Brier de las generales, +0,6%). El backtest no distingue las dos opciones.

El descuento de las llamadas automáticas no interviene en esta comparación: ninguna casa lleva hoy el tipo `ivr` en la base (SW Demoscopia está sin tipo desde el 30-11).

La variante «peso y posición» (además, la cifra del sondeo en el día central de su campo) se midió con un parche desechable en las generales: MAE +0,4%, CRPS +0,3%, Brier −0,6%, cobertura +0,8%. No mejora nada que justifique construirla, mueve todos los sondeos y la prolongación (PSOE al 29-N 30,59 → 29,71) y es otro modelo de promedio.

## El descuento de las llamadas automáticas

El 30-11 (sin commit) las llamadas automáticas (`ivr`, hoy sólo SW Demoscopia) habían pasado de estar excluidas a entrar con un factor ×0,13: el que dejaba el último sondeo de SW (2,06) con el peso del último del CIS (0,27) en el promedio del 23-N. Ese factor compensaba, sobre todo, que un tracking de 29 días contara como un sondeo del último día, que es lo que este método arregla. Con la regla puesta y el modelo de `es` reajustado en cada caso (recta del PSOE del 23-N):

| | Factor 0,13 | Factor 0,27 (SW = CIS) | Sin descuento |
|---|---:|---:|---:|
| Peso del último SW Demoscopia | 0,075 (0,3%) | 0,154 (0,6%) | 0,520 (2,1%) |
| Peso del último CIS | 0,159 | 0,154 | 0,124 |
| Ancho de banda del día | 6,10 | 6,00 | 5,44 |
| Promedio del día: PP / PSOE / VOX / FA | 31,62 / 29,59 / 17,50 / 6,65 | 31,63 / 29,60 / 17,49 / 6,65 | 31,66 / 29,62 / 17,46 / 6,64 |
| Prolongación al 29-N | 31,85 / 30,65 / 16,83 / 6,65 | 31,87 / 30,70 / 16,78 / 6,63 | 32,06 / 30,85 / 16,60 / 6,62 |

Sin descuento, el último sondeo de SW Demoscopia es el vigésimo de los 31 de la recta, pese a tener la muestra mayor: cercanía 0,25 × muestra 2,02 × rating 1,02. La calidad ya cuenta en ese último factor: SW Demoscopia tiene 16 puntos de 80 en la calidad previa (campo 1 por las llamadas automáticas, transparencia 0, independencia 0; decisiones de Luis del 7 y 8 de noviembre) y su factor de rating es 1,02, frente a 2,43 de GAD3, 2,27 de Sigma Dos, 2,19 de IMOP y 40dB y 1,52 de mediana; por debajo sólo quedan las casas sin elecciones (0,92), Winston (0,67) y el CIS (0,61). Lo que moverá ese factor es su error del 29-N, que entra en su rating como evidencia cuando se carguen los resultados.

Esas cifras son las de los ratings vigentes el 1-12. Ese día, antes de desplegar, Luis baja el trabajo de campo de SW Demoscopia de 1 a 0 (el modo que declara, CATI, no es el que usa, y eso cuenta como «modo no declarado»): 8 puntos de 80. Recalculando los ratings de `es` en memoria, sin guardar, su rating pasa de 25,49 a 22,18 y su factor de 1,02 a 0,90, con lo que su último sondeo quedaría en torno al 1,9% del peso del 23-N. Con ese rating SW Demoscopia es la mediana de la tabla, el tope de la calidad previa (método 17): el tope baja de 22,68 a 22,18 y las cinco casas sin elecciones pasan de 0,92 a 0,90, igual que ella; ninguna otra casa cambia más de 0,02. `catalogues` y `ratings` de los 18 ámbitos se lanzaron ese mismo día (40 minutos, sin errores) y la base guarda ya esas cifras; el promedio publicado no las recoge hasta el `compute` y el `publish` de este método.

Los estudios del rebaño y del voto oculto se registraron sin llamadas automáticas y siguen así (`STUDY_DROP_MTYPES`).

## Decisión

Luis decidió el 30-11-2026:

1. **Qué**: la última entrega de un tracking acumulado vale «más [que un sondeo normal], pero con cada entrevista contada por su antigüedad». Se fecha por su campo y la muestra se queda con su tope; no se recorta a una ventana normal.
2. **Cómo**: «sólo el peso». El sondeo sigue en su último día de campo y lo que cambia es su cercanía.

Aprobó el resto del diseño ese día («el resto aprobado»), con la regla de aceptación dentro: cumplida, la regla es el valor por defecto del `Forecaster` desde el 01-12-2026 (`reg_params={'field_days': False}` da la cercanía anterior, para comparar).

3. **El descuento `ivr` se quita** (01-12-2026). El 30-11 había elegido recalcularlo con su criterio de entonces (salió 0,27); con la cifra delante lo cambió: «Lo de igual que el CIS no tiene que ser literal, me vale con el descuento propio del cambio de fechas de los trackings + darle menos quality de alguna manera». La lectura de «menos quality» como lo que ya hace el rating, sin construir nada más, la confirmó ese día: «Vale, sigue así, sin factor adicional».

4. **Los textos públicos** (01-12-2026). Luis revisó los textos de partida y los dio por buenos salvo dos cosas. La nota técnica no fecha el cambio ni cuenta cómo era antes: «simplemente muestra el modelo definitivo». Y las páginas de método no nombran las llamadas automáticas: no hay regla propia que contar, y no quiere «decir explícitamente que no las penalizamos». Su etiqueta («Llamadas Automáticas») sólo se ve en el perfil de la casa, como «Panel Online» en el de un panel; los estudios del rebaño y del voto oculto siguen diciendo que las dejan fuera, porque es verdad.

## Salvedades

- **Reparto uniforme.** Las entrevistas se suponen repartidas por igual entre los días de campo. Con los incrementos de muestra de las entregas anteriores de una serie se podría afinar (SocioMétrica hizo el 59% de sus entrevistas en los últimos 29 de sus 84 días), a cambio de detectar series y de casos raros. Fuera.
- **El ancho de banda no lee los días de campo**: se calcula con cada sondeo colocado en su último día.
- **La posición no cambia.** La cifra de un sondeo de campo largo sigue entrando en la recta en su último día.
- **Históricos guardados.** El `Computer` construye sus propios `Forecaster` para lo que guarda en la base (previos de los efectos de casa, deriva, errores del promedio), calculado hasta ahora con la cercanía anterior; la regla se validó contra esos históricos. Con la regla por defecto los siguen solos y se rehacen en el primer `compute` completo.
- **El backtest publicado** (`backtest/results`) se hizo sin la regla; las diferencias medidas aquí están dentro del ruido, pero no coincide al decimal con el modelo en vivo hasta que se rehaga, después de ese `compute`.
- **La historia publicada.** Los runs anteriores no se reescriben: su `weight_kernel` es la cercanía con la que se calcularon, y ningún campo distingue un run de antes de uno de después. Para una serie coherente del 29-N hay que rellenar con `replace`.
- **Desplegar y publicar el mismo día.** Los textos nuevos de /metodo/promedio y del detalle de un sondeo describen la cercanía sobre los días de campo sin condiciones, y el ejemplo de los pesos lee la parte `weights` del último run: entre el despliegue y el `publish` de cada ámbito la página diría que la Cercanía «no coincide con la altura de la campana en su fecha» sobre cifras en las que todavía coincide.
- **`field_days: false` es para comparar, no una vuelta atrás en vivo.** Quitar el descuento de las llamadas automáticas descansa en que la regla esté encendida: con ella apagada y SW Demoscopia otra vez con su tipo `ivr`, su tracking volvería a pesar 2,06.
- **El 29-N no está en el backtest.** Es la elección con más trackings acumulados; cuando se carguen sus resultados hay que repetir la comparación con ella dentro. No era condición para encender la regla.
- **Los ratings y la regresión del sesgo del `Computer` no se tocan**: usan el estimador sin días de campo.
- **Hallazgo fuera de alcance.** Una serie cuyos sondeos útiles están todos a 7 días exactos hace que `Estimator.build_input` infiera una frecuencia semanal y el ajuste diario falle (`Level values must be unique`). Apareció al escribir un test, no viene de este cambio (falla igual con la regla y sin ella, y también con sondeos cada 14 días o cada mes) y queda sin tocar. Cuando se arregle, `Forecaster._estimator` debe fijar la frecuencia diaria: en una serie leída en semanas los días de campo se contarían en semanas.

## Pendiente (de Luis)

Commit (incluye `data/pollsters-quality.csv`, con el trabajo de campo a 0 de SW Demoscopia; sus `catalogues` y `ratings` ya están en la base desde el 1-12); despliegue; devolver a SW Demoscopia su `mtype = 'ivr'` en la base, sólo después de desplegar (el código desplegado todavía excluye ese tipo; con el nuevo sólo cambia su etiqueta y que los estudios la dejen fuera); `compute` completo y `publish` de los ámbitos; backtest de referencia de todos los ámbitos y `backtest push`; decidir qué se hace con la serie publicada del 29-N; y repetir la comparación del backtest cuando estén cargados los resultados del 29-N.
