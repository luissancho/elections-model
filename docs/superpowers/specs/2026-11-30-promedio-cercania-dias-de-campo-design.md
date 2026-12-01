# Promedio: la cercanía de cada sondeo se mide sobre sus días de campo (método 20)

Proyecto mediano: toca el núcleo del promedio, la tabla de pesos que se publica, los textos de la web, la
documentación y el backtest. Luis lo abrió el 2026-11-30, al hablar de los trackings («cómo de injusto es aplicar
las muestras acumuladas que muestran»; «después de 15 días te queda una encuesta única con una muestra de 15.000.
Y eso es ridículo»), y en la conversación decidió dos cosas:

1. **Qué**: la última entrega de un tracking acumulado vale «más [que un sondeo normal], pero con cada entrevista
   contada por su antigüedad»: se fecha por su campo y la muestra se queda como está, con su tope (frente a
   recortarle además la muestra a la de una ventana normal).
2. **Cómo**: «sólo el peso»: el sondeo sigue colocado en el último día de su campo y lo que cambia es su cercanía
   (frente a colocar además la cifra en el día central del campo).
3. **El descuento `ivr`**: se quita. El 30-11 eligió recalcularlo con su mismo criterio («Me quedo con la 1»,
   frente a dejarlo en 0,13 o quitarlo); el 1-12, con el factor recalculado delante (0,27), lo cambió: «Lo de
   igual que el CIS no tiene que ser literal, me vale con el descuento propio del cambio de fechas de los
   trackings + darle menos quality de alguna manera».

Lo que no viene de él está en «Decisiones mías». **Diseño aprobado por Luis el 2026-11-30** («el resto
aprobado»), con esas decisiones dentro.

## Intención

Hoy un sondeo cuenta como si todas sus entrevistas fueran del último día de su trabajo de campo. Para un sondeo de
cuatro o cinco días da igual; para una serie que acumula entrevistas durante semanas, no: su última entrega entra
con la cercanía máxima y con toda la muestra acumulada, y pesa casi el doble que un sondeo normal de la misma casa
por muy viejas que sean la mayoría de sus entrevistas. Luis quiere que acumular entrevistas viejas deje de dar peso,
con una regla general (sin lista de trackings) y validada con el backtest.

**Objetivos**

- La cercanía de un sondeo en el promedio de un día es la media de la campana de ese día sobre los días de su
  trabajo de campo: cada entrevista cuenta según el día en que se hizo (supuesto: repartidas por igual entre los
  días de campo).
- Regla general: todos los sondeos, todos los ámbitos, todos los días de la serie.
- Un sondeo de un día de campo pesa exactamente lo mismo que hoy; uno de campo normal, casi lo mismo.
- No es el valor por defecto hasta pasar por el backtest (regla de aceptación en «Validación»).

**Fuera del alcance**

- La posición del sondeo en la recta local: sigue en el último día de su campo (la variante «peso y posición»
  queda medida y descartada por ahora, ver «Enfoques»).
- La muestra: el tope (`ol_max`, 5.000) y la raíz siguen como están. No hay «ventana normal» de entrevistas.
- Detectar series acumuladas, restar entregas para sacar «la última ola» o usar los incrementos de muestra entre
  entregas.
- El ancho de banda de cada día: se sigue calculando con los sondeos colocados en su último día de campo (Luis
  decidió el 2026-11-23 no tocarlo).
- La regla de solape y `wspan`, los efectos de casa, la dispersión y el rebaño (salvo que se ajustan sobre el
  promedio nuevo), los ratings y la regresión del sesgo del `Computer` (el rediseño del rating es otra
  conversación, para después del 29-N).
- Los gráficos de la web: cada sondeo se sigue dibujando en el último día de su campo.

**Lo que lo haría un fracaso aunque funcione**

- Que la regla necesite un número nuevo que defender en /metodo (días de ventana, umbrales de «campo largo»).
- Que castigue dos veces a las llamadas automáticas: el ×0,13 de `MTYPE_WEIGHTS` se fijó para el peso de hoy y
  con la regla puesta se quita (ver «El descuento `ivr`»).
- Que mueva el promedio sin que nadie lo vea: antes de encenderla por defecto, Luis tiene delante cuánto cambia
  la cifra de cada partido en cada ámbito publicado (ver «Validación», paso 3).

## Hechos de partida (2026-11-30)

**Cómo funciona hoy**

- Cada sondeo vive en `date`, que es siempre su `end_date`: los 6.820 sondeos de la base tienen inicio y fin de
  campo, `date == end_date` en todos y ninguno tiene el inicio después del fin.
- El promedio de cada día es una recta ajustada a los sondeos cercanos (`LocalKernelEstimator`,
  `mtpy/core/utils/stat.py`): una regresión local por día de predicción con pesos `kws[día, sondeo] × peso del
  sondeo`. `kws` sale de `Kernel.get_weights`: la campana gaussiana `K(x_sondeo, día, ancho del día)`, con ancho
  adaptativo por día de predicción (`get_bw_adaptive` sobre el piloto ISJ). Un sondeo entra en la recta de un día
  si `kws × peso ≥ 0,01` (`local_mask`).
- El `Forecaster` (`mtpy/lib/forecaster.py`) construye ese estimador en dos sitios: `_fit_column` (por ahí pasan
  todos los ajustes: `fit_forecast`, `fit_groups`, `fit_dispersion`, `measure_herding` y `fit_house_effects`) y
  `weights_at` (la tabla de pesos de un día, que `publish` exporta como la parte `weights` del run:
  `weight_kernel` de cada sondeo, la campana `kernel` y `stats.bandwidth`).
- Otros usos del estimador que NO entran: la regresión del sesgo del `Computer` (`computer.py`, hacia las líneas
  2934, 5016 y 5146) y las utilidades de `mtpy/core/utils/dataviz.py` y `dates.py`.
- La regla de solape (`Computer.poll_overweights`) anula las entregas anteriores de una serie cuando la siguiente
  empieza antes de que acaben: de una serie acumulada sólo pesa la última entrega, con toda su muestra (hasta el
  tope).

**Cuánto duran los campos**

- Toda la base: mediana 5 días, p90 15, p99 44, máximo 144. Más de 7 días: 2.092 de 6.820 (31%); más de 14: 744;
  más de 30: 193.
- Ciclo de las generales de 2026, 370 sondeos con peso: mediana 5, p90 8; más de 7 días: 66; más de 14: 10.

**Series acumuladas (mismo inicio de campo, muestra creciente) en generales**

- 2026: SW Demoscopia (19 entregas, 13.000 entrevistas en 29 días), SocioMétrica (7 entregas, 7.781 en 84 días;
  comprobado contra Wikipedia el 30-11, no es un error de carga), 40dB (5 entregas, 7.500 en 12 días), Sigma Dos
  (acumulaciones cortas) y ElectoPanel (online, fuera del promedio).
- 2023: GAD3 (15 entregas, 8.001 en 19 días), 40dB y Target Point.
- Los trackings de ventana móvil (TNS 2015, GESOP 2016, IMOP y SocioMétrica 2019, Sondaxe, Data10…) ya quedan
  bien con la regla de solape: sólo pesa la última ventana, con su muestra.

**Qué pesa hoy y qué pesaría** (promedio del PSOE del 23-N, ancho del día 6,09; reponderado a mano con el modelo
ajustado, sin reajustar; SW con su tipo `ivr`)

| Sondeo (campo) | Entrevistas | Parte del peso hoy | Con la regla |
|---|---|---|---|
| Sigma Dos (8 días) | 5.252 | 10,4% | 11,6% |
| 40dB (12 días, acumulado) | 7.500 | 10,0% | 7,2% |
| SocioMétrica (84 días, acumulado) | 7.781 | 8,9% | 1,2% |
| CIS (8 días) | 8.034 | 0,8% | 0,6% |
| SW Demoscopia (29 días, ×0,13) | 13.000 | 0,7% | 0,3% |
| Todos los de más de 10 días de campo | | 21,6% | 10,0% |

Un tracking de 500 entrevistas al día frente a un sondeo normal de la misma casa (1.500 en 3 días = 1,00), con ese
ancho: hoy sube a 1,81 a los 10 días y ahí se queda; con la regla llega a 1,33–1,34 entre los 7 y los 10 días,
vuelve a 1,00 hacia los 15 y queda en 0,52 a los 29.

**Lo que no sirve**

- Restar entregas para recuperar la última ola: el redondeo a una décima se amplifica por N/Δn y salen olas
  absurdas (SW: PSOE 41,3 y VOX 7,1 el 20-11; GAD3 en 2023: VOX 4,5).

**Prueba desechable** (el modelo entero reajustado con la regla parcheada en memoria, sin tocar el proyecto;
scripts en el scratchpad de la sesión: `field_spike.py`, `field_backtest.py`). Promedio del último día de sondeos:

| | Hoy | Sólo el peso | Peso y posición | Resultado |
|---|---|---|---|---|
| 2026 · PP | 31,60 | 31,62 | 31,49 | sin cargar |
| 2026 · PSOE | 29,56 | 29,59 | 29,29 | sin cargar |
| 2026 · VOX | 17,61 | 17,50 | 17,66 | sin cargar |
| 2026 · FA | 6,58 | 6,65 | 6,69 | sin cargar |
| 2023 · PP | 34,39 | 34,36 | 34,39 | 33,1 |
| 2023 · PSOE | 28,31 | 28,33 | 28,53 | 31,7 |
| 2023 · VOX | 12,94 | 12,95 | 12,91 | 12,4 |
| 2023 · Sumar | 13,05 | 13,08 | 13,07 | 12,3 |

La prolongación de la recta hasta el día de la elección (`max_fc`), que no es la cifra de cabecera, se mueve algo
más con «sólo el peso»: en 2026, PP 31,81 → 31,85, PSOE 30,59 → 30,65, VOX 17,06 → 16,83 y FA 6,51 → 6,65; en
2023, PP 34,65 → 34,58, PSOE 28,69 → 28,75, VOX 12,70 → 12,73 y Sumar 13,01 → 13,04.

Backtest desechable de las generales (28 casos, las dos variantes frente a hoy): ver «Validación».

**El descuento `ivr`** (sin commit en `dev`): `MTYPE_WEIGHTS = {'ivr': 0.13}` es el factor que dejaba el último
sondeo de SW (2,06) con el peso del último del CIS (0,27) en el promedio del 23-N. Con la regla nueva, SW sin
descuento pesaría hacia 0,58 y el CIS hacia 0,16: con el ×0,13 SW quedaría en 0,075, la mitad que el CIS.

## Enfoques

**Qué debe valer un tracking acumulado** (lo decidió Luis)

1. **Más que un sondeo normal, pero con cada entrevista contada por su antigüedad** (elegido). Se fecha por el
   campo y la muestra se queda con su tope. Una sola regla, sin números nuevos; acumular deja de dar ventaja a
   partir de unos 10 días y después resta.
2. Lo mismo que uno normal: además, la muestra no pasa de la de una ventana normal (una semana). Casi igual que
   la 1 (el tope de 5.000 ya hace de ventana: un 16% menos de peso pasada la semana) y obliga a fijar y defender
   el número de días. Ni los casos reales ni el backtest las distinguen. Se puede añadir encima más adelante.
3. Menos: un castigo específico a las series acumuladas. No sale de ningún principio.

**Cómo se construye** (lo decidió Luis)

- **A. Sólo el peso** (elegido). El sondeo sigue en su último día de campo; su cercanía es la media de la campana
  sobre sus días de campo. Un cambio en un punto del ajuste; los sondeos de campo normal ni lo notan; mueve el
  promedio una décima como mucho en las dos elecciones probadas.
- B. Peso y posición. Además, la cifra se coloca en el día central de su campo. Más fiel a «cada entrevista en su
  día», pero mueve todos los sondeos unos dos días atrás y con ellos el promedio de todos los días y la
  proyección al día de la elección (PSOE proyectado al 29-N: de 30,59 a 29,71). Es otro modelo de promedio, no una
  regla de trackings. Evidencia en los dos sentidos (tabla de arriba). No se construye; el backtest desechable
  dirá si merece una conversación propia.
- C. Trocear cada sondeo en un punto por día de campo. Descartado: multiplica por cinco las observaciones, cambia
  el ancho de banda (que depende de `neff/nobs`) y ralentiza todos los ajustes.

## Diseño

### Fases

Un solo plan con dos fases; la segunda sólo se hace si la primera pasa la regla de aceptación.

1. **La regla, apagada, y su validación**: núcleo, modelo e interruptor (apagado), configuración del backtest,
   sus pruebas, el backtest de la candidata, la comprobación en vivo y la tabla de cambios por ámbito.
2. **Encenderla**: el valor por defecto, los textos de la web, el contrato, el descuento `ivr` y la
   documentación. Si la regla de aceptación no se cumple, el trabajo se para al final de la fase 1 y las cifras van
   a Luis.

Nada de esto se confirma en git por cuenta del constructor: Luis hace los commits. El trabajo queda en el árbol de
`dev`, encima de los 33 ficheros sin commit del 30-11 (descuento `ivr`, entregas solapadas en los efectos de casa y
su capa web), que tocan varios de los mismos ficheros. «En un cambio aparte» quiere decir en una tarea aparte del
plan, no en otro commit.

### La regla

Para el promedio del día `t`, con el ancho de banda `h_t` de ese día, la cercanía del sondeo `i` es

```
cercanía_i(t) = (1 / L_i) · Σ_{j=0..L_i−1} K( t − (fin_i − j), h_t )
```

donde `K` es la campana de hoy (gaussiana, 1 en el propio día), `fin_i` el último día de campo y
`L_i = fin_i − inicio_i + 1` los días de campo (mínimo 1; sin fechas válidas, 1). Con `L_i = 1` es exactamente la
cercanía de hoy. La media es sobre días naturales y da el mismo peso a cada uno: no sabemos cuántas entrevistas
se hicieron cada día.

Vale igual para los días anteriores al sondeo (la serie histórica usa una campana a dos lados): la media recorre
los días de campo estén antes o después de `t`.

No cambian: la posición del sondeo en la recta (`fin_i`), su peso propio (solape × muestra × rating × método), el
ancho de banda de cada día (piloto ISJ y ancho adaptativo se calculan como hoy, con los sondeos en `fin_i`) ni el
umbral de entrada en la recta (`local_mask`, que ahora se aplica a la cercanía nueva).

### Núcleo (`mtpy/core/utils/stat.py`)

- `Kernel` admite los días de campo de cada observación (un entero ≥ 1 por observación; `None` = como hoy).
  `get_weights` promedia la campana sobre esos días; `get_bw_fixed`, `get_bw_isj`, `get_bw_adaptive` y compañía no
  los leen.
- `LocalKernelEstimator` los recibe como recibe hoy `groups` (uno por observación, validado contra `nobs`) y se
  los pasa al `Kernel` que construye en `get_kernel`.
- Sólo para una variable (la serie temporal); con más de una, darlos es un error.
- Sin ellos, todo lo que usa el estimador (el `Computer`, `dataviz`, `dates`) se comporta byte a byte como hoy.

### Modelo (`mtpy/lib/forecaster.py`)

- Un interruptor del promedio, en `reg_params`, que el `Forecaster` lee y no pasa tal cual al estimador. Nace
  apagado; pasa a encendido por defecto en la fase 2, sólo si se cumple la regla de aceptación. Su valor por
  defecto lo pone `Forecaster.set_reg_params`: quien no lo nombra (los `Forecaster` que construye el `Computer`,
  con sus propias claves o sin `reg_params`) sigue el valor por defecto.
- Con él encendido, `_fit_column` y `weights_at` calculan los días de campo de los sondeos que entran en el
  ajuste (`start_date`, `end_date` de `fc_series`) y se los dan al estimador.
- `weights_at`: `weight_kernel` de cada sondeo pasa a ser la cercanía nueva y `weight` su producto con el peso
  propio, como hoy. La campana `kernel` y `stats.bandwidth` no cambian: siguen siendo la campana y el ancho del
  día. Invariante comprobable: el `weight_kernel` de un sondeo es la media de esa campana sobre sus días de campo.
- El backtest tiene que poder compararlo encendido y apagado con `--config`
  (`mtpy/jobs/Backtest.py`, `CONFIG_PARAMS['reg_params']`), y el job `tune`, si enumera las claves de
  `reg_params`, tiene que conocerla.

### Históricos guardados

El `Computer` construye sus propios `Forecaster` para los históricos que guarda en la base (los previos de los
efectos de casa, la deriva, los errores del promedio) y no puede pasarles el interruptor (`Computer.set_reg_params`
sólo conserva sus claves). Decisión mía: la candidata se valida contra los históricos guardados, calculados con la
cercanía de hoy; la regla mueve el promedio décimas y esos históricos son diferencias entre promedios. Una vez
encendida por defecto, esos `Forecaster` la siguen solos y los históricos se rehacen en el primer `compute`
completo (pasos de publicación, de Luis); el backtest de referencia se lanza después de ese `compute`. No hay
cambios en `mtpy/lib/computer.py`.

### Publicación y contrato

- Ningún campo nuevo. Cambia el significado de `weight_kernel` en la parte `weights` de un run («media de la
  campana del día sobre los días de campo del sondeo»); `docs/web/contrato.md` lleva la enmienda con su fecha.
- Los runs ya publicados no se reescriben: conservan la cercanía con la que se calcularon.

### Web y textos

Sólo textos; ningún gráfico cambia de forma. Donde hoy se explica la cercanía como la altura de la campana en la
fecha del sondeo, pasa a decirse que es la altura media sobre sus días de campo:

- `/metodo/promedio` (`web/templates/metodo_promedio.html`): la regla de la cercanía, la nota técnica con la
  fórmula y la frase que acompaña al ejemplo de los pesos (el F(kernel) de un sondeo ya no coincide con la altura
  de la campana en su fecha). «Situamos cada encuesta en el último día de su trabajo de campo» sigue siendo
  verdad para la posición y se queda.
- `/metodo` si resume la cercanía, y el bloque «cómo se calcula» del detalle de un sondeo
  (`web/templates/sondeo.html`).
- **Revisión de Luis (2026-12-01):** textos aprobados salvo dos cosas. La nota técnica describe el modelo como
  es, sin fechar el cambio ni contar cómo era antes («simplemente muestra el modelo definitivo»). Y las páginas
  de método no nombran las llamadas automáticas, que no tienen regla propia: ni un punto aparte ni «decir
  explícitamente que no las penalizamos» (se quitan el punto de `/metodo/promedio` y la frase de
  `/metodo/rating`).
- Textos de partida, míos, para que Luis los corrija: «La cercanía de un sondeo es la altura media de la campana
  sobre los días de su trabajo de campo: una entrevista de ayer cuenta más que una de hace tres semanas.» y «Así,
  un sondeo que acumula entrevistas durante un mes no pesa como si todas fueran del último día.»
- Valen las reglas de redacción pública (`assert_public_wording`: «sólo» con tilde, «encuestadora» o «casa»,
  nunca «empresa») y el estilo de /metodo (nosotros, todo a la vista, notas sólo para expertos).

### El descuento `ivr`

Fase 2. Con la regla encendida, ningún tipo de metodología lleva descuento: `MTYPE_WEIGHTS` queda vacío y los
sondeos por llamadas automáticas entran en el promedio como los demás. **Decidido por Luis el 2026-12-01**
(«me vale con el descuento propio del cambio de fechas de los trackings + darle menos quality de alguna
manera»), que cambia su decisión del 30-11 (recalcular el factor con su criterio, que el último sondeo de SW
Demoscopia pesara como el último del CIS en el promedio del 23-N).

Las cifras que tuvo delante, con la regla puesta y el modelo de `es` leído el 23-N reajustado en cada caso
(`weights_at('PSOE', '2026-11-23')`, SW tipada `ivr` en memoria):

| | Factor 0,13 | Factor 0,27 (SW = CIS) | Sin descuento |
|---|---:|---:|---:|
| Peso del último SW Demoscopia | 0,075 (0,3%) | 0,154 (0,6%) | 0,520 (2,1%) |
| Peso del último CIS | 0,159 | 0,154 | 0,124 |
| Ancho de banda del día | 6,10 | 6,00 | 5,44 |
| Promedio del día: PP / PSOE / VOX / FA | 31,62 / 29,59 / 17,50 / 6,65 | 31,63 / 29,60 / 17,49 / 6,65 | 31,66 / 29,62 / 17,46 / 6,64 |
| Prolongación al 29-N | 31,85 / 30,65 / 16,83 / 6,65 | 31,87 / 30,70 / 16,78 / 6,63 | 32,06 / 30,85 / 16,60 / 6,62 |

El factor que igualaba SW y el CIS era 0,27 (búsqueda de 0,20 a 0,40 de centésima en centésima; 0,26 dejaba una
diferencia de 0,005 y 0,28 de 0,006). Queda aquí como la alternativa descartada.

**La calidad**: no se construye nada nuevo, porque ya está en el rating (lectura mía de «menos quality de alguna
manera», que Luis tuvo delante el 1-12). SW Demoscopia tiene 16 puntos de 80 en la calidad previa por las
decisiones de Luis del 7 y 8 de noviembre (campo 1 por las llamadas automáticas, transparencia 0, independencia
0), y en el promedio del 23-N su factor de rating es 1,02, frente a 2,0–2,4 de las casas mejor calificadas (GAD3
2,43) y 1,52 de mediana; por debajo sólo quedan las casas sin elecciones (0,92), Winston (0,67) y el CIS (0,61).
Sin descuento, su último sondeo es el vigésimo de los 31 de la tabla, pese a tener la muestra mayor. Lo que más
moverá ese factor es su error del 29-N, que entra en su rating como evidencia cuando se carguen los resultados. Un
factor fijo de método (por ejemplo ×0,5) fue la alternativa ofrecida; Luis la descartó el 1-12 («Vale, sigue así,
sin factor adicional»).

Decisión posterior de Luis (2026-12-01, antes de desplegar): el trabajo de campo de SW Demoscopia baja de 1 a 0, 8
puntos de 80. Recalculando los ratings de `es` en memoria, sin guardar, su rating pasa de 25,49 a 22,18 y su
factor de 1,02 a 0,90, el mismo que el de las casas sin elecciones, porque con ese rating pasa a ser la mediana de
la tabla, que es el tope de la calidad previa (el detalle, en `docs/analisis-2026-09/metodo-20-campo.md`). Aquí
se había escrito que bajarle más la rúbrica apenas movería el factor, con un suelo en 0,92: era una estimación
mía y quedó corta. Es un cambio de `data/pollsters-quality.csv`, no de código; sus `catalogues` y `ratings` de
los 18 ámbitos se lanzaron ese mismo día y la base guarda ya esas cifras.

Qué cambia:

- `mtpy/lib/mtypes.py`: `MTYPE_WEIGHTS = {}` y su comentario. La maquinaria se queda (el parámetro
  `mtype_weights` de `Forecaster` y `Simulator`, la columna `weight_mtype` de la serie y de la parte publicada, la
  columna «Método» del ejemplo, la frase del perfil de la casa y la del detalle del sondeo): con el diccionario
  vacío todos los sondeos llevan 1 y nada de eso se pinta.
- `STUDY_DROP_MTYPES` nombra `ivr` de forma expresa: los estudios del rebaño y del voto oculto se registraron sin
  llamadas automáticas y siguen así, haga lo que haga el promedio.
- Textos de `/metodo/promedio` (el punto «Damos menos peso a los sondeos por llamadas automáticas», la frase del
  descuento fijo, la de la columna «Método», la nota técnica del factor y la mención en la nota de los efectos de
  casa) y de `/metodo/rating` («con el peso reducido»): dejan de hablar de un descuento y dicen que esos sondeos
  entran en el promedio y que su método cuenta en la calidad previa de la casa. Textos de partida míos. Tras la revisión de Luis del 2026-12-01 ni siquiera eso:
  las dos páginas no nombran las llamadas automáticas (ver «Web y textos»).
- `docs/web/contrato.md` y `deploy/README.md`, donde dan el 0,13, y los tests que lo fijan.

### Validación

1. **Backtest de la candidata**: la configuración por defecto frente a la misma con el interruptor encendido, en
   los ámbitos con backtest (generales y autonómicas, 94 casos hoy; al ejecutarlo fueron 195: 28 de generales y
   167 de autonómicas), a carpetas fuera de `backtest/results`, y
   `backtest/compare_results.py` entre las dos.
2. **Regla de aceptación** (propuesta mía): pasa a ser el valor por defecto si, en generales y en autonómicas por
   separado, ninguna de las métricas de la comparación (MAE, CRPS, Brier, cobertura) empeora más del 2%, que es el
   ruido que venimos aceptando. No se le pide mejorar: es una regla de estructura, como la de las entregas
   solapadas en los efectos de casa. Si alguna empeora más, el interruptor se queda apagado y las cifras van a
   Luis.
3. **Comprobación en vivo y tabla de cambios**: el 23-N de `es` con la regla (cabecera, pesos de SW, SocioMétrica,
   40dB y CIS, parte de los sondeos de más de 10 días de campo) frente a las cifras de este documento; y, para
   cada ámbito publicado, la cifra de cada partido del último promedio con la regla y sin ella (promedio del
   último día y prolongación), en memoria y sin publicar nada. No lleva umbral: es lo que Luis mira antes de dar
   el visto bueno a la publicación.
4. Cuando estén cargados los resultados del 29-N, esa elección entra en el backtest y es la que más trackings
   acumulados tiene: repetir la comparación con ella dentro. No es condición para encender la regla.

Backtest desechable del 30-11 (generales, 28 casos, 5 elecciones y 6 horizontes; la regla parcheada en memoria
con `field_backtest.py`, las tres ejecuciones con el mismo código y la misma base, tablas en el scratchpad de la
sesión). Diferencia frente a hoy:

| Métrica | Hoy | Sólo el peso | Peso y posición |
|---|---:|---:|---:|
| MAE de voto (puntos) | 2,3729 | 2,3707 (−0,1%) | 2,3826 (+0,4%) |
| CRPS de escaños | 7,2765 | 7,2934 (+0,2%) | 7,2948 (+0,3%) |
| Brier de mayorías | 0,0809 | 0,0814 (+0,6%) | 0,0804 (−0,6%) |
| Cobertura del 95% | 0,8560 | 0,8560 (0,0%) | 0,8631 (+0,8%) |

Las dos quedan dentro del ruido. «Sólo el peso» cumpliría la regla de aceptación en generales (faltan las
autonómicas y hacerlo con el código de verdad); «peso y posición» no mejora nada que justifique construirla.

### Documentación

- `docs/analisis-2026-09/metodo-20-campo.md` (el método, las cifras de este documento y las del backtest).
- `deploy/README.md` y `backtest/README.md` donde describen el promedio y sus opciones; `docs/web/contrato.md`.
- Docstrings de lo que cambia.

### Publicación (sólo con el visto bueno de Luis, nada de esto lo hace el constructor por su cuenta)

Commit; backtest de referencia de todos los ámbitos y `backtest push` (procedimiento «Tras un cambio del modelo»
de `deploy/README.md`); despliegue; devolver a SW Demoscopia su `mtype = 'ivr'` en la base (sólo tras desplegar: el código desplegado
todavía excluye ese tipo; con el nuevo sólo cambia su etiqueta y que los estudios la dejen fuera);
`compute` y `publish` de los ámbitos; qué se hace con la serie publicada del 29-N.

## Decisiones mías

Luis las tuvo delante, una a una, al aprobar el diseño el 2026-11-30 («el resto aprobado»). Siguen siendo
propuestas mías que él aceptó, no ideas suyas; los textos públicos de partida quedan para que los corrija al
verlos escritos.

- **Regla general, sin lista de trackings**: se aplica a todos los sondeos por sus días de campo. Luis prefirió
  antes una regla general con backtest; aquí no lo ha dicho expresamente.
- **Reparto uniforme** entre los días de campo. Con los incrementos de muestra de las entregas anteriores de una
  serie se podría afinar (SocioMétrica hizo el 59% de sus entrevistas en los últimos 29 de sus 84 días: su
  cercanía sería 0,22 en vez de 0,10), a cambio de detectar series y de casos raros. Fuera.
- **El ancho de banda no lee los días de campo.**
- **Interruptor en `reg_params`**, apagado al nacer y encendido por defecto sólo tras el backtest.
- **Dos fases en un plan**: si la regla de aceptación se cumple, el constructor sigue con la fase 2 sin parar;
  nada sale del árbol de trabajo hasta que Luis haga commit y despliegue.
- **La candidata se valida contra los históricos guardados** (previos de los efectos de casa, deriva), calculados
  con la cercanía de hoy.
- **La tabla de cambios por ámbito no lleva umbral**: se informa.
- **Regla de aceptación**: dentro del ±2% en generales y en autonómicas, sin exigir mejora.
- **`ivr` sin descuento**: quitarlo lo decidió Luis (2026-12-01); son míos leer «menos quality de alguna manera»
  como lo que ya hace el rating, dejar la maquinaria del factor con el diccionario vacío, que los estudios sigan
  sin llamadas automáticas, y los textos.
- **La web sólo cambia textos**; los dos textos de partida son míos.
- **La regresión del sesgo del `Computer` y los ratings no se tocan.**
- **Número de método**: 20.

## Pruebas

Con TDD, cada una vista fallar antes del código:

- Núcleo: sin días de campo, los pesos son los de hoy; con todos a 1, idénticos; con 3 días, la media de las tres
  campanas desplazadas; a igual fecha, más días de campo dan menos cercanía cuando el día estimado es el último
  de campo; los anchos (`get_bw_isj`, `get_bw_adaptive`) no cambian al darlos; errores con longitud distinta de
  `nobs`, valores menores que 1 o más de una variable.
- Estimador: los recibe, los valida y ajusta con ellos; sin ellos, el resultado de hoy.
- Modelo: interruptor apagado = resultado de hoy; encendido, un sondeo de campo largo pesa menos que el mismo
  sondeo con un día de campo; `weights_at` cumple el invariante (cercanía = media de la campana publicada sobre
  los días de campo) y no cambia `kernel` ni `stats.bandwidth`; sondeos sin fecha de inicio cuentan como un día.
- Backtest y `tune`: la configuración acepta la clave nueva y rechaza un valor que no sea booleano.
- Publicación: la parte `weights` conserva sus columnas; las cifras de `weight_kernel` salen de `weights_at`.
- Web: los textos nuevos están donde deben y pasan `assert_public_wording`; las pruebas de las páginas y del
  ejemplo de pesos siguen en verde.
- La suite entera al final (hoy: 2926 pasan, 81 se saltan y falla una que ya fallaba antes,
  `tests/test_pages.py::test_shy_page_structure_and_wording`, que depende de la fecha).

## Lo que queda al constructor

Los nombres (en inglés) del parámetro del núcleo y del interruptor; cómo vectorizar la media de la campana (la
prueba desechable recorre las longitudes distintas y tarda lo mismo que hoy); el sitio exacto de cada texto en las
plantillas; el orden de las tareas.
