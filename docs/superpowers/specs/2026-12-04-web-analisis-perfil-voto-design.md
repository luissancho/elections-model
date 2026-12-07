# Web, Análisis: «Quién votó a quién el 29-N» (`/analisis/perfil-voto`)

Fecha: 2026-12-04. Estado: **revisada por el constructor y APROBADA por Luis el 2026-12-04**. Sexto estudio de la sección «Análisis».
Repite el patrón de construcción de los anteriores (paquete en `mtpy/lib/studies/`, parámetros en `data/`, estudio
publicado y página propia), con una diferencia: su entrada no son las partes del bundle sino los microdatos de una
encuesta, que sólo están en el portátil.

## Intención

Luis quiere publicar un estudio hecho con los microdatos de la encuesta preelectoral del CIS para las generales del
29-11-2026 (estudio 3584, campo del 7 al 30 de octubre, 45.074 entrevistas), con dos piezas encadenadas:

1. Estimar el resultado de las elecciones a partir de la intención de voto, «cocinándola» con pesos basados en el
   recuerdo de voto y lo que haga falta.
2. Medir, variable a variable y con todas a la vez, qué se asocia con el voto a cada partido y bloque (edad, estudios,
   renta y las demás disponibles), con su estadística completa: regresiones, contraste de la hipótesis nula, p-valor,
   factor de riesgo, error estándar.

El lector se lleva tres cosas: que la muestra del CIS estaba muy descompensada y su estimación corrige menos de la mitad
de lo que corrige el recuerdo de voto; que una cocina clásica con esos mismos datos acierta el margen entre bloques
(con un límite: reparte mal la derecha); y quién votó a cada partido, con las creencias que se caen al descontar las
demás variables.

## Lo que dicen los datos (prueba desechable del 2026-12-04)

Scripts `cook.py`, `adjust.py` y `assoc.py` en el scratchpad de la sesión (no se conservan: el constructor parte de
esta spec, no de ellos). Resultados del 29-N provisionales (`files/29N-provisional/tablas/`).

| | PP | PSOE | VOX | FA | PSOE − PP | Error del margen izquierda − derecha |
|---|---|---|---|---|---|---|
| Resultado del 29-N | 33,0 | 28,9 | 16,1 | 6,7 | −4,1 | — |
| Estimación publicada por el CIS | 25,5 | 33,3 | 18,4 | 6,9 | +7,8 | +10,7 |
| Microdatos con los pesos del CIS (`PESO`) | 22,0 | 35,8 | 17,6 | 7,4 | +13,8 | +18,1 |
| Calibrado por recuerdo de 2023 | 26,5 | 28,6 | 21,9 | 6,6 | +2,1 | +0,7 |

Las dos filas de los microdatos, con la participación de M5 y los indecisos de M6. Bloques del `vs` de la elección
(Izquierda = PSOE, FA, UP; Derecha = PP, VOX, SALF; margen real −14,7). FA del CIS = Frente Amplio 4,7 + Compromís: Front
Valencià 1,6 + UPC 0,4 + Ara Més-Front Ampli 0,2, las mismas listas que suma el resultado (6,74). El margen del CIS
publicado es aproximado: da a Podemos 1,1 y, aparte, «ERC-Podemos» 3,1 en Cataluña, que no se puede separar.

- La muestra: el 33,9 % recuerda haber votado al PSOE en 2023 (fue el 22,3 % del censo residente); el 19,2 % al PP
  (23,4 %); sólo el 9,0 % dice que se abstuvo (29,0 %).
- Calibrar por provincia o por comunidad, y la regla de participación, mueven décimas. Repartir a los indecisos
  (simpatía, probabilidad de votar a cada partido, cercanía) frente a descartarlos lleva el error del margen de −1,8
  a +0,7.
- La suma de PP y VOX sale bien (48,4 frente a 49,1); el reparto entre los dos, no (PP −6,5, VOX +5,8).
- Los pesos calibrados dejan la muestra efectiva en unas 15.000 entrevistas (efecto de diseño 2,85; con `PESO`, 1,88).
- Un segundo ajuste, al resultado del 29-N por provincia, reproduce el resultado sin perder muestra efectiva. Cambia los
  porcentajes de voto por grupo (VOX entre los de 18–24: 28,8 % → 22,7 %) y casi nada las razones de probabilidades
  (mujeres frente a hombres en VOX: 0,61 → 0,60).
- Regresiones sobre unos 37.000 votantes con todas las variables: de 216 coeficientes, 106 aguantan Bonferroni en la
  multivariable y 19 que eran claros a solas dejan de serlo al ajustar (mujeres y PP 1,18 → 1,03; hogares de más de
  5.000 € y PSOE 0,73 → 0,97; municipio grande y PP).

Todas las cifras de la página se calculan al publicar; las de arriba sólo orientan el diseño.

## Decisiones de Luis (brainstorm del 2026-12-04)

1. El estudio es **para publicarlo** en Demoscopio.
2. Los microdatos brutos van enteros a `files/cis/3584/` (ignorada por git, sin tocar `.gitignore`); en `data/` sólo
   una **síntesis con lo necesario** para el estudio.
3. Cocina **A: calibrar los pesos** por recuerdo de voto (no MRP, no reproducir el modelo del CIS).
4. Las correlaciones se hacen con los **pesos ajustados al resultado del 29-N**; la estimación «a ciegas» se publica
   aparte, con su error.
5. **Regresión multivariable** además de la de cada variable a solas, para descartar variables de confusión.
6. **Tres preguntas**: (1) por qué falla el CIS con el método Tezanos-Alaminos; (2) nuestra cocina; (3) quién votó a
   cada partido. Lo que la cocina no arregla (PP corto, VOX largo) va como **nota dentro de la 2**, no como pregunta.

## Decisiones mías (Luis las corrige al leer esta spec)

- M1. Título «Quién votó a quién el 29-N», URL `/analisis/perfil-voto`, slug del estudio `perfil-voto`, paquete
  `mtpy/lib/studies/profile/`.
- M2. Una sola página: las dos mitades comparten los pesos y la segunda necesita a la primera para explicarse.
- M3. Estudio **fijo, no `live`**: se calcula sobre este fichero y se rehace a mano cuando cambie una entrada (el
  resultado definitivo del 29-N).
- M4. La síntesis es **un CSV por entrevistado** con los códigos originales del CIS de las columnas necesarias
  (`data/perfil-voto/respondents.csv`, unos 3–4 MB), no tablas ya calculadas: las regresiones necesitan el dato
  individual y así el cálculo entero es reproducible desde el repositorio. El aviso legal del CIS permite la
  reutilización, también de los datos en bruto, citando «Origen de los datos: Centro de Investigaciones Sociológicas».
- M5. Regla de participación: cuentan los que se dan **9 ó 10** sobre 10 de probabilidad de ir a votar.
- M6. Indecisos («no sabe», «no contesta»), en este orden: partido de simpatía (`VOTOSIMG`); el partido al que dan la
  probabilidad más alta (`PROBPARTIDOS_n`), si es única y de 6 o más; partido más cercano (`CERCANIAR`). Los que sigan
  sin partido quedan fuera. El voto alternativo no sirve: el CIS sólo lo preguntó a quien ya nombraba un partido.
- M7. Calibración por recuerdo **por provincia**, contra el voto de 2023. Casillas: cada partido con sigla y «otros»
  (con el voto en blanco y el nulo). Las casillas con menos de 25 entrevistas o sin resultado en 2023 se juntan con
  «otros». Los que se abstuvieron en 2023, los que no tenían edad o derecho de voto y los que no recuerdan o no
  contestan conservan su peso, y las demás casillas se reparten el resto. (Cambio pedido por Luis el 2026-12-04, tras
  revisar la cocina: con «no votó» como casilla, los abstencionistas recordados pesaban ×2,95 y daban a Vox la cuarta
  parte de su voto.) Factores
  acotados entre 0,2 y 5: cuando una cota actúa, esa casilla se queda en la cota y las demás se vuelven a ajustar hasta
  cuadrar; la página dice en cuántas casillas pasó.
- M8. Ajuste al 29-N por provincia y partido; casillas con menos de 15 entrevistas, con «otros».
- M9. Variables de los perfiles: sexo, edad (7 tramos), estudios, ingresos del hogar, religiosidad, situación laboral,
  clase social subjetiva, tamaño de municipio, estado civil y nacido en España o fuera. La **ideología (1–10) queda
  fuera de la regresión** (casi equivale al voto) y se enseña aparte, como dato descriptivo.
- M10. Voto analizado: PP, PSOE, VOX, FA, Izquierda y Derecha (los bloques del `vs` de la elección en
  `data/params.json`). Los demás partidos tienen muy pocas entrevistas para un perfil.
- M11. Corrección por comparaciones múltiples: **Holm**, una familia por capa (a solas y multivariable) con todos los
  coeficientes de las variables de M9 para los seis votos; los de la comunidad, que sólo ajustan, no cuentan. La página
  marca los que la pasan. «Lo que parece y no es» = pasa Holm a solas y su p-valor sin corregir en la multivariable es
  de 0,05 o más.
- M12. «Factor de riesgo» se da de dos formas: **riesgo relativo** (porcentaje del grupo entre el del grupo de
  referencia), que es lo que entiende el lector, y **razón de probabilidades** (la de la regresión).
- M13. La estadística completa va en «Ver los datos» y en la descarga; el cuerpo enseña porcentajes y efectos.
- M14. Del método del CIS la página dice **sólo lo documentado y lo medible** (ver «Hechos del contexto»); no explica
  el modelo por dentro ni dice «falla por esto».
- M15. La estimación propia incluye escaños (D'Hondt por provincia con el umbral del 3 %, con el código que ya reparte
  escaños en el proyecto), sólo el total nacional por partido, junto a la horquilla que publicó el CIS.
- M16. El hilo de X se escribe después, a partir de la página; no es parte de esta spec.
- M17. Antes de construir la página, una **maqueta** con cifras reales que Luis aprueba (como en los estudios
  anteriores).

## Hechos del contexto

- Microdatos: `files/cis/3584/csv/3584_num.csv` (códigos) y `3584_etiq.csv` (etiquetas), separador `;`, UTF-8 con BOM,
  decimales con coma, 186 columnas con cabecera «`NOMBRE: descripción`». Libro de códigos, cuestionario y ficha técnica
  en la misma carpeta (`codigo3584.pdf`, `cues3584.pdf`, `FT3584.pdf`). Es un **avance** de los microdatos (CIS,
  23-11-2026).
- Variables de voto: `INTENCIONGR`, `INTENCIONGALTERR`, `VOTOSIMG`, `CERCANIAR` (recodificadas), `PROBVOTO` (0–10),
  `PROBPARTIDOS_n` (0–10 por partido), `RECUERDO` (participación + recuerdo de 2023), pesos `PESO`, `PESOCCAA`,
  `PESOPROV`. `PROV` y `CCAA` llevan los códigos del INE, los de `data/es-provinces.csv`.
- Candidaturas del CIS → siglas del modelo (como en la carga de sondeos): Frente Amplio, Ara Més-Front Ampli,
  Compromís: Front Valencià y UPC (la lista canaria «NC-BC, PODEMOS, IU, SUMAR», que el resultado cuenta en FA) → FA;
  UPN-PP → PP; Podemos → UP; en el recuerdo, UPN → PP.
- Bloques de la elección (`vs` de `data/params.json`): Derecha = PP, VOX, SALF; Izquierda = PSOE, SUMAR, FA, FV, UP.
  AA no está en ninguno.
- Estimación publicada por el CIS: tabla de la nota `3584_estimacion` (voto por candidatura y horquillas de escaños
  P5–P95: PSOE 134–143, PP 98–106, VOX 57–65…). Se guarda una copia de la nota y del informe técnico en
  `files/cis/3584/` y sus cifras van en `params.json`.
- Resultados de 2023 por provincia: `data/infoelectoral/es/PROV_02_202307_1.xlsx`, con
  `mtpy.lib.studies.cera.data.read_results`. Resultados del 29-N: las partes publicadas de la elección
  (`results`, `districts`), provisionales hasta que Interior publique el fichero definitivo.
- Lo que el CIS documenta de su estimación: la nota de estimación del estudio (`3584_estimacion`) da voto directo,
  estimación y horquillas de escaños, sin método de voto. El informe técnico (`3584_informetecnico_estimacion`, 125
  páginas, Alaminos y Alaminos-Fernández) describe cómo se **resume** una colección de «escenarios» (estimadores
  robustos, bootstrap, análisis composicional) pero no cómo se construye cada escenario a partir de las entrevistas; no
  nombra el recuerdo de voto más que en la bibliografía, donde cita un trabajo de los autores contra su uso como
  ponderación (Alaminos y Alaminos-Fernández, 2025a). No es reproducible con lo publicado.
- Reglas de redacción pública de Luis: nosotros y firma, «sólo» con tilde, «encuestadora» o «casa», todo a la vista,
  notas sólo para expertos, niveles sin decimales de más.

## Objetivos

- Una estimación propia del 29-N con los microdatos, con cada paso de la cocina a la vista y cuánto mueve.
- La comparación de cuatro cifras por partido: resultado, CIS publicado, pesos del CIS, nuestra cocina.
- Los perfiles del voto a PP, PSOE, VOX, FA, Izquierda y Derecha, variable a variable y ajustados.
- Tablas completas y descargables, y un cálculo reproducible desde el repositorio.

## No objetivos

- Reproducir el modelo Inercia–Incertidumbre del CIS.
- Estimar por provincia con un modelo (MRP) o publicar estimaciones provinciales de voto.
- El barómetro de noviembre (3587): no tiene microdatos publicados.
- Perfiles de los partidos pequeños, o de la abstención.
- El hilo de X.

## Anti-objetivos

- Presentar la intención cocinada como si fuera el voto real de cada entrevistado sin decirlo: la página explica que el
  voto de cada persona es el que declaró en octubre, repesado para que el conjunto reproduzca el resultado.
- Lenguaje causal («la religión hace votar a…»): son asociaciones.
- Afirmar intenciones del CIS, o cómo funciona su modelo, más allá de lo documentado.
- Dar por hallazgo lo que no pasa la corrección por comparaciones múltiples.
- Errores estándar que aparenten más precisión de la que hay: se calculan con los pesos finales (varianza robusta) y
  la página dice que no incluyen la incertidumbre de la propia cocina.

## Enfoques considerados

- **A. Calibrar los pesos por recuerdo de voto (elegido por Luis).** Cada paso se explica en una frase y se puede
  enseñar cuánto mueve. Límite: pocas entrevistas en las provincias pequeñas.
- **B. Modelo con postestratificación (MRP).** Mejores cifras por provincia, pero mucho más trabajo, necesita la
  población por celdas y es una caja negra para el lector.
- **C. Reproducir la cocina del CIS.** Descartado: es otro estudio y lo publicado no basta para reproducirla.

Para los perfiles: pesos de la cocina tal cual (más simple, pero con VOX inflado y PP corto) o **ajustados al 29-N
(elegido por Luis)**.

## D1. La síntesis (`data/perfil-voto/`)

- `respondents.csv`: una fila por entrevista, con `REGISTRO`, `CCAA`, `PROV`, `TAMUNI`, `SEXO`, `EDADEXACTA`,
  `PAISNAC`, `PROBVOTO`, `INTENCIONGR`, `INTENCIONGALTERR`, `VOTOSIMG`, `CERCANIAR`, los `PROBPARTIDOS_n` de los
  partidos con sigla en el modelo, `RECUERDO`, `ESCIDEOL`, `ESTUDIOS`, `RELIGION`, `ECIVIL`, `SITLAB`, `INGRESHOG`,
  `CLASESUB` y `PESO`. Códigos originales del CIS, sin pesos ni votos derivados.
- `params.json`: estudio y fecha de campo, elección, mapa de códigos del CIS a siglas (voto y recuerdo), reglas de la
  cocina (M5–M8), variables con sus categorías, agrupaciones y categoría de referencia (M9), votos analizados (M10),
  nivel de significación y corrección (M11), y la estimación publicada por el CIS (voto y horquilla de escaños).
- La escribe una acción de carga **sólo en el portátil**, como `load majority`, que lee `files/cis/3584/csv/` y falla
  con un mensaje claro si no está. `data/README.md` documenta los dos ficheros y la cita de origen.

## D2. El cálculo (`mtpy/lib/studies/profile/`)

1. **Muestra frente al país**: recuerdo de 2023 con `PESO` frente al resultado de 2023 sobre el censo residente
   (partidos, otros, abstención), nacional.
2. **Cocina**: calibración por recuerdo (M7) → participación (M5) → indecisos (M6) → voto estimado sobre voto válido
   (partidos y blanco), nacional, y escaños (M15). Se guarda la estimación tras cada paso, para la tabla «cuánto mueve
   cada paso», y la de `PESO` sin cocinar.
3. **Error** frente al 29-N: por partido, margen PSOE − PP y margen izquierda − derecha, para las cuatro versiones; y
   el sesgo y el error medio por provincia de PP, PSOE y VOX (nota de la pregunta 2).
4. **Pesos de los perfiles**: ajuste al 29-N (M8) sobre los votantes con partido.
5. **Perfiles**, para cada voto de M10 y cada variable de M9: porcentaje de voto por categoría con su error estándar e
   intervalo; contraste de independencia con corrección por diseño; riesgo relativo y razón de probabilidades frente a
   la categoría de referencia, a solas y en la multivariable (logística con todas las variables y la comunidad,
   varianza robusta), con error estándar, intervalo al 95 %, p-valor y p-valor corregido (M11). Y la lista «lo que
   parece y no es»: asociaciones que pasan la corrección a solas y no son significativas ajustadas.
6. **Ideología**: porcentaje de voto por posición de la escala, descriptivo.

Los que no contestan a una variable quedan fuera de esa variable a solas y de la multivariable; la página da cuántos.

## D3. Publicación

Estudio `perfil-voto` en `bundle.STUDIES`, no `live`. Partes: `meta` (fuente, fechas, tamaños, provisionalidad),
`sample`, `estimate` (versiones, pasos, errores, escaños), `profiles` (una fila por voto × variable × categoría) e
`ideology`. CSV descargable de `profiles` y de `estimate`.

## D4. La página

```
Quién votó a quién el 29-N
Entradilla · firma · Origen de los datos: Centro de Investigaciones Sociológicas

1. ¿Por qué falló el CIS?
   La muestra frente al país (recuerdo de 2023 frente al resultado de 2023)
   PSOE − PP en cuatro versiones: pesos del CIS · CIS publicado · nuestra cocina · resultado
   Lo que el CIS documenta de su método y lo que no (M14)

2. ¿Qué da una cocina por recuerdo de voto?
   Tabla: Resultado · CIS publicado · Pesos del CIS · Nuestra cocina (voto y escaños)
   Paso a paso: cuánto mueve cada paso
   Nota: lo que no arregla (PP corto y VOX largo; campo un mes antes)

3. ¿Quién votó a cada partido?
   Selector: PP · PSOE · VOX · FA · Izquierda · Derecha
   Por variable: % de voto en cada grupo
   Efecto a solas frente a efecto ajustado, con su intervalo
   Lo que parece y no es

Cómo lo hemos hecho · Ver los datos · Descargar
```

Veredictos y textos condicionados a las cifras calculadas, como en los estudios anteriores; con escrutinio
provisional, la página lo dice. Enlace desde el índice de Análisis y desde «El sesgo del CIS de Tezanos».

## Lo que queda al constructor

Forma de los gráficos y de los módulos, nombres internos, redondeos de las partes, y el detalle de la varianza por
diseño, siempre que cumpla los anti-objetivos. Identificadores en inglés neutro; textos públicos en español.

## Pruebas (mínimas)

- La cocina sobre una muestra sintética pequeña con resultado conocido: sin cotas activas, la calibración reproduce el
  recuerdo objetivo y el ajuste final el resultado; con una cota activa, el factor se queda en ella y las demás casillas
  cuadran; las casillas pequeñas se juntan.
- El orden de reparto de los indecisos.
- Una regresión sobre datos sintéticos con un efecto conocido y una variable de confusión: a solas aparece, ajustada
  desaparece.
- La página: estructura, veredictos condicionados y redacción pública (`assert_public_wording`).

## Maqueta

Maqueta: `2026-12-04-web-analisis-perfil-voto-mockup.html`, con las cifras reales (resultado provisional). Luis la
aprobó el 2026-12-04 sin cambios. La página se construye igual que la maqueta: estructura, textos y reglas.

- **Veredictos y tonos.** Pregunta 1: «CORRIGE POCO» (rojo) si el CIS corrige menos de la mitad de lo que corrige el
  recuerdo en PSOE − PP; «CORRIGE A MEDIAS» (naranja) por debajo del 90 %; «CORRIGE COMO EL RECUERDO» (verde) en otro
  caso. Pregunta 2: «ACIERTA LOS BLOQUES» (naranja) si el error del margen entre bloques de la cocina es menor de 1,5
  puntos en valor absoluto; «SE ACERCA MÁS» si es menor que el de la estimación publicada; «NO MEJORA» (rojo) en otro
  caso; «Y acierta» o «Pero no acierta quién gana» según el signo de PSOE − PP. Pregunta 3 (azul): las tres variables
  con más efectos que pasan la corrección con todas las variables a la vez.
- **Firma.** «Por Luis Sancho · @luis_sancho» visible bajo el subtítulo, y la línea del origen de los datos aparte.
- **Gráficos.** HTML y CSS, sin ECharts. Pregunta 3: diez recuadros en una columna, razón de probabilidades en escala
  logarítmica, riesgo relativo sólo en «Ver los datos»; recuadro «Lo más marcado» con los cuatro efectos ajustados más
  fuertes, uno por variable.
- **Nombres públicos.** «Ingresos del hogar al mes» (comprobado en el cuestionario: pregunta C9, ingresos netos del
  hogar cada mes), «Clase social, según cada uno», «País de nacimiento», «No votó», «Otros, blanco y nulo». «VOX» en
  tablas y selector, «Vox» en el texto.
- **Agrupaciones.** «Sin estudios o primaria», jubilados con pensionistas, parados juntos, separados con divorciados,
  «Otra situación» aparte.
- **Ideología de los bloques.** Suma de sus partidos en cada posición.
- **Método.** Se nombran el ji cuadrado con la corrección de Rao-Scott y los errores estándar robustos, y se dice que
  no recogen los estratos ni los conglomerados.
- **Fuente del CIS.** El enlace va a la portada del CIS.
- **Sin comprobar en la maqueta:** las fuentes web y los colores de los partidos; la página usa los del sitio.

## Cierre

**Lo que existe** (rama `analisis-perfil-voto`, sin fusionar, sin publicar y sin desplegar):

- La síntesis `data/perfil-voto/` y su carga (`load respondents`).
- El cálculo en `mtpy/lib/studies/profile/` (`data`, `weights`, `estimate`, `stats`, `study`).
- La publicación en `mtpy/lib/publish/profile.py`: seis partes y dos CSV; estudio fijo, fuera de la tarea diaria.
- La página `/analisis/perfil-voto` (`mtpy/lib/pages/profile.py`, plantilla, módulo JS y estilos), enlazada desde el
  índice de Análisis y desde «El sesgo del CIS de Tezanos».

**Cifras con los datos reales** (resultado provisional): cocina PP 26,58 · PSOE 28,16 · VOX 21,58 · FA 6,63; escaños
PSOE 118, PP 110, VOX 83, FA 11; error del margen Izquierda − Derecha: +17,60 con los pesos del CIS, +10,75 el CIS
publicado (aproximado) y +0,44 la cocina; 240 coeficientes, 122 pasan Holm a solas, 65 con todas las variables y 23
se desvanecen. La maqueta lleva las cifras de antes del arreglo de UPN (PP 26,48, error +0,54).

**Decisiones tomadas al construir:**

- El error estándar de la regresión es el sándwich de encuesta (los pesos al cuadrado en el centro): el de statsmodels
  con `freq_weights` sale un 20 % corto.
- Las filas en una casilla sin objetivo positivo conservan su peso en la calibración.
- Tras el ajuste al 29-N, un factor por provincia lleva cada una a su parte del voto a candidaturas: los pesos de los
  perfiles reproducen el reparto del voto a candidaturas, no el porcentaje sobre voto válido.
- Los votos de UPN en 2023 van a la casilla del PP del recuerdo (`recall_codes.aliases`), como quienes recuerdan
  haber votado a UPN.
- Los escaños se reparten con `Simulator.alloc_seats` y el umbral del 3 % sobre el voto válido estimado de la provincia.

**Sin verificar:**

- Los colores de los partidos frente al catálogo publicado (en local, el catálogo de pruebas).
- La descarga de las imágenes de las tarjetas (los botones están y el nombre del fichero cambia con el voto).
- Los hechos de M14 frente a los PDF del CIS, que no están en `files/cis/3584/`.
- Que la imagen de ECS lleve `data/perfil-voto/`.
- Los errores estándar no recogen los estratos ni los conglomerados del CIS.

**Lista de Luis:**

- Decidir dos textos que la revisión final cuestiona: «El voto de cada persona sigue siendo el que declaró en octubre»
  (5.520 indecisos reciben partido por simpatía, probabilidad o cercanía) y el paréntesis del subtítulo, que atribuye
  toda la diferencia a la cocina cuando la versión de los pesos del CIS lleva la misma participación y los mismos
  indecisos.
- Decidir si la cercanía a Sumar, IU, Compromís, Comuns, Más Madrid, CHA, MÉS y Unidas Podemos cuenta para FA (47
  indecisos, una décima de FA; hoy van a «otros»).
- Decidir si la fuente del resultado provisional del 29-N se llama «Infoelectoral».
- Revisar el resto de textos.
- Guardar la nota de la estimación y el informe técnico del CIS en `files/cis/3584/`.
- Fusionar en `dev`, publicar en S3 (`publish` con `what: study`, `study: perfil-voto`) y desplegar la imagen.
- Rehacer con el escrutinio definitivo.

## Tras el escrutinio definitivo

Rehacer el estudio con el resultado definitivo del 29-N y, si el CIS publica los microdatos definitivos del 3584,
volver a escribir la síntesis.

## Revisión de la cocina (2026-12-04)

Pedida por Luis tras el cierre: otras reestimaciones del CIS daban al PP por delante. Cambio aplicado: la abstención
de 2023 deja de ser una casilla de la calibración (M7) y quien la recuerda conserva su peso. Cifras reales con el
cambio (provisional): cocina PP 27,51 · PSOE 28,54 · Vox 20,17 · FA 6,93; escaños PSOE 120, PP 112, Vox 75, FA 13;
error del margen Izquierda − Derecha +1,97 (antes +0,44), con lo que el veredicto de la pregunta 2 pasa de «ACIERTA
LOS BLOQUES» a «SE ACERCA MÁS». Las cifras de «Cierre» son las de antes del cambio.

Medido y no aplicado: el ajuste por estudios del `PESO` del CIS mueve un punto del PP al PSOE (sin él, PP 29,7 ·
PSOE 28,0 con la receta nacional); las tablas publicadas del CIS lo llevan. El PP por delante de otras reestimaciones
sólo se reproduce suponiendo que la izquierda de 2023 se moviliza un 80–85 %, cosa que el CIS no recoge y que el
resultado del 29-N no confirma (PSOE 28,88 con el 79,5 % de participación).
