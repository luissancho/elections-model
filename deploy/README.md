# Despliegue de la web (fases 0-2 y páginas desde los controladores)

Guía breve para construir y probar la imagen `elections-model`. Sustituye `<tag>` por la etiqueta que uses.
(Enmienda 2026-10-13, fase 6: la guía cubre ya las fases 0 a 6, incluido el despliegue en AWS ECS; el título se
conserva. El estado de cada fase está en `docs/superpowers/specs/2026-10-07-web-publicacion-design.md`.)

Índice:

1. "Fichero de configuración", "Construir la imagen" y "Arrancar el contenedor" (Docker en local).
2. "La web": nginx, páginas, API y base de datos; "Cómo añadir una página", "Desarrollo sin Docker" y
   "Comprobaciones de la infraestructura" (`nginx-check.sh`, `nginx-stale-check.sh`, `smoke.sh`, `check-api.sh`).
3. "Despliegue en ECS": qué debe existir en AWS, marcadores de las plantillas de `deploy/ecs/` y procedimiento.
4. "Comprobar S3" y "Si `check_s3` falla".
5. "Cargar los sondeos": el job `load` (qué hace y cuándo lanzarla, nombres descartados y `force`, ejemplos,
   parámetros, estados y resumen). Es el primer paso de la cadena `load`, `compute`, `publish`.
6. "Calcular las series y los ratings": el job `compute` (qué hace cada acción y cuándo lanzarla, ejemplos,
   parámetros, estados y resumen).
7. "Backtest del modelo": el job `backtest` (qué hace y cuándo lanzarlo, ejemplos, parámetros, estados y resumen),
   y "Afinar el promedio": el job `tune` (modos, acciones, ejemplos y la ruta de `config` en ECS).
8. "Publicar": qué hace cada acción y cuándo lanzarla (tabla y rutina por situación), ejemplos, parámetros,
   estados, relleno retroactivo, análisis de casas, elecciones pasadas, backtest, estudios (el del voto CERA y su
   registro), publicar en local, en S3 y "Jobs desde ECS", "Veda" (runbook del 23 de noviembre y ensayo), leer el
   manifest, retirada de un run y "Guarda LOREG".
9. "Ensayos de operación": carga, `point`/`unpublish`, congelación y copia de la base.
10. "Duraciones medidas": publicación, carga de sondeos, carga local, arranque de un worker y memoria del job.

## Fichero de configuración

- Toda la configuración (web, publicación y jobs) sale de `deploy/elections.env`: el usuario de PostgreSQL y
  las claves de AWS/S3 que ya usa el proyecto. Está ignorado por git y excluido de la imagen por
  `.dockerignore`; se inyecta en tiempo de ejecución con `--env-file`.
- Plantilla con todas las claves (valores vacíos): `.env.example` en la raíz del repositorio.
- `GUNICORN_WORKERS` fija los workers de gunicorn (4 si se deja vacío; `init.sh` lo exporta antes de arrancar
  supervisord). En ECS el entorno no sale de este fichero local sino de una copia en S3
  (`s3://<bucket>/elections.env`, ver "Despliegue en ECS"), con las mismas claves; la app escribe en S3 con las
  `AWS_KEY` y `AWS_SECRET` de ese fichero.
- El lanzador de jobs `deploy/ecs/job.py` (ver "Jobs desde ECS") lee de este mismo fichero sus claves `ECS_*`:
  clúster y servicio de ECS, familia de la definición de jobs y grupo de logs (`ECS_CLUSTER`, `ECS_SERVICE`,
  `ECS_TASK_FAMILY`, `ECS_LOG_GROUP`), la región (`AWS_REGION`) y, de forma opcional, las subredes, los grupos de
  seguridad y la IP pública (`ECS_SUBNETS`, `ECS_SECURITY_GROUPS`, `ECS_PUBLIC_IP`; vacías, toma la red del
  despliegue actual del servicio). Los contenedores las reciben también y no las usan. `ECS_ENV_FILE` apunta a otra
  ruta. Las credenciales de AWS del lanzador son las de la cadena normal de boto3 (el perfil de la CLI de AWS), no
  las de este fichero.

## Construir la imagen

Desde la raíz del repositorio:

```
docker build --platform linux/amd64 --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) -t elections-model:<tag> .
```

`GIT_COMMIT` queda en la imagen como variable de entorno: la imagen no lleva `.git`, así que la procedencia de lo
que se publica desde ella (`meta.commit`, el commit del pie de la web) sale de esa variable. Sin el argumento queda
vacía y los runs salen con `commit: null`.

La imagen copia el repositorio completo (`COPY . .`) salvo lo excluido en `.dockerignore`; `deploy/elections.env`,
`.git` y el material de claves nunca entran en ella. Servicios según variables de entorno: `APP_API` arranca
nginx + gunicorn, `APP_CRONTAB` arranca supercronic con `deploy/docker/crontab`, `APP_QUEUE` el worker;
`RUN_JOB` ejecuta un job y termina (con el código de salida del job). Sin `RUN_JOB` y sin ninguna de las tres
variables, `init.sh` imprime `Nothing to run: …` y sale con código 1.

## Arrancar el contenedor

```
docker run -d --restart unless-stopped -p 127.0.0.1:8042:8042 --env-file deploy/elections.env elections-model:<tag>
```

## La web

Dentro del contenedor, nginx (puerto 8042) sirve solo los recursos y hace de proxy del resto:

- `/dist/` → ficheros de `web/dist/` (`css`, `js`, `vendor`, `img`), con cabeceras de seguridad.
- `/favicon.ico` → `web/dist/img/favicon.ico` (caché de una semana), para los clientes que lo piden sin mirar la página.
  `/dist/vendor/` (ECharts, con la versión en el nombre, y desde la fase 7 las fuentes de `/dist/vendor/fonts/`)
  lleva caché de un año; el resto de `/dist/` (`.js`, `.css`) se revalida siempre. Un fichero que falta bajo `/dist/` da el 404 de nginx.
- `/` y `/api/` → gunicorn (`127.0.0.1:8000`) con `proxy_cache` de 60 s (zona `api_cache` en
  `/var/lib/nginx/api_cache`, cabecera `X-Cache`) y `limit_req` de 20 r/s por IP con ráfaga de 40
  (exceso: 429). Las páginas (`/`, `/{scope}`, `/elecciones`, `/casas`, `/metodo` y
  `/metodo/*`, más las redirecciones de las URL antiguas, `/{scope}/escanos` incluida) pasan por el mismo bloque que la API: también se cachean 60 s en nginx y cuentan para el mismo límite. La clave de caché es la de nginx por defecto
  (URI completa con la query string). Se probó una clave propia sobre `run`/`format` y se descartó: nginx
  y la API leen los nombres de los parámetros de forma distinta (codificación y mayúsculas), lo que
  permitía envenenar la caché. Los parámetros de más crean entradas, acotadas por `max_size=100m`,
  `inactive=10m` y `limit_req`.
- `/elecciones` (2026-11-11) tiene bloque propio, `location = /elecciones`: el mismo que `/` más
  `proxy_cache_background_update on` y `keepalive_timeout 0`. Con la copia caducada nginx responde con ella al
  instante (`X-Cache: STALE`) y la refresca por detrás, porque es la página que más ficheros lee del bundle (todas
  las elecciones pasadas). La copia servida tiene como mucho unos 10 minutos (`inactive=10m` borra la que nadie ha
  pedido en ese tiempo; entonces la visita espera al render). Sólo ella lo lleva: en el resto, una copia vieja
  enseñaría cifras anteriores a la última publicación. nginx retiene la conexión hasta que acaba el refresco, así que
  el bloque la cierra tras responder (`keepalive_timeout 0`): si no, la siguiente petición que el ALB mandara por ella
  haría cola. El bloque cubre `/elecciones?scope=…`; el detalle de una elección (`/elecciones/es/…`) va por `/`.
- `/healthz` → `200 ok`, sin pasar por Python. (Enmienda 2026-10-13, fase 6: también devuelve la cabecera
  `X-Client-IP` con la IP que nginx atribuye al cliente; `check-api.sh` la imprime y avisa si es privada.)

`nginx.conf` ya no tiene `root`, `index` ni `try_files`. Las páginas las renderiza Python: controladores de
`mtpy/controllers/` que heredan de `Page` y usan plantillas Jinja2 de `web/templates/`, con los datos del paquete
embebidos en la página (`initial-data`); el JS de `web/dist/js/pages/` solo dibuja los gráficos y hace un único `fetch`:
las simulaciones (`dist`) de la página del evento, que pide a `/api/v1` tras el primer dibujo (2026-11-04, por el peso).
Las rutas están en `pages.ROUTES` (`mtpy/lib/pages/common.py`), salvo `/`, que es el valor por defecto del router
(controlador `index`): `Router.handle` devuelve la primera que casa, así que las fijas van antes que `/{scope}`.

Mapa del sitio (enmienda 2026-10-13, fase 7; spec `docs/superpowers/specs/2026-10-13-web-fase-7-diseno-design.md`). Dos
familias de páginas:

- **De evento** (la próxima elección de un ámbito), bajo el código del ámbito del catálogo: `/{scope}` («Encuestas»,
  controlador `Promedios`, `promedios.html`, con `?region=`), que desde el 2026-11-04 junta Promedios y Escaños en
  una página por secciones con ancla (desde el 2026-11-13: `#promedio`, `#resultados` —el hemiciclo, los resultados
  y la calculadora—, `#escanos` —«Resultados por territorio» y, debajo, «Escaños que bailan»—, `#evolucion` y `#tabla`;
  `pages.EVENT_SECTIONS`). Acepta `?mode=` (`nowcast` o `forecast`) y `?run=`, pero desde la fase 7b no pinta un
  selector de modo: sin `?mode=`, `pages.default_mode(horizon)` muestra Elección (`forecast`) cuando el run mostrado
  está a 60 días o menos de su elección (`pages.run_horizon`: `event_date − as_of`; `pages.FORECAST_HORIZON`, desde el
  2026-10-25, porque convocada la elección la pregunta es el día de la votación) y Hoy (`nowcast`) más lejos; la
  congelación de la veda no elige el modo (las generales ya están dentro del plazo y una autonómica lejana sigue en
  Hoy), sólo la palabra «definitivo» y las fechas de los títulos; cada tarjeta de Inicio sigue el horizonte de su run;
  `?mode=` queda para enlaces y pruebas. Un código que no es del
  catálogo da 404 "Ámbito desconocido."; uno del catálogo sin pronóstico, 404 "Este ámbito no tiene pronóstico
  publicado".
- **Globales**, en el menú principal (`pages.PAGES`: Inicio, Histórico Errores, Ranking Encuestadoras, Método):
  `/` (Inicio, `Index`, `index.html`: los pronósticos publicados, uno por ámbito; desde el 2026-11-11 no lista las
  elecciones pasadas, que están en el histórico), `/elecciones` (Histórico Errores, `Elecciones`; con `?date=YYYY-MM-DD`, el detalle de una elección),
  `/casas` (Ranking Encuestadoras, `Casas`; con `?id=`, el perfil de una encuestadora) y `/metodo` (`Metodo`, `metodo.html`:
  introducción, índice de las cuatro preguntas, datos, publicación y limitaciones) con sus subpáginas
  `/metodo/promedio`, `/metodo/escanos`, `/metodo/rating` y `/metodo/backtest` (la precisión del modelo, antes
  `/modelo`). Donde el contenido depende del ámbito llevan `?scope=` (`es` por defecto).

Redirecciones 301 (`Page.redirect`, desde `Redirect.py` y, para `/?scope=`, desde `Index`; `cache-control: no-store`, sin cuerpo, conservando el resto de la query):
`/?scope=X` → `/X` (`/` sin `scope` es el Inicio); `/promedio` → `/X` (`/es` sin `scope`); `/X/escanos` →
`/X?…&seccion=resultados`, o `seccion=escanos` si trae `region`, y entonces la página, con JavaScript, baja a
esa sección, que abre con «Resultados por territorio» (`#districts`, donde caen también los enlaces y el formulario de su tabla) (404 si `X` no está publicado; el
`Location` nunca lleva `#`, así el navegador conserva el fragmento del enlace, como `#coalition=PP,VOX`, y la página
hace scroll a la sección de `seccion` y lo quita de la URL); `/escanos` va directo a ese mismo destino, sin encadenar dos 301;
`/X/circunscripciones` y `/X/circunscripciones/{circunscripción}` (la página aparte de «Escaños que bailan», retirada
el 2026-11-13; controlador `Circunscripciones`) → `/X?…#seat-odds` (su tarjeta, bajo la tabla del territorio), sin `partido`, `vista` ni `circunscripcion` (404
si `X` no está publicado); `/modelo` → `/metodo/backtest` (con `scope`, sin `mode` ni `run`). nginx no cachea los 301
(`proxy_cache_valid 200 60s`). La canonical de `/X` es `/X`, sin consulta, como la de todas las páginas.

Cabecera, barra de evento y filtro: la cabecera (`_header.html`) lleva el nombre del sitio y el menú, sin selectores.
Las páginas de evento añaden la barra de evento (`_event_bar.html`, contexto
`event_bar` de `common_context`): nombre del evento ("Elecciones generales" o "Elecciones autonómicas · {nombre}"),
fecha y días que faltan (Europe/Madrid), el índice de secciones (anclas de la misma página, `pages.EVENT_SECTIONS`) y, con un run fijado, el chip del run. Desde la fase 7b la barra no
lleva formulario: ni control Hoy / Elección ni el `<details>` que lo explicaba. El título dice "Estimación a {hoy}"
(Europe/Madrid) en modo Hoy con el último run y "Estimación del {run_at}" con un run fijado anterior; en modo
Elección, "Pronóstico para el {fecha}", "Pronóstico definitivo para el {fecha}" (congelado, último run) o "Pronóstico
publicado el {run_at}" (run fijado anterior) (`pages.title_of`). `/metodo/backtest` lleva el filtro de ámbito
(`_scope_filter.html`: desplegable de los ámbitos publicados, GET + "Ver" sin JS, envío al cambiar con JS) sobre las
tarjetas; en `/casas` el ranking es global y el filtro vive dentro de la tarjeta "Efectos de encuestadora" (manda también
en Herding y en las descargas del análisis); el perfil de una encuestadora (`/casas?id=`) es global y no lo lleva:
rating y camino nacionales, diana con su último sondeo en las elecciones publicadas de todos los ámbitos (como el
histórico) y efectos y herding de las elecciones y ciclos de todos los ámbitos (`query_pollster(..., every_scope=True)`:
`get_house_effects(None)` y `get_herding(None)`), con cada elección por su nombre publicado o, sin página, por su fecha
y ámbito (2026-10-15); el resto de `/metodo` cita las cifras de las generales y no lo lleva. La diana del perfil tiene sus propios filtros de ámbito y años (`#bullseye-filter`, solo con JS;
2026-10-15). La palabra pública para el herding es «rebaño» (2026-10-15); los nombres técnicos (parte `herding`,
rutas, columnas CSV, ids) no cambian. Las subpáginas del método comparten la subnavegación
`_metodo_nav.html`.

Patrón de tarjeta (`web/templates/_macros.html`, `{% import '_macros.html' as m %}`): toda sección es
`m.card_start(id, título, descripción, subtitle=None, classes='', level=2)` … `m.card_end()`, con la descripción
siempre visible; dentro, `{% call m.how() %}…{% endcall %}` es el "Cómo leerlo" (`<details>`, siempre plegado
desde la fase 7b; tres partes: qué es cada elemento, cómo leerlo y qué no dice, ≤ 120 palabras). Inicio y las páginas del método abren con `m.headline(texto)` (una línea de presentación; las pestañas de evento,
el histórico, el ranking y el perfil no llevan titular, por decisión de Luis, 2026-10-14/15) y las pestañas cierran con
`m.closing(pregunta, method_href(...), adelanto, enlaces)`, la tarjeta de enlace a su texto del método.

Componentes de la fase 7b (ajustes tras el recorrido de Luis, 2026-10-13):

- Terminología pública: "encuestadora/s" (nunca "casa/s"; "efectos de encuestadora") y "medio/s" (nunca
  "patrocinador/es"); siempre las siglas (`name`), con el nombre completo solo en `title=`. Las barras sin color de
  partido usan el azul neutro de `THEME.barColor`.
- Inicio: cada tarjeta es entera un enlace (`<a class="card card-link">`, con su `<h3>` dentro); la del primer
  ámbito (`.tile-hero`) es la grande y "Ver escaños" queda fuera del enlace, debajo. "Para entender el modelo" son
  tres tarjetas clicables: Histórico Errores, Ranking Encuestadoras y Método.
- Píldoras (`fieldset.pills` > `label.pill` con su casilla oculta pero enfocable): el selector de partidos de la
  calculadora de coaliciones de Escaños, coloreado al estilo de la leyenda de ECharts. La píldora marcada
  toma el color del partido (`--pill-color`) y una tinta legible calculada en el servidor (filtro `ink`,
  `pages.ink_color`: texto oscuro sobre colores claros, blanco sobre oscuros); sin `:has()` el JS pone la clase
  `is-on`. En Promedios la leyenda de ECharts es el selector (fase 7c).
- Promedios: los controles en tres líneas, en este orden: Vista (Partidos/Bloques), Ventana y las píldoras. El
  tooltip es por sondeo (`trigger: 'item'`): nombre, fecha, muestra y las siglas en su color con su valor, de mayor a
  menor. La tabla "Todas las encuestas" (fase 7c) tiene la columna "Sondeo" (`pages.poll_name`: `encuestadora / medio`, o la
  encuestadora sola, como el cargador) en lugar de Casa y Patrocinador; el servidor pinta las 15 más recientes, la
  isla lleva todas y el JS pagina, filtra y ordena. Sin JS se ven esas filas y el CSV tiene todas.
- Escaños: tabla Partido, Escaños, Rango 95 %, P(escaño), P(primero), P(mayoría); las probabilidades van sin
  decimales desde el 2026-11-26 («88%», «> 99%» desde el 99,5 % y «< 1%» hasta el 0,5 %; `fmt_prob` en el
  servidor y `fmtProb` en el navegador, que sólo escriben decimales si se les piden), aquí, en la portada, en la
  calculadora de mayorías, en el detalle de una elección y en el backtest: son partes de las simulaciones y el
  sorteo las mueve más que un decimal (ver "Campaña"). El p-valor de la nota técnica de `/analisis/sesgo-cis`
  conserva el suyo. En la tarjeta de la mayoría del estudio del voto CERA, los niveles (la probabilidad de que la
  Derecha conserve la mayoría: la cifra de partida, la regla, la rejilla y la colocación) van también sin
  decimales, que es la misma cifra que escribe `/es`, y sólo los efectos pequeños (las simulaciones que cambian y
  las barras de provincias) conservan sus dos decimales, que son recuentos exactos sobre las mismas
  simulaciones; los histogramas llevan la línea
  de la mediana (gruesa) y las del rango del 95 % (finas), sin el valor escrito; una sola tabla de bloques
  ("Bloques ideológicos, con todos los partidos"); la calculadora usa las mismas píldoras.
- Histórico Errores: la diana (`#errors-bullseye`) es cuadrada, de hasta 720 px y centrada en su tarjeta, como las
  del detalle de una elección y del perfil de una encuestadora (`#bullseye-chart.big`, 2026-10-14/15).

Fase 7c (2026-10-14): restyle con fondo gris, tarjetas blancas, controles en segmentos y contenedor fluido; tres
tarjetas centrales en Promedios (hemiciclo, partidos, bloques); la leyenda de ECharts como selector de partidos;
"Todas las encuestas" (`polls-table.js` + `pages/polls-dom.js`: filtros, orden y paginación en el navegador);
"Resultados por territorio" en Escaños (`territory.js` + `pages/territory-dom.js`, nivel CCAA o provincia, escaños o
voto); y `community`/`votes` en `districts.regions` (los runs antiguos, sin ellos, ocultan el nivel CCAA).

Fase 7d (2026-10-14): histórico de todos los ámbitos con análisis (`/elecciones`: filtros ámbito/elección/encuestadora/
años/medida en el hash de la URL, cifras con complementos, evolución del error por elección) y ranking único (`/casas`
lee siempre los ratings de `es`). El filtro de ámbito de `/elecciones` es uno de sus propios filtros, no el
desplegable común; el detalle de una elección solo se enlaza para los ámbitos con run publicado.

Fase 7e (2026-10-14): el detalle de una elección (`/elecciones?scope=&date=`) enseña los 20 primeros resultados y un
"Ver más", el error del último sondeo de cada encuestadora (barras y tabla en dos tarjetas de una fila, `.split`;
las medias por casa de la parte `pollsters` ya no se pintan, siguen en el CSV y la API), la diana grande y centrada
con los puntos en azul, el histograma de los sondeos y "Todas las encuestas" del ciclo, la misma tabla que en
Promedios (`_polls_table.html` + `pages/polls-wire.js`, compartidos) a partir de la parte nueva `cycle` de la
elección. Una elección publicada antes de la parte `cycle` enseña un aviso en su lugar hasta que se republica.
Ajustes del 2026-10-15: Histórico Errores, Ranking y perfil sin titular (`headline_text` y sus constructores
eliminados), los textos de tarjeta (`.lead`, "Cómo leerlo", `.card p`) a 100 ch en vez de 72 y la diana del perfil
grande y centrada.

Fase 7f (2026-10-15): las dianas llevan los ejes en los bordes, cada uno con su nombre ("Error Derecha", "Error
Izquierda"), la cruz del cero dibujada, puntos de 8 px y las elecciones generales por encima de las demás (`onTop` de
`renderBullseye`: Generales en el perfil, el ámbito nacional en el histórico con "Todos"). El detalle de una elección
se reordena: cabecera; hemiciclo del resultado oficial (`initial.results`, mayoría `n_seats // 2 + 1`) junto a la
tabla de resultados (Partido, % Voto, Escaños, como Promedios sin "P(primero)"); las barras del error del último
sondeo junto a su reparto por bloque (`charts/diverging.js`: Izquierda a la izquierda y Derecha a la derecha, en
magnitud, `pages.split_sides`); la diana; la tabla del último sondeo; y el resto como estaba. En Ranking
Encuestadoras la tabla va antes que las barras, con el marcado `.et.et-rank` de "Todas las encuestas" y los formatos
de `Computer.print_ratings` calculados en el servidor (filtros `bar`, `sides` y `shade`): barra del rating de 0 a 100,
barra del sesgo del margen desde el centro (rojo a la izquierda, verde a la derecha, ±2) y sombreado del error medio
(hasta el mayor de la columna) y del rebaño (rojo por debajo de 1, gris por encima). Segunda tanda del mismo día: el
ranking deja fuera las encuestadoras sin sondeos (`num_polls` 0), enseña 50 filas y el resto tras "Cargar más"
(`wireMore` de `pages/common.js`, de 50 en 50), y pierde el gráfico de barras, redundante con la barra de la tabla;
el detalle de una elección lleva el selector Partidos/Bloques de Promedios (hemiciclo y tabla por bloques, bloques de
los parámetros de la elección, del `meta` o del catálogo del run) y su tabla de partidos enseña solo los de
`parties.event` de `data/params.json` (`webapi.event_params`, leído del `data` del App con caché TTL) o, sin lista,
los 15 primeros, con "Ver los N restantes"; las dianas nombran los ejes "Derecha" e "Izquierda" y abren el tooltip
solo sobre los puntos (las etiquetas van en una serie gemela silenciosa).

Glosario: `web/templates/_glosario.html` define una sola vez Error medio, Error de bloques (magnitud), Sesgo del
margen (con signo) y Herding; se incluye al pie de las tarjetas con esas columnas en el histórico, el detalle de una
elección, el ranking y el perfil de encuestadora, con `with_herding` (y `with_block_error`, por defecto verdadero) fijados
antes del `include`. Toda columna de error usa su nombre del glosario.

Fuentes: Source Serif 4 Semibold (títulos) y Source Sans 3 Regular (texto) en woff2, en `/dist/vendor/fonts/` con su
licencia (`LICENSE`, SIL OFL); 188 KB entre las dos, servidas con la caché de un año de `/dist/vendor/` y
`font-display: swap`, con la pila del sistema como respaldo. Para cambiar una fuente, cambia también el nombre del
fichero (la caché es de un año). Los tokens de color y tipografía están en `:root` de `web/dist/css/site.css`.

Marca: el sitio se llama Demoscopio (`pages.SITE_TITLE`; `SITE_TAGLINE` es la línea bajo el nombre y la descripción
por defecto de las páginas). La cabecera (`_brand.html`) muestra el logotipo `web/dist/img/logo.svg`: "Demoscopi" en
Source Serif 4 Semibold convertida a trazos, con la última "o" como lente (anillo y punto en el azul de acento), que es
también el favicon (`favicon.svg`, `favicon.ico` en 16/32/48 y `apple-touch-icon.png`, enlazados desde `_icons.html`).
Del mismo script sale `og-image.png`, la imagen de 1200×675 de los enlaces compartidos: el logotipo, el lema, el
dominio y la lente ampliada sobre una nube de sondeos y su promedio, sin cifras para que no caduque en la caché de
las redes (X guarda la vista previa de cada URL unos siete días) y sin nada en las franjas de arriba y de abajo que
X y Facebook recortan. Y `wordmark.png`, el logotipo sobre fondo transparente, para las imágenes que dibuja el
servidor (abajo), que no puede leer el SVG. Los seis ficheros los genera `python web/brand/build.py` desde la fuente (necesita
`fonttools[woff]` y Pillow, que no son dependencias de la web): para cambiar el nombre, los colores o la lente,
edita las constantes del script y vuelve a ejecutarlo. Cada página lleva `<link rel="canonical">` y `og:url` (`Page.canonical_url`): `WEB_SITE_URL`
más la ruta, sin consulta: ningún parámetro da a una página una dirección propia. `mode`, `run`, `region` y
`seccion` cambian la vista del evento; `scope`, el filtro y los enlaces de una página global y, en `/casas` y
`/metodo/backtest`, las tarjetas de ese ámbito, que quedan como vistas de la página nacional; y los de fuera
(`utm_*`, `fbclid`, `gclid`) no deben dar otra dirección a la misma página. `twitter:creator` es la cuenta del
autor (`AUTHOR_HANDLE`, en `pages/common.py`). Cada página declara
también `og:image` con su tamaño y su texto alternativo (`pages.og_image_url`: la imagen de marca con `?v=` y el hash
del fichero, para que las redes pidan la nueva cuando cambie) y la tarjeta grande de X (`summary_large_image`); un
controlador puede pasar otra imagen a `render` con `og_image=`, y su texto con `og_image_alt=`. La página de error
no lleva etiquetas `og:`.

La página de un sondeo tiene imagen propia, con sus cifras: su misma dirección acabada en `.png`
(`/es/sondeos/2026-11-05/gad3/vocento.png`, acción `image` del controlador `Sondeos`). El servidor la dibuja con
Pillow cuando se la piden y no la guarda en ningún sitio: la respuesta lleva un día de caché (`Page.IMAGE_TTL`)
y nginx la conserva mientras se siga pidiendo. El día sólo vale para la dirección que la página declara, la que
lleva en `?v=` la huella de lo que se dibuja; con otra `v` o sin ella, la misma imagen sale con el minuto de las
páginas (`cache_ttl`). Así un dibujo viejo no se queda un día en nginx bajo una dirección que nombra otro: justo
tras publicar, un worker puede seguir hasta un minuto con el run anterior, y lo que responda entonces bajo la
dirección nueva dura otro minuto en nginx. La ventana es de dos minutos (dos veces `cache_ttl`), no de un día. Lo
que una red ya se haya llevado en esos dos minutos no se arregla desde aquí: conviene esperar tres minutos tras
publicar antes de compartir un enlace. Un enlace antiguo conserva su `v` después de una corrección: nginx puede
seguir sirviendo la copia que tenía de antes mientras se siga pidiendo (hasta un día) y, después, la imagen
corregida con un minuto de caché.
Lo que dice (la casa y el medio, la elección, el campo y la muestra,
los seis partidos con más voto con su cambio frente a la entrega anterior, los escaños de la casa y el pie con los
partidos que no caben) lo compone `pages.preview_of` con las funciones de la página del sondeo, y lo dibuja
`pages.images.poll_png` (1200×675, con las fuentes de `web/dist/vendor/fonts` tal como están y `wordmark.png`). La
imagen es siempre la de lo último publicado (`mode`, `run` o cualquier otro parámetro no cambian el dibujo; la `v`
sólo decide el tiempo de caché), y la página la declara
en `og:image` con `?v=` y una huella de lo que pinta: si el sondeo se corrige, la dirección cambia y las redes
piden la nueva. Si cambia el dibujo, sube `PREVIEW_DESIGN` (`pages/previews.py`) para que cambien todas las
huellas. El dibujo necesita que Pillow lea las fuentes woff2, y los paquetes de Pillow de PyPI lo hacen (su
FreeType trae brotli); `tests/test_pages_images.py` falla donde no sea así. Un proceso que no puede dibujar (le
faltan las fuentes o `wordmark.png`, o su Pillow no lee las fuentes) lo comprueba una vez
(`pages.images.available`), avisa y deja sus páginas de sondeo con la imagen de marca; la dirección de la imagen
responde entonces 500. `deploy/check-api.sh` pide la imagen del primer sondeo que enlaza `/es` y falla si no llega
un PNG: así se ve en la imagen de Docker (`smoke.sh` lo ejecuta) y tras desplegar.

El detalle de una elección pasada tiene la suya, con la misma tarjeta y las mismas reglas, también la de la caché
(`/elecciones/es/generales/2023-07.png`, acción `image` del controlador `Elecciones`; responde igual con la fecha
completa): los seis partidos con más voto con su resultado oficial, sus escaños y, en el triángulo, su cambio frente
a la elección anterior publicada del mismo ámbito. Los partidos se casan por sus siglas, así que uno que no se
presentó con ellas la vez anterior va sin triángulo, y la primera elección publicada de un ámbito, sin ninguno; la
fila «-» (el resto de candidaturas) no cuenta, y el pie dice cuántos partidos con escaño no caben. Lo compone
`pages.result_preview` y lo dibuja `pages.images.result_png`, que es la tarjeta del sondeo con esos datos;
`deploy/check-api.sh` pide la de las generales de 2023. El resto de páginas sigue con la imagen de marca.

Esas dos páginas, que no cambian, dicen también sus cifras en la descripción (`<meta name="description">` y
`og:description`): las de su imagen, por orden de voto, tantas como quepan enteras en 160 caracteres
(`pages.previews.with_figures`), detrás de la elección, la casa y el día en un sondeo («Elecciones generales 2026:
sondeo de GAD3 para Vocento (5 nov 2026). PP 31,9%, PSOE 25,9%…») y del nombre de la elección en una elección
pasada, con los escaños («…: PP 33,1% (137 escaños), PSOE 31,7% (121)…»). Una elección sin resultado publicado
se describe con lo que la página tiene. Las reglas comunes a las dos vistas previas viven en
`pages/previews.py`.

El título de cada página lo compone `base.html`: el bloque `title` de la plantilla (qué es la página, con las
palabras con que se busca) y detrás la marca, « · Demoscopio» (bloque `title_brand`); la portada es la excepción,
con la marca delante. `og:title` es el bloque `title` a secas: la vista previa de un enlace ya enseña el dominio.
Cada página tiene un solo `<h1>`: el logotipo de la cabecera es un enlace (`.wordmark`), no un título, y
`base.html` pone tras la cabecera un `<h1 class="sr-only">` con el título de la página, que sólo leen los lectores
de pantalla y los buscadores (bloque `heading`). Una plantilla nueva sólo tiene que rellenar `title`; si pinta su
propio `<h1>` visible, vacía `heading` (`{% block heading %}{% endblock %}`), y una prueba lo exige en los dos
sentidos. La página de error, que no hereda de `base.html`, lleva los suyos.

La descripción (`<meta name="description">` y `og:description`, el mismo texto) es el bloque `description` de la
plantilla: una o dos frases que digan qué hay en la página, escritas para caber en 160 caracteres, que es lo que
enseña un resultado de búsqueda. `base.html` le pasa el filtro `snippet` (`pages/filters.py`), que deja igual lo
que cabe y corta lo que no: en el final de una frase si las primeras suman al menos 80 caracteres, y si no en una
palabra entera seguida de «…». Así el subtítulo de un estudio o un sondeo con un nombre largo acaban limpios; un
texto fijo no debería necesitar el corte, y las pruebas comprueban que los de hoy caben enteros.

Los datos estructurados (schema.org, en JSON-LD) dicen a un buscador lo que el lector ya ve. Cada bloque lo
construye `mtpy/lib/pages/structured.py` como un diccionario, el controlador de la página los pasa a `render` en
`structured=` y `base.html` escribe un `<script type="application/ld+json">` por bloque con `tojson`, que escapa lo
que cerraría la etiqueta. La portada lleva `WebSite` (el nombre que el buscador pone sobre cada resultado) y
`Organization` (nombre, lema, la lente como logotipo y el autor del pie como `founder`); un estudio, `Article`
(su titular, su descripción, su canónica, el autor, y como `dateModified` el `published_at` del estudio en el
manifiesto, si lo hay); y las páginas de segundo nivel, `BreadcrumbList` con dos elementos: la sección, con la
etiqueta del menú (`Page.section_trail`), y la página; en un sondeo, la elección (la página del evento) y el
sondeo. Las páginas de primer nivel y `/privacidad` no llevan ninguno. Ningún texto es nuevo: el titular y la
descripción salen de los bloques `title` y `description` de la plantilla (`structured.block_text`), y todas las
direcciones son las canónicas. Una página nueva de segundo nivel pasa `structured=[self.section_trail(...)]`.
Estos bloques van en línea, como las islas JSON de las páginas: son datos (`type="application/ld+json"`), el
navegador no los ejecuta y la política de seguridad de nginx, que no admite scripts en línea, no les aplica.

Para los rastreadores (`mtpy/lib/pages/crawlers.py`, controlador `Crawlers`): `/robots.txt` deja todo abierto menos
`/api/` (los mismos datos de las páginas en JSON y CSV) y da la URL del sitemap; `/sitemap.xml` lista las URL
canónicas de lo publicado, calculadas en cada petición con los enlaces de las propias páginas: la portada y cada
ámbito (con `<lastmod>`, la hora de su última actualización), las elecciones pasadas, los perfiles de las
encuestadoras, el método, los análisis y la página de cada sondeo de la última actualización de cada ámbito (sólo
los que su página encuentra: dos registros con el mismo día, casa y patrocinador no tienen página). Sin variantes
con parámetros, sin las rutas que redirigen y sin `/privacidad`. Las dos respuestas llevan `cache-control: public,
max-age=3600`; la caché de nginx las guarda como mucho una hora y suelta antes lo que nadie pide en 10 minutos
(`inactive=10m`), así que la visita de un rastreador casi siempre las recalcula. El sitemap necesita la base de
datos (los perfiles salen de ella): sin base o sin paquete responde 503, nunca una lista a medias. Tras el primer
despliegue, darlo de alta en Google Search Console y en Bing Webmaster Tools.

Datos y errores: `/elecciones` y `/metodo/backtest` leen solo el paquete (sin base): sin elecciones o sin backtest
publicados del ámbito responden 200 con un aviso; `/elecciones?date=` mal formada da 400 ("Fecha no válida.") y una
elección no publicada, 404 ("Elección no publicada."); una subpágina del método desconocida, 404 ("Página del método
no encontrada."). Una ruta desconocida fuera de `/api/` da un 404 HTML de Python (dentro de `/api/`, el 404 JSON de la
API). Toda página necesita un pronóstico publicado del ámbito elegido (la cabecera común lee su `meta`): sin ningún
paquete, 503.

Notas de operación:

- IP real: nginx toma la IP del cliente de `X-Forwarded-For` (módulo realip) cuando la petición llega
  de `127.0.0.1` o de `172.16.0.0/12` (docker-proxy). El proxy TLS de delante debe enviar
  `X-Forwarded-For`; si no, todas las peticiones parecen venir de la misma IP y el límite de 20 r/s se
  aplica a todo el sitio a la vez. (Enmienda 2026-10-13, fase 6: nginx confía ahora en `127.0.0.1` y en los
  tres rangos privados, `10.0.0.0/8`, `172.16.0.0/12` y `192.168.0.0/16`, con `real_ip_recursive on`, para
  el ALB de ECS; ver "Despliegue en ECS".)
- Retirar un run (`unpublish` o `point`) tarda hasta unos 3 minutos en verse: TTL de los punteros en la
  API (60 s) + caché de nginx (60 s) + `max-age=60` en el navegador.
- Logs: `supervisord` se demoniza, así que dentro del contenedor `/dev/stdout` es `/dev/null`. nginx
  escribe en `/proc/1/fd/1` (acceso) y `/proc/1/fd/2` (errores), la salida de `init.sh` (PID 1), que es la
  del contenedor: deben verse con `docker logs` (la prueba de humo lo comprueba). Los logs de gunicorn
  siguen perdiéndose hasta que Luis adopte `nodaemon=true` / `exec supervisord` en `init.sh` (decisión
  suya). (Enmienda 2026-10-13, fase 6: ya no se pierden: gunicorn escribe el acceso en `/proc/1/fd/1` y los
  errores en `/proc/1/fd/2`, como nginx, y arranca con `-w $GUNICORN_WORKERS`; supervisord sigue
  demonizado.)
- `docker stop` tarda 10 s: `init.sh` deja bash como PID 1 esperando en `tail -f`, que ignora SIGTERM,
  y Docker acaba con SIGKILL. Por la misma razón (`exec supervisord`), la prueba de humo solo lo avisa
  (WARN).

La API (`/api/v1`, ver `docs/web/contrato.md`) lee el paquete `site/v1` de S3 y, desde la fase 4 (enmienda
2026-10-10), también la base de datos para las rutas de tablas (`/api/v1/parties`, `/pollsters`, `/ratings`,
`/polls`, `/results`, `/house-effects`, `/herding`, `/drift` y, desde la fase 5, `/api/v1/events/{scope}`, que cruza las
elecciones de la base con las publicadas) y para la página `/casas`. Las elecciones pasadas
(`/api/v1/events/{scope}/{date}/{part}`) y el backtest (`/api/v1/backtest/{scope}/{part}`) se sirven del paquete, como
el análisis. La base se configura
con las variables `DB_*` de `deploy/elections.env` (`DB_ADAPTER`, `DB_HOST`, `DB_PORT`, `DB_USERNAME`,
`DB_PASSWORD`, `DB_DATABASE`; ver `.env.example`): sin ellas (basta con `DB_HOST` vacío), esas rutas dan 503
`no database configured` y `/casas` un 503 en HTML ("La base de datos no está disponible."); el resto del sitio
funciona igual. Con las variables pero sin base alcanzable, 503 `database unavailable` (con la traza en el
log). Cada conexión a PostgreSQL se abandona a los 5 s (`connect_timeout`), y una conexión abierta cuyo enlace
muere falla en unos 2 minutos en vez de quedarse colgada: keepalives de TCP (`keepalives_idle` 60 s, sondas cada
10 s, 5 sondas), en todo lo que use la base (web, jobs, cuadernos) e inertes con el enlace sano (enmienda
2026-11-02, tras un `tune` colgado más de una hora en un enlace móvil). En los procesos del pool de `tune`
(`workers`) psycopg2 espera con `wait_select` y conecta en asíncrono, así que libpq no aplica allí `connect_timeout`:
lo que acota una conexión colgada es el vigilante de 15 minutos de cada corte. Las consultas no tienen límite
salvo que se fije `DB_STATEMENT_TIMEOUT` (milisegundos). Para el contenedor de la web, pon
`DB_STATEMENT_TIMEOUT=10000` en `deploy/elections.env`: una consulta colgada da 503 `database unavailable` a los
10 s en vez de bloquear el worker; las cargas y los notebooks lo dejan vacío (enmienda 2026-10-13: en ECS va en
la definición de tarea de la web, `task-web.example.json`, y la de jobs lo deja vacío). La variable afecta a todo lo que
corra con el entorno del contenedor: si el cron (`APP_CRONTAB`) o el worker de cola comparten contenedor con
la web, también sus jobs quedan limitados a 10 s. Mientras `deploy/docker/crontab` esté vacío no hay
conflicto; si un día el contenedor ejecuta publicaciones o cargas, ejecútalas en otro contenedor con la
variable vacía (un `RUN_JOB` es siempre un `docker run` aparte: `-e DB_STATEMENT_TIMEOUT=` lo anula, porque
`-e` gana a `--env-file`). Variables opcionales de `deploy/elections.env`: `WEB_PREFIX` (prefijo del
paquete, por defecto `site/v1`), `WEB_CACHE_TTL` (TTL de los punteros en segundos, por defecto 60),
`WEB_SITE_URL` (origen público del sitio para las `canonical`, por defecto `https://demoscopio.es`; en el
`.env` local va el host de desarrollo, `https://demoscopio.dev`) y `WEB_GTM_ID` (el contenedor de Google Tag
Manager que mide las visitas, `GTM-…`; vacío, que es lo normal en local y en los tests, la web no mide ni lleva
aviso de cookies).

Medición de visitas (2026-11-16): con `WEB_GTM_ID` cada página lleva el aviso de cookies (`_consent.html`, oculto
en el HTML) y su módulo (`web/dist/js/consent.js`), que es quien carga el contenedor, y sólo cuando el lector
acepta: antes no se pide nada a Google ni se guarda ninguna cookie. La elección se guarda 12 meses en el
almacenamiento local del navegador (`pages.CONSENT_MONTHS`) y se cambia en `/privacidad`; rechazar después de
aceptar borra las cookies `_ga…` y recarga la página. Las señales de Consent Mode v2 van con la publicidad siempre
denegada. Google Analytics (el ID `G-…`) se configura dentro del contenedor, no aquí. El fragmento de Google no
va en línea porque la política de seguridad de nginx (`Content-Security-Policy`, repetida en los tres sitios de
`nginx.conf` que añaden cabeceras) no admite scripts en línea ni `eval`: sólo abre a Google los scripts de Tag
Manager y de su vista previa, las imágenes y conexiones de Analytics sin funciones publicitarias y los estilos y
fuentes de la vista previa. Por eso en el contenedor no funcionan las etiquetas «HTML personalizado» ni las
variables de «JavaScript personalizado»; una etiqueta que llame a otro dominio (publicidad, otro proveedor)
necesita abrirle la política antes. La página de error no mide.
Sin ningún run publicado, la API responde 503 `no bundle published yet` y las páginas muestran un 503
en HTML.

Tras arrancar el contenedor:

```
curl -s http://127.0.0.1:8042/healthz
bash deploy/check-api.sh http://127.0.0.1:8042
```

y abrir `http://127.0.0.1:8042/`, `/es`, `/elecciones`, `/casas`, `/metodo` y sus cuatro subpáginas
(enmienda 2026-10-13, fase 7). `check-api.sh` decide una vez si hay nginx a partir de `/healthz` (solo existe en
nginx; sin nginx lo marca `n/a`) y si hay base a partir de `/api/v1/parties` (un 503 `no database configured` la da
por ausente y marca `n/a sin base de datos` las rutas que la necesitan). Comprueba `/` (200 HTML),
`/es?mode=nowcast` (200 HTML), `/es?region=abc` (400 HTML), `/es/escanos?mode=forecast`, `/promedio` y
`/modelo` (301), `/es-zz` (404 HTML), `/casas?scope=es` (200 HTML, necesita base), `/casas?id=abc` (400 HTML),
`/elecciones?scope=es` (200 HTML), `/elecciones?date=abc` (400 HTML),
`/elecciones/es/generales/2023-07` (200 HTML si la elección está publicada; desde el 2026-11-16: antes pedía la
dirección antigua con `?date=`, que redirige con un 301 desde que las elecciones tienen dirección limpia, y la
daba por fallo), su imagen `/elecciones/es/generales/2023-07.png` (`image/png`) y
`/elecciones/es/generales/abc.png` (400 HTML: una fecha no válida no se dibuja; como las dos anteriores, sólo si
`es` tiene elecciones publicadas), `/metodo/backtest?scope=es`, `/metodo`, `/metodo/promedio`, `/metodo/escanos` y
`/metodo/rating` (200 HTML), `/metodo/nope` y `/nope` (404 HTML), con nginx también
`/dist/vendor/echarts-5.6.0.min.js` (`application/javascript`), `/dist/vendor/fonts/SourceSerif4-4.005-Semibold.woff2`
(`font/woff2`) y `/dist/css/site.css` (`text/css`), y 21 rutas de la API (código, tipo y JSON válido): las 10 del
paquete, `/api/v1/ratings?scope=es`, `/api/v1/polls?scope=es&limit=5`, `/api/v1/results/es/2023-07-23`,
`/api/v1/drift?scope=es` y `/api/v1/events/es` (200 JSON, necesitan base), `/api/v1/analysis/es-xx/herding` (400),
`/api/v1/analysis/es/nope` (404), `/api/v1/events/es/2023-07-23/pollsters` y `/api/v1/backtest/es/by-horizon` (200
JSON si están publicados), `/api/v1/events/es/2023-13-01/meta` (400) y `/api/v1/backtest/es/nope` (404); sale con
error si alguna falla. Lo que escriben `publish event` y `publish backtest` puede faltar en el paquete (en local,
casi siempre): `check_published` marca `n/a  RUTA sin publicar` un 404 cuyo cuerpo dice `not published` (API), "no
publicada"/"no publicado" (páginas) o "no tiene actualizaciones" (la página de un ámbito sin ninguna elección
publicada, que es lo que responde cualquier dirección de `/elecciones/es/generales/…` en un paquete sin
elecciones), y comprueba como `check RUTA 200` cualquier otra respuesta (o con el código que se le dé como cuarto
argumento: el 400 de la fecha no válida).

### Tipografías y marca

El sitio usa dos fuentes variables vendidas en `web/dist/vendor/fonts/` (SIL OFL, subconjunto latino): DM Sans
(texto, ejes `opsz` 9-40 y `wght` 400-700) y Outfit (títulos y cifras grandes, `wght` 700-800). Se descargan de
Google Fonts y se recortan a esos ejes con `python web/brand/fonts.py` (necesita `fonttools` con `brotli`); la CSP
no permite fuentes externas, así que `site.css` solo las carga de `/dist/vendor/`. El wordmark de la cabecera
(`web/dist/img/logo.svg`) se regenera con `python web/brand/build.py`, que instancia Outfit al peso 800 y dibuja la
lente en el sitio de la última "o"; el favicon sale del mismo script y no depende de la fuente.

### Cómo añadir una página

(Enmienda 2026-10-13, fase 7.) Primero, la familia:

- **De evento** (habla de la próxima elección de un ámbito): desde el 2026-11-04 es una sola página, `/{scope}`, por
  secciones. Lo nuevo va como sección de `promedios.html` (un `<section class="event-section" id="…">` y una entrada
  en `pages.EVENT_SECTIONS`, que el índice de la barra de evento enlaza como ancla); su contexto lo compone
  `promedios_context`, que llama a `common_context(state, None, event=True)`.
- **Global** (vale para todos los ámbitos, como el histórico o el ranking): ruta fija en `pages.ROUTES`, antes de
  `/{scope}`, y entrada en el menú `pages.PAGES`; el contexto llama a `common_context(state, '/<nombre>')` y, si el
  contenido depende del ámbito, la plantilla incluye `_scope_filter.html` (`?scope=`, `es` por defecto).

Después, en las dos:

1. Controlador `mtpy/controllers/<Nombre>.py` que herede de `Page`, con `active` y una acción que llame a
   `render(plantilla, **contexto)`; ver `Promedios.py` (evento) o `Elecciones.py` (global).
2. Plantilla en `web/templates/` que extienda `base.html` y monte cada sección con las macros de `_macros.html`
   (`headline`, `card_start`/`card_end`, `how` y, al final, `closing` con `method_href('<sección>')`); si muestra
   medidas de error, incluye `_glosario.html` y usa sus nombres de columna.
3. El constructor del contexto, en su propio módulo `mtpy/lib/pages/<página>.py` (como `promedios.py` o
   `elecciones.py`), reexportado en `mtpy/lib/pages/__init__.py` para que el controlador lo llame como
   `pages.<página>_context`.
4. Tests en `tests/test_pages.py`; `tests/test_web_routes.py` comprueba que todo enlace de una plantilla resuelve.
5. Un parámetro propio de la página (como `region` en Escaños) se valida en `webapi` (`check_region`) y se lee en la
   acción, fuera de `parse_state`: así no entra en los enlaces del menú ni en el estado común `scope`/`mode`/`run`.
6. Las rutas nuevas, en `deploy/check-api.sh` y `deploy/smoke.sh`.

Una subpágina del método no necesita ruta ni controlador: basta su plantilla `web/templates/metodo_<id>.html` (que
incluye `_metodo_nav.html`) y su entrada en `METODO_SECTIONS` (`mtpy/lib/pages/metodo.py`: `title` y `template`). Una
entrada con `template` a `None` no se enlaza y su ruta da 404; `method_href('<id>')` devuelve `/metodo/<id>` cuando
hay texto y `/metodo` mientras no lo hay, así que las tarjetas de cierre pueden enlazarla desde el principio. Si la
subpágina necesita datos propios, `metodo_section_context` ramifica por sección (como el backtest).

Si la página dibuja gráficos, el módulo `web/dist/js/pages/<nombre>.js` lee `initial-data` con
`readInitial` y no hace `fetch`.

### Desarrollo sin Docker

En el Mac, Luis tiene un nginx local en el puerto 8080. Hay que añadir a su `server` las dos `location`
de `/dist/`, la de `/favicon.ico` y el proxy, con `<repo>` la ruta del repositorio:

```
location ^~ /dist/vendor/ { alias <repo>/web/dist/vendor/; expires 1y; }
location ^~ /dist/ { alias <repo>/web/dist/; expires -1; }
location = /favicon.ico { alias <repo>/web/dist/img/favicon.ico; expires 7d; }
location / {
    proxy_set_header Host $http_host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_pass http://127.0.0.1:8000;
}
```

El `location /` envía a Python todo lo que llegue a ese `server`: hay que ponerlo en un `server` (o puerto)
que no sirva nada más, porque sustituye a cualquier `/` existente. Después, arrancar la aplicación:

```
S3_BUCKET= python -m uvicorn api:api --port 8000
```

Con `S3_BUCKET=` vacío la API lee el paquete local `files/site/v1`. Después se abre `http://localhost:8080/`.
Sin nginx, `http://127.0.0.1:8000/` y `/es` se renderizan, pero los recursos de `/dist/` (CSS, JS y fuentes) dan 404:
Python solo sirve las páginas y la API.

Contra uvicorn directamente, `curl -I` (HEAD) sobre `/` o `/promedio` da 404, porque las páginas se enrutan solo
para GET y HEAD no está mapeado; detrás de nginx el HEAD se convierte en GET (`proxy_cache_convert_head`), así que
el `curl -sI` de `smoke.sh` funciona. (Enmienda 2026-10-13, fase 6: ya no es así: el router acepta `HEAD` en
toda ruta `GET` y responde con las mismas cabeceras y sin cuerpo, también contra uvicorn; una ruta
inexistente da 404.)

### Comprobaciones de la infraestructura

- `bash deploy/nginx-check.sh`: `nginx -t` sobre `deploy/docker/nginx.conf` con los dos `alias` de
  `/dist/` reescritos a `<repo>/web/dist/...` (no arranca nginx). Requiere nginx instalado.
- `bash deploy/nginx-stale-check.sh`: arranca ese nginx en el puerto 18042 delante de un servidor de pega (18000,
  2 s por respuesta, `max-age=5`) y comprueba en unos 27 s el refresco por detrás de `/elecciones`: sin copia espera
  (`MISS`), con la copia caducada responde al instante (`STALE`) sin que la petición siguiente haga cola, el refresco
  deja la copia nueva (`HIT`) y el detalle de una elección sigue esperando (`EXPIRED`). Requiere nginx, curl 7.84 o posterior y
  python3. Para probarlo con el nginx de la imagen: `docker run --rm -v "$PWD":/app -w /app python:3.11-slim bash -c
  "apt-get update -qq && apt-get install -y -qq nginx curl >/dev/null && nginx -v && bash deploy/nginx-stale-check.sh"`.
- `bash deploy/smoke.sh [deploy/elections.env]`: construye la imagen, la arranca, comprueba que no hay
  `*.env` en ella, ejecuta `check-api.sh`, las cabeceras de caché de `/dist/vendor/`
  (`max-age=31536000`, también de `/dist/vendor/fonts/SourceSans3-3.052-Regular.woff2`), `/dist/js/pages/promedios.js`
  (`no-cache`) y `/` (`max-age=60`), que `/`, `/es`, `/elecciones?scope=es`,
  `/metodo/backtest?scope=es`, `/metodo`, `/metodo/promedio`, `/metodo/escanos` y `/metodo/rating` devuelven HTML y
  que `/` contiene `initial-data`; con `deploy/elections.env`, también que
  `/casas?scope=es` devuelve HTML (con el paquete local y sin base, `/casas` es un 503 y `check-api.sh` lo
  marca `n/a`, así que el humo no lo exige); avisa (WARN, sin fallar) si `docker logs` no tiene
  líneas de acceso de nginx o si `docker stop` tarda 10 s o más. Sin argumento usa el
  paquete local (`files/` montado, `S3_BUCKET` vacío); con `deploy/elections.env`, S3 y la base reales.
  Requiere Docker en marcha.

Estado: `nginx.conf` se verificó el 2026-10-09 con un nginx 1.29.5 local (Homebrew) en el puerto 8043
delante de uvicorn en el 8000: `/` primero `MISS` y luego `HIT`, cabeceras como las esperadas y
`check-api.sh` todo OK. La prueba de humo con Docker está sin ejecutar (sigue así al cierre de la fase 6,
2026-10-13: el demonio de Docker estaba parado).

Enmienda 2026-10-10 (fase 4): `check-api.sh` ganó `has_db` y comprueba `/casas`, `/api/v1/ratings` y las rutas
de `analysis`; `bash deploy/check-api.sh http://127.0.0.1:8043` contra uvicorn con la base real y un nginx
1.29.5 local dio todo OK (sin análisis publicado en local). Los pendientes de la fase 4 están en el estado al
cierre de la fase 4 de la spec.

Pendiente de Luis: ejecutar `bash deploy/smoke.sh` con Docker (paquete local y `deploy/elections.env`);
añadir las `location` de `/dist/` y el proxy a su nginx local y recorrer `/`, `/promedio` y `/escanos` con y sin JS
(el botón "Ver" debe funcionar sin JS); desplegar la imagen (enmienda 2026-10-13: el despliegue pasa a ECS, ver
"Despliegue en ECS").

Enmienda 2026-10-09: la primera publicación a S3 ya está hecha (Luis, 2026-10-08, run `20261008-202843`) y
`jinja2` está en 3.1.6 desde `68522d2`; ya no son pendientes. Fase 3: `check-api.sh` y `smoke.sh` comprueban
`/escanos`; ver el estado al cierre de la fase 3 en `docs/superpowers/specs/2026-10-07-web-publicacion-design.md`.

Enmienda 2026-10-11 (fase 5): `check-api.sh` ganó `check_published` y comprueba `/elecciones`, `/modelo`, `/metodo` y
las rutas de `events` y `backtest`; `smoke.sh`, las tres páginas. Contra uvicorn sin nginx, con el paquete local
(`S3_BUCKET=` y `DB_HOST=` vacíos, solo el backtest de `es` publicado en local) dio todas las rutas OK: las de base
`n/a sin base de datos` y las de la elección 2023-07-23 `n/a sin publicar`. Los pendientes de la fase 5 están en
el estado al cierre de la fase 5 de la spec.

Enmienda 2026-10-13 (fase 7): `check-api.sh` comprueba las rutas de evento (`/es`, `/es/escanos`), las
redirecciones (`/promedio`, `/modelo`), `/es-zz` (404), el método y sus subpáginas (`/metodo/nope` 404) y una fuente
de `/dist/vendor/fonts/` (solo con nginx); `smoke.sh`, las páginas nuevas y la caché de un año de las fuentes.
Contra uvicorn sin nginx, con el paquete local (`S3_BUCKET=` y `DB_HOST=` vacíos), dio 32 OK y 13 `n/a` (sin nginx,
sin base, sin publicar y `congelación: inactiva`), `todas las rutas OK`. Los pendientes de la fase 7 están en el
estado al cierre de su spec.

Enmienda 2026-11-04 (página del evento unida, spec `docs/superpowers/specs/2026-11-04-pagina-evento-unificada-design.md`):
`/{scope}/escanos` ya no es una página sino un 301 a `/{scope}` (controlador `Redirect`, acción `seats`); se borraron
`Escanos.py`, `escanos.html` y `escanos.js`. `check-api.sh` espera ese 301 y el 400 de `/es?region=abc`, y `smoke.sh`
ya no pide `/es/escanos`. La barra inferior del móvil (`pages.TABBAR`) tiene cuatro entradas: Inicio · Encuestas ·
Histórico · Ranking. Sin ejecutar: ni `check-api.sh` ni `smoke.sh` se corrieron con este cambio.

## Despliegue en ECS

La web corre como un servicio de ECS Fargate detrás de un ALB (host raíz, sin prefijo de ruta); los jobs se lanzan
como tareas puntuales con `deploy/ecs/job.py` (ver "Jobs desde ECS"). Las plantillas están en `deploy/ecs/` (JSON
puro, sin comentarios; los valores entre `<>` son marcadores). Son la referencia de lo que ya existe en AWS y de lo
que generan `--register` y el lanzador: `task-web.example.json` (servicio web), `task-job.example.json` (jobs) y
`run-task.example.json` (los argumentos de `aws ecs run-task` que construye el lanzador).

### Qué debe existir en AWS

Lo que hay hoy (leído con la CLI el 2026-10-31):

- Un clúster de ECS `elections-model-cluster`, un servicio Fargate `elections-model-service` y la definición de tarea
  `elections-model-cluster-elections-model-service` (1 vCPU y 2 GB, un contenedor `Main`, puerto 8042), y un
  repositorio de ECR `elections-model`. El servicio está registrado en un target group (puerto 8042, protocolo
  HTTP) con health check en `/api/v1/health`, detrás de un listener del ALB (HTTPS 443, host raíz).
- La configuración sale del fichero de entorno `s3://<bucket>/elections.env`, que ECS inyecta con
  `environmentFiles` al arrancar el contenedor. Las definiciones no llevan `secrets` ni `environment` (salvo
  `RUN_JOB` y `DB_STATEMENT_TIMEOUT`, vacíos, en la de jobs): la contraseña de la base y el resto de claves están en
  ese fichero. El rol de ejecución necesita leer ese objeto (`s3:GetObject`).
- El mismo rol, `ecsTaskExecutionRole`, hace de rol de tarea y de rol de ejecución. La app escribe en S3 con las
  `AWS_KEY` y `AWS_SECRET` del fichero de entorno, no con el rol.
- La VPC por defecto, con tres subredes públicas y `assignPublicIp: ENABLED` (las tareas llegan a Pushover y a
  Wikipedia sin NAT). El lanzador de jobs toma subredes y grupos de seguridad del despliegue actual del servicio.
- El grupo de logs `/ecs/elections-model`, escrito por el driver `awslogs` (prefijo `ecs` en la web y `job` en los
  jobs). `CWL_GROUP` queda vacío: la aplicación no escribe en CloudWatch por su cuenta y `awslogs` captura la salida
  estándar; con `APP_VERBOSE=1` el `logger` repite por consola lo que registra, de modo que cada línea sale una sola
  vez.
- La definición de jobs `elections-model-job` no la crea nadie a mano: `python deploy/ecs/job.py --register` la
  deriva de la definición viva del servicio web (mismo fichero de entorno, roles, imagen y grupo de logs; 2 vCPU y
  4 GB; sin puertos; `RUN_JOB` vacío y `DB_STATEMENT_TIMEOUT` vacío; prefijo de logs `job`). El `environment` de una
  definición gana al `environmentFiles`, así que el timeout de las consultas de la web nunca se aplica a los jobs.

### Marcadores de las plantillas

| Marcador | Significado |
| --- | --- |
| `<account>`, `<region>`, `<tag>` | Cuenta de AWS, región y etiqueta de la imagen en ECR |
| `<bucket>` | Bucket de S3 (el del fichero de entorno `elections.env` y el que usa la app) |
| `<task-role>`, `<execution-role>` | Rol de tarea y de ejecución (hoy el mismo, `ecsTaskExecutionRole`) |
| `<subnet-id>`, `<security-group-id>` | Subredes y grupo de seguridad de la tarea (el lanzador toma los del servicio) |

El lanzador no necesita las plantillas: las usa quien registre las definiciones a mano.
`DB_ADAPTER` es `PostgreSQL`, el nombre exacto del módulo `mtpy/core/dal/PostgreSQL.py` (enmienda 2026-10-13,
revisión final: las plantillas decían `postgres` y la web no arrancaba). El fichero de entorno es el mismo para la
web y para los jobs, pero la definición de jobs lleva `RUN_JOB` vacío y `DB_STATEMENT_TIMEOUT` vacío en su
`environment`, que gana al fichero: un `DB_STATEMENT_TIMEOUT=10000` de la web (ver "La web") nunca limita las
consultas largas de los jobs.

### Procedimiento

```
aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker build --platform linux/amd64 --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) -t elections-model:<tag> .
docker tag elections-model:<tag> <account>.dkr.ecr.<region>.amazonaws.com/elections-model:<tag>
docker push <account>.dkr.ecr.<region>.amazonaws.com/elections-model:<tag>
aws ecs update-service --cluster elections-model-cluster --service elections-model-service --force-new-deployment
python deploy/ecs/job.py --register
bash deploy/check-api.sh https://<host>
```

Las plantillas apuntan a la imagen `elections-model:latest`: sube también la imagen nueva con esa etiqueta
antes de forzar el despliegue. `--register` va después del despliegue porque deriva la definición de jobs de la que
tiene el servicio en ese momento. Con la etiqueta `latest` cada tarea arranca con la última imagen subida, así que no
hace falta repetirlo con cada imagen: sólo cuando cambia la definición de la web (el ARN del fichero de entorno, los
roles o el nombre de la imagen). `check-api.sh` imprime `info cliente según nginx: <ip>`: detrás del ALB debe ser tu
IP pública; si es una IP privada avisa con `WARN`. nginx confía en `127.0.0.1` y en los rangos privados
(`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`) para leer `X-Forwarded-For` del ALB; así `limit_req` y los logs ven
al cliente real.

## Comprobar S3

Este job escribe, lee, lista y borra un fichero en `site/v1/_smoke` para detectar pronto si `s3fs==0.4.2` sigue funcionando con el bucket.

Desde el portátil:

```
set -a; . deploy/elections.env; set +a; python job.py check_s3
```

`load_dotenv` no pisa las variables ya exportadas, así que el `.env` del repositorio no interfiere.
El job se niega a probar un `files/` local (sería un falso visto bueno); para forzarlo:
`python job.py check_s3 '{"allow_local": true}'`.

Desde la imagen:

```
docker run --rm --env-file deploy/elections.env -e RUN_JOB=check_s3 elections-model:<tag>
```

Cada paso imprime `<paso> OK` o `<paso> FAIL: <error>`; si alguno falla, el job termina con error.

## Si `check_s3` falla

1. Subir `s3fs` a una versión de 2024 o posterior (con un `aiobotocore` compatible) y repetir.
2. Si sigue fallando, la fase 1 reimplementa `read_bytes`, `write_bytes`, `exists`, `listdir` y `remove` de `mtpy/core/services/s3.py` sobre `boto3`.

El primer `FAIL` es la causa raíz (los pasos posteriores fallan en cascada). Un `AccessDenied`, o un `gone FAIL` tras `remove OK`, indica que al usuario de AWS le falta `s3:DeleteObject` sobre el bucket, no un problema de `s3fs`.

## Cargar los sondeos

`python job.py load '{...}'` (`mtpy/jobs/Load.py`) carga en la base de datos los sondeos de Wikipedia de una elección,
la secuencia de `notebooks/data-load/PollsLoadWikipedia.ipynb`: es el primer paso de la cadena cargar, `compute`,
`publish`. Lógica en `mtpy/lib/load.py` (`load_polls`); la lectura y el parseo de los artículos son de
`WikipediaLoader` (`mtpy/lib/loader.py`). `load/run_load.py` sigue siendo la vía de los autonómicos con su informe por eventos (su paso
`polls` no se ha tocado); para `es`, o para recargar un ciclo concreto, se lanza el job.

### Qué hace y cuándo lanzarla

Por cada ámbito, en este orden:

1. Lee el artículo de sondeos del evento (`wp-urls.json`).
2. Comprueba los nombres: imprime el bloque `# Polls: n` con los partidos, encuestadoras y medios sin mapear y,
   si queda alguno (sin `force` las casas y los medios; los partidos siempre), el ámbito termina `failed` sin haber
   escrito nada. La excepción es `force` con nombres que siguen sin mapear tras las altas (`unmapped after adding:
   …`): las encuestadoras y los medios dados de alta ya están en la base, aunque no se haya guardado ningún sondeo.
3. Construye las series, con las correcciones del CSV de `data/polls`; las correcciones sin sondeo se avisan.
4. Guarda: sin `overwrite`, sólo los sondeos que no están en la base; con `overwrite`, borra el ciclo y lo reinserta
   entero. También guarda los resultados.
5. Recalcula los pesos del evento (sólo si se guardó algo o hay `overwrite`), como el cuaderno.

Tras cargar hay que lanzar `compute` (series y ratings; ver "Calcular las series y los ratings") y después
`publish` con `forecast` y `analysis` (ver "Publicar"): el job no encadena nada más que los pesos. Se lanza cuando
aparecen sondeos nuevos en Wikipedia, o con `overwrite` cuando se corrige alguno ya cargado.

Los nombres descartados no avisan ni se dan de alta. Una encuestadora sin id se descarta (su sondeo no entra) si
está en `skip.pollsters` de `data/wikipedia/wp-maps.json`, si se llama como un partido (`Sumar`, `PSOE`) o si es una
`CIS (…)` (estimaciones de terceros sobre los datos del CIS); un medio sin id entra con `sponsor_id` 0 si está en
`skip.sponsors` o se llama como un partido (encargos de partidos). Un nombre que sí tiene id conserva su sondeo. Las
columnas de partidos menores sin ficha se ignoran sin aviso si su clave está en `skip.parties` del mismo fichero; un
partido nuevo que no está ahí detiene el ámbito, con o sin `force`, y hay que darlo de alta a mano. Con
`verbose` 2 se imprimen los descartados (`Skipped pollsters`, `Skipped sponsors`, `Skipped parties`) para auditar la
regla.

Con `force` las encuestadoras y los medios nuevos se dan de alta en la base y la carga sigue. La encuestadora nace sin
`mtype`: hay que revisarla (un aviso por alta, `new pollster «X» without mtype: check it`) y, si es un agregador
(`aggr`) o un panel online abierto (`online`), marcarlo a mano, porque `DROP_MTYPES` no la excluirá del promedio
mientras no tenga el tipo. Si hace sus sondeos por llamadas automáticas, sin entrevistador, se marca `ivr`: desde el
2026-11-30 ese tipo no se excluye y desde el 2026-12-01 tampoco lleva descuento (`MTYPE_WEIGHTS` está vacío y el
factor `weight_mtype` de cada sondeo vale 1), así que entra en el promedio y su casa tiene rating como las demás; el
tipo sirve para su etiqueta en el perfil y para que los estudios del rebaño y del voto oculto, que se registraron sin
llamadas automáticas, la dejen fuera (`STUDY_DROP_MTYPES`). Con
`dry_run`, `force` no da de alta nada: la línea dice lo que se habría dado de alta. Antes del primer `force` real,
comprobar que las secuencias de identidad de `elections.pollsters` y `elections.sponsors` van por delante de
`max(id)`: si los catálogos se cargaron alguna vez con ids explícitos, la primera alta falla por clave duplicada (sin
escribir nada más). Para cada tabla (aquí `elections.pollsters`; lo mismo con `elections.sponsors`), las dos
primeras consultas y, si `last_value` es menor que `max(id)`, la tercera:

```
SELECT max(id) FROM elections.pollsters;
SELECT last_value FROM pg_sequences WHERE schemaname || '.' || sequencename = pg_get_serial_sequence('elections.pollsters', 'id');
SELECT setval(pg_get_serial_sequence('elections.pollsters', 'id'), (SELECT max(id) FROM elections.pollsters));
```

Los ámbitos están aislados: uno que falla no detiene a los demás, y el job termina con error al final si alguno falló.

### Ejemplos

```
python job.py load '{"scopes":["es"],"overwrite":true}'
python job.py load '{"scopes":["es"],"force":true}'
python job.py load '{"scopes":["es"],"event_date":"2023-07-23","overwrite":true}'
python job.py load '{"scopes":"all","dry_run":true,"verbose":2}'
```

1. Recargar entero el ciclo de la próxima elección de `es`: la vía normal tras corregir sondeos.
2. Cargar sólo lo nuevo, dando de alta las encuestadoras y los medios que falten (revisar luego su `mtype`).
3. Recargar el ciclo de una elección pasada, con su fecha.
4. Ensayo en todos los ámbitos sin escribir nada, con una línea por fase y los nombres descartados. Los ámbitos cuyo
   próximo evento aún no tiene artículo de sondeos (hoy `es-an`, `es-ar`, `es-cl` y `es-ex`) terminan `skipped` y no
   cuentan como fallo.

### Parámetros

| Parámetro | Por defecto | Significado |
| --- | --- | --- |
| `what` | `["polls"]` | Acciones a ejecutar; hoy sólo `polls`. Una desconocida falla con `ValueError` antes de empezar |
| `scopes` | `["es"]` | Ámbitos, o `"all"` (`es` más los ámbitos con padre) |
| `event_date` | próximo evento de cada ámbito | Fecha ISO de la elección, para cargar un ciclo pasado. Un ámbito sin próximo evento, o cuyo evento no tiene artículo de sondeos en `wp-urls.json`, no lee nada: con `"all"` termina `skipped` (no es un fallo); nombrado en `scopes`, termina `failed` |
| `overwrite` | `false` | `false`: sólo los sondeos que no están en la base; `true`: borra el ciclo y lo reinserta entero |
| `force` | `false` | Dar de alta las encuestadoras y los medios nuevos y seguir, en vez de parar el ámbito; los partidos no se dan de alta nunca |
| `years` | `null` | Lista de años del artículo que se leen (`["2026"]`; los números se convierten), todos por defecto. No se combina con `overwrite`: el job falla con `ValueError` antes de empezar, porque `overwrite` borraría los demás años del ciclo |
| `dry_run` | `false` | Leer, resolver nombres e informar sin escribir nada (ni altas, ni sondeos, ni pesos) |
| `stop_on_error` | `false` | Parar al primer ámbito (o acción) que falla en vez de seguir con todos e informar al final |
| `verbose` | `1` | Detalle de la salida por consola (niveles abajo) |

Niveles de `verbose`:

| Nivel | Qué sale |
| --- | --- |
| 0 | Sólo la cabecera (`load polls: 1 ámbito`, con `· overwrite`, `· force` y `· dry run` si están activos) y el resumen final |
| 1 (por defecto) | Lo anterior más, por ámbito, `[i/n] ámbito: empezando`, el bloque de nombres sin mapear, los avisos en vivo (`· aviso:`, contados en la línea de resumen como "· n avisos") y la línea de resultado en el momento |
| 2 | Lo anterior más una línea por fase con sus segundos (`lectura`, `nombres`, `series`, `guardado`, `pesos`), los nombres descartados y la tabla de comprobación de partidos (sólo cuando se guarda, no en un `dry_run`) |
| 3 | Lo anterior más la salida propia del loader y del `Computer` (que reciben `verbose - 2`) |

### Estados y resumen

Cada ámbito termina `loaded`, `checked` (un `dry_run` que llega al final), `skipped` (con `"all"`, un ámbito sin
próximo evento o sin artículo de sondeos) o `failed`; `results[ámbito]` lleva el `status`, las cifras, las altas
(`added`) y los `warnings`. Las líneas del resumen tienen esta forma:

```
es: polls loaded (520 read, 4 saved, 2026-11-29) in 38 s
es: polls loaded (520 read, 520 saved, 2026-11-29, overwrite) in 61 s · 2 pollsters added, 1 sponsor added · 3 avisos
es: polls checked (520 read, 4 new, 2026-11-29, dry run) in 12 s
es: polls checked (520 read, 520 new, 2026-11-29, overwrite, dry run) in 12 s
es: polls failed (unmapped pollsters: Sumar; unmapped sponsors: Artículo 14)
es-md: polls failed (no polls article for 2027-05-23)
es-an: polls skipped (no polls article for 2030-06-16)
es-ex: polls skipped (no upcoming event)
```

Sin `overwrite` y sin sondeos nuevos no se escribe nada y la línea dice `0 saved`. Un ámbito fallido no detiene a los
demás; al final el job termina con `RuntimeError: load: failed scopes: es (polls)`. Los `skipped` no cuentan como
fallo. El aviso final, el recorte de Pushover y el código de salida son los de "Aviso final y código de salida"
en "Publicar".

En Docker: `RUN_JOB='load {"scopes":["es"],"overwrite":true}'`. El contenedor necesita salida HTTPS a Wikipedia.

## Calcular las series y los ratings

Enmienda 2026-10-17 (documentación). `python job.py compute '{...}'` (`mtpy/jobs/Compute.py`) recalcula en la base
de datos las tablas del modelo de cada ámbito, la secuencia de `notebooks/data-load/PollsCompute.ipynb`: es el paso
entre la carga y `publish`, cuyo pronóstico y análisis leen de ahí los pesos, los errores, la deriva, los efectos de
casa, el rebaño y los ratings. `load/run_load.py` lo llama en sus pasos `compute` y `ratings` para los autonómicos;
para `es`, o para recalcular sin volver a cargar, se lanza directamente. Lógica en `mtpy/lib/compute.py`
(`compute_scope`, `rate_scope` y `replicate_catalogues`).

### Qué hace cada acción y cuándo lanzarla

| Acción | Qué escribe | Cuándo lanzarla |
| --- | --- | --- |
| `catalogues` | Los catálogos versionados de `data/` (`save_catalogues()`): ámbitos, distritos y la réplica de la calidad previa (`elections.pollsters_quality`), de la que sale `pollsters.quality` de cada encuestadora con el criterio «Implantación» a hoy. Es una acción global: corre una sola vez, antes que las demás, sea cual sea `scopes` | Tras editar la rúbrica (`data/pollsters-quality-criteria.json`) o las evaluaciones (`data/pollsters-quality.csv`), o el catálogo de ámbitos y distritos; y siempre antes de `ratings`, que toma la calidad de ahí. Con `dry_run` solo valida los dos ficheros de la calidad, sin escribir |
| `compute` | Las series derivadas del ámbito, en uno de dos modos. `full`, en este orden: pesos, eventos destacados (`polls.featured`), pesos otra vez, errores, desviaciones, deriva, efectos de casa y rebaño (los pesos se calculan dos veces porque el destacado de cada sondeo copia el del evento, que a su vez necesita los pesos). `light`: una pasada de pesos sobre el ámbito entero y el rebaño de los ciclos sin resultado oficial (el que está en curso), lo único que cambian los sondeos del ciclo en curso (el peso de solape de un sondeo depende de sus vecinos del ciclo, y el Forecaster descarta un sondeo sin pesar; el rebaño de un ciclo se ajusta sólo con sus sondeos, así que el de los ciclos cerrados queda como estaba y lo rehace el `full`); los errores, las desviaciones, la deriva y los efectos de casa sólo cambian con un resultado nuevo, datos de ciclos pasados, los catálogos o el método, y quedan como estaban. Con `mode` `auto` (por defecto) el pipeline elige: `full` con `overwrite` o cuando una elección pendiente del ámbito tiene resultado oficial, `light` cuando lo pendiente son sólo ciclos sin resultado | Tras cargar sondeos nuevos del ámbito (el cuaderno de `es` y `run_load` ya lo lanzan; tras `python job.py load` hay que lanzarlo, y `update` lo encadena) y tras cargar los resultados de una elección, para que entre en los eventos destacados y en los errores (en `auto` sale `full` solo). Sólo corre en los ámbitos con algo cargado desde su último compute (marcas `loaded_at` y `computed_at` de `events`, que escriben los cargadores y el propio compute, en los dos modos), salvo con `overwrite`; el resto termina `skipped`, sea cual sea `mode` |
| `ratings` | Los ratings de las encuestadoras de las elecciones del ámbito, calculados con los sondeos de todos los ámbitos (`Computer.compute_ratings(scopes='all')`) | Tras `compute`, cuando han cambiado los errores de algún ámbito (una elección con resultados nuevos, sondeos corregidos). La web lee los ratings de la base en vivo (`/api/v1/ratings` y el ranking de `/casas`), así que el cambio se ve sin publicar nada |
| `average_errors` | Los errores del promedio de sondeos en las elecciones pasadas del ámbito (tabla `elections.average_errors`, ver más abajo): un ajuste del promedio por elección destacada con resultado y por horizonte (`Computer.compute_average_errors`) | Sólo para las opciones del método 15 (`error_model='average'` y `drift_scale='auto'` del `Simulator` y del backtest), que no son las de por defecto: el modelo publicado no la lee. Tras un compute `full` del ámbito, porque sus ajustes toman de la base el prior de los efectos de casa. Nunca se salta y no marca `computed_at` |

`what` admite las cuatro acciones y las ejecuta siempre en este orden: los catálogos una vez, la serie de todos los
ámbitos, los ratings de todos (cada rating lee los errores de todos los ámbitos y la calidad previa) y los errores
del promedio de todos. Después, `publish` con `forecast` y `analysis` para que el paquete use las tablas nuevas (ver
"Publicar", "Tras recalcular ratings"). Los ámbitos están aislados: uno que falla no detiene a los demás ni a la
acción siguiente, y el job termina con error al final si alguno falló.

### Ejemplos

```
python job.py compute '{"what":["compute","ratings"],"scopes":"all"}'
python job.py compute '{"what":["ratings"],"scopes":"all"}'
python job.py compute '{"what":["catalogues","ratings"],"scopes":"all"}'
python job.py compute '{"what":["catalogues"],"dry_run":true}'
python job.py compute '{"what":["compute"],"scopes":["es-md"],"dry_run":true,"verbose":2}'
python job.py compute '{"what":["compute"],"scopes":"all","overwrite":true}'
python job.py compute '{"what":["compute"],"scopes":["es"],"mode":"full"}'
python job.py compute '{"what":["average_errors"],"scopes":"all"}'
```

1. Series y ratings de `es` y de todos los ámbitos autonómicos: la rutina completa tras una carga (la serie en el
   modo que pida lo pendiente: `light` si sólo hay sondeos nuevos).
2. Solo los ratings, con las series ya calculadas.
3. Tras reevaluar la calidad previa (rúbrica o evaluaciones): los catálogos y después los ratings de todos los
   ámbitos con la calidad nueva. Luego, `publish` con `analysis`, `event` y `forecast`, y reiniciar la web.
4. Comprobar que la rúbrica y las evaluaciones son válidas sin escribir nada.
5. Ensayo: la serie de `es-md` sin escribir nada, con una línea por fase.
6. Recalcular las series de todos los ámbitos aunque no tengan nada cargado desde su último compute: tras un cambio
   de código o de `params.json` (en modo `full`).
7. La serie entera de `es` un día con sondeos nuevos en el que no basta el `light`; sin nada pendiente se salta igual
   (para eso, el ejemplo 6).
8. Rellenar la tabla de los errores del promedio de todos los ámbitos, tras un compute `full` de cada uno.

### Parámetros

| Parámetro | Por defecto | Significado |
| --- | --- | --- |
| `what` | `["compute", "ratings"]` | Acciones a ejecutar, `catalogues`, `compute`, `ratings` y/o `average_errors`; una desconocida falla con `ValueError` antes de empezar |
| `scopes` | `["es"]` | Ámbitos, o `"all"` (`es` más los ámbitos con padre) |
| `overwrite` | `false` | Computar la serie de todos los ámbitos aunque no tengan nada cargado desde su último compute (tras un cambio de código o de parámetros), en modo `full` con `mode` `auto`; sin él, el ámbito termina skipped |
| `mode` | `auto` | Fases de la serie: `auto` deja elegir al pipeline según lo pendiente (`full` con `overwrite` o con una elección pendiente con resultado oficial; `light` si no); `light` o `full` las fuerzan. No evita el salto de un ámbito sin nada pendiente; un `light` con una elección pendiente con resultado termina `failed` (`compute: light requested but a pending election has results (…): use full or auto`), porque marcaría el ámbito como computado sin los errores, el destacado, la deriva ni los efectos de casa de esa elección; un valor desconocido falla con `ValueError` antes de empezar |
| `dry_run` | `false` | Calcular sin escribir nada: `catalogues` sólo valida los ficheros de la calidad, la serie `full` se detiene tras las desviaciones y la `light` tras los pesos (deriva, efectos de casa y rebaño leen lo que guardan las fases anteriores), y `ratings` y `average_errors` calculan sin guardar |
| `stop_on_error` | `false` | Parar al primer ámbito (o acción) que falla en vez de seguir con todos e informar al final |
| `verbose` | `1` | Detalle de la salida por consola (niveles abajo) |

Niveles de `verbose`:

| Nivel | Qué sale |
| --- | --- |
| 0 | Sólo la cabecera de cada acción (`compute catálogos`, `compute series: 18 ámbitos`, `compute ratings: 18 ámbitos`, `compute errores del promedio: 18 ámbitos`; con `overwrite`, `· overwrite`; con `mode` forzado, `· light` o `· full`; con `dry_run`, `· dry run`) y el resumen final |
| 1 (por defecto) | Lo anterior más, por ámbito, `[i/n] ámbito: empezando`, la línea de resultado en el momento (con el modo de la serie y su razón) y los avisos del modelo en vivo (`· aviso:`, contados en la línea de resumen como "· n avisos") |
| 2 | Lo anterior más una línea por fase con sus segundos (`pesos`, `eventos destacados`, `errores`, `desviaciones`, `deriva`, `efectos de casa`, `rebaño` en `full`; `pesos` y `rebaño` en `light`; `ratings`; `errores del promedio`) |
| 3 | Lo anterior más la salida propia del `Computer` (que recibe `verbose - 2`) |

### Estados y resumen

Cada ámbito termina `computed`, `skipped` o `failed` en cada acción; `results[ámbito]` es el resultado de la última acción que
corrió sobre él (`status`, `action`, las cifras y los `warnings`); el de los catálogos va en
`results['catalogues']`. Las líneas del resumen tienen esta forma:

```
catalogues: saved (<ámbitos> scopes, <distritos> districts, <evaluaciones> quality evaluations, <encuestadoras> pollsters) in <s> s
catalogues: checked (<evaluaciones> quality evaluations, dry run) in <s> s
es: series computed (light, polls pending: <sondeos> polls, <elecciones> events) in <s> s
es: series computed (full, results pending: <sondeos> polls, <elecciones> events, <destacadas> featured) in <s> s
es: series computed (full, overwrite: <sondeos> polls, <elecciones> events, <destacadas> featured) in <s> s
es: ratings computed (<encuestadoras> pollsters, <elecciones> events) in <s> s
es: average errors computed (<filas> rows, <elecciones> events) in <s> s
es-md: series computed (light, requested: <sondeos> polls, <elecciones> events, dry run) in <s> s
es-ar: series failed (RuntimeError: ...)
es-md: series skipped (nothing loaded since the last compute)
```

La serie dice su modo y la razón: `polls pending` (sólo hay pendientes ciclos sin resultado), `results pending`
(alguna elección pendiente tiene resultado oficial), `overwrite` o `requested` (`mode` forzado); las elecciones
destacadas sólo salen en `full`, que es la única que las recalcula. Un `light` forzado con una elección pendiente con
resultado no corre: `es: series failed (ValueError: compute: light requested but a pending election has results
(2026-11-29): use full or auto)`. La última línea es la serie de un ámbito sin
nada cargado desde su último compute y sin `overwrite`: no se computa y no es un fallo, sea cual sea `mode`.
`ratings` y `average_errors` nunca se saltan. Tras el `ALTER TABLE elections.events ADD COLUMN loaded_at timestamp,
ADD COLUMN computed_at timestamp;` que crea las marcas, todas las elecciones cuentan como pendientes, las que tienen
resultado incluidas: el primer `compute` sin `overwrite` computa todos los ámbitos una vez, en `full`.

Un ámbito fallido no detiene a los demás ni a la acción siguiente (sus ratings se calculan igual); al final el job
termina con `RuntimeError: compute: failed scopes: es-ar (series)` (o `catalogues (catálogos)` si fallan los
catálogos, por ejemplo con un CSV de la calidad mal formado).
El aviso final, el recorte de Pushover y el código de salida son los de "Aviso final y código de salida"
en "Publicar".

La acción `average_errors` (método 15, desde 2026-11-01; acción aparte de `compute` desde 2026-11-03) rellena la
tabla `elections.average_errors` (la crea al guardar por primera vez, `save_average_errors_data` con
`create(replace=False)`, así que no hay paso de migración que lanzar antes): para cada elección destacada del ámbito y
cada horizonte del backtest, el error del promedio (modelo menos resultado) de cada partido principal, con su nivel y
el error estándar `s` de la regresión local, ajustado sin simular con la configuración del `Simulator`
(`Computer.compute_average_errors`). Se lanza después de un compute `full` del ámbito, porque el promedio toma de la
base el prior de los efectos de casa; con `dry_run` calcula sin guardar. Es lenta: unos 37 minutos en `es` (14
generales desde 1982 por seis horizontes), por eso ya no forma parte de la serie. Sólo la leen `error_model='average'`
y `drift_scale='auto'` del `Simulator` y del backtest; el modelo publicado no la usa mientras sus valores por defecto
sean `'polls'` y `None` (decisión del 02-11-2026, ver `docs/analisis-2026-09/metodo-15-calibracion.md`), así que hasta
entonces no hace falta lanzarla en la rutina.

En Docker: `RUN_JOB='compute {"what":["compute","ratings"],"scopes":"all"}'`.

## Backtest del modelo

Enmienda 2026-10-17. `python job.py backtest '{...}'` (`mtpy/jobs/Backtest.py`) ejecuta el backtest del modelo sobre
las elecciones pasadas y deja sus tablas en el sistema de ficheros de la app (S3 si `S3_BUCKET` está fijo, `files/`
si no) bajo `backtest/results/` (`es`) o `backtest/results/{ámbito}/` (los demás), que después convierte `publish
backtest` y de las que `publish event` saca el corte del modelo de cada elección. Es la forma job de
`backtest/run_backtest.py`, que sigue escribiendo en la carpeta `backtest/results` del repositorio, con las mismas
opciones (ahí
`--scopes all` son solo los autonómicos; en el job `"scopes": "all"` es `es` más los autonómicos, como en `publish` y
`compute`). Protocolo, métricas y ficheros en `backtest/README.md`; lógica en `mtpy/lib/backtest.py`
(`backtest_scope`, que ejecuta un ámbito y escribe su carpeta).

### Qué hace y cuándo lanzarlo

- Ámbito a ámbito evalúa fuera de muestra cada caso (elección × horizonte): congela el modelo en la fecha de corte,
  ajusta el promedio, simula el nowcast y la ejecución a horizonte y compara con el resultado oficial. Escribe las nueve
  tablas (`shares`, `seats`, `blocks`, `provinces`, `series`, `meta`, `metrics`, `by_horizon` y, desde 2026-11-01,
  `calibration`, el PIT de cada celda) y `run.json` (parámetros, elecciones y horizontes evaluados, commit —`GIT_COMMIT`
  en Docker— y estado de los sondeos en la base), sobrescribiendo la ejecución anterior del ámbito. La copia del
  repositorio no está al día con esto: la referencia de `es` en `backtest/results` es anterior a `error_model`,
  `drift_scale` y `tail_dof` (commit `45aaa8b`; su `meta.csv` no tiene esas columnas ni `drift_scale_rows`, y su
  `run.json` no tiene las claves, así que el `meta.params` de `publish backtest` sale de `BACKTEST_RUN_DEFAULTS`:
  `polls`, `None`, `None`, justo la configuración con que corrió), y las carpetas de los autonómicos no traen
  `calibration.csv` (ni las claves) hasta un `backtest` con `"scopes":"all"` en ECS, `backtest push` y `publish
  backtest`; hasta entonces la tarjeta «Fiabilidad de las bandas» de `/metodo/backtest` sólo enseña las generales y las
  provincias de `es`. `series.csv` (la serie diaria del promedio del horizonte más corto de cada elección, desde
  2026-10-19) no va en git (la copia del repositorio la excluye), pero vive con las demás tablas en el sistema de
  ficheros de la app, así que `publish event` ya no depende de la máquina que corrió el backtest.
- Dónde escribe: sin `out`, en el sistema de ficheros de la app. Con `S3_BUCKET` fijo es S3, tanto en una tarea de
  ECS como en el portátil con `deploy/elections.env`; sin él, `files/` en local. `out` sigue siendo una carpeta
  local: `"out":"backtest/results"` escribe la copia del repositorio y `"out":"backtest/results_comp"` una variante.
  `backtest/run_backtest.py` escribe siempre en la copia del repositorio (o en `--out`), y `publish` lee el sistema
  de ficheros de la app: tras una ejecución local, `push` (el script imprime la orden al terminar) o
  `"source":"backtest/results"` en `publish`.
- Cuándo: tras un cambio del método, antes de `publish` con `backtest` y `event` (ver "Publicar", "Tras un cambio
  del modelo"); comparar `by_horizon.csv` con la ejecución anterior es el criterio de aceptación de cada cambio del
  modelo. Necesita la base de datos (sondeos, resultados, ratings, deriva) y es el job más lento: `es` evalúa cinco
  elecciones por seis horizontes, con dos simulaciones de 1000 sorteos por caso.
- Los ámbitos están aislados: uno que falla no detiene a los demás y el job termina con error al final si alguno
  falló. Un ámbito sin elecciones evaluables, o sin ningún caso evaluado, queda `skipped` y no se escribe nada suyo.

### Ejemplos

```
python job.py backtest
python job.py backtest '{"scopes":"all","horizons":[6,30]}'
python job.py backtest '{"scopes":["es-md"],"events":["2023-05-28"],"n_sim":200,"verbose":2}'
python job.py backtest '{"scopes":["es"],"composition":"auto","out":"backtest/results_comp"}'
python job.py backtest '{"scopes":["es"],"config":"backtest/tuning/best.json","out":"backtest/results_tuned"}'
python job.py backtest '{"action":"push","scopes":"all"}'
python job.py backtest '{"action":"pull","scopes":"all"}'
```

1. Todo el backtest de `es`: las cinco generales desde 2015 a los seis horizontes, 1000 simulaciones por caso y modo.
2. `es` y todos los autonómicos a 6 y 30 días, cada uno en su carpeta.
3. Una elección de `es-md` con pocas simulaciones y la línea de cada caso: un ensayo.
4. Una variante del método (sorteo conjunto, M7) en otra carpeta local, para compararla sin pisar las tablas de la app.
   La siguiente línea hace lo mismo con la configuración afinada del promedio (método 14, ver "Afinar el promedio").
5. `push`: copia las diez tablas y ficheros de cada ámbito de la copia del repositorio (`backtest/results`) al
   sistema de ficheros de la app, y borra en el destino los que la copia no tiene; siembra S3. No ejecuta el modelo
   ni necesita la base.
6. `pull`: lo contrario, del sistema de ficheros de la app a la copia del repositorio, para revisar `by_horizon.csv`
   y hacer commit. Un ámbito sin tablas en el origen queda `skipped` y no toca nada.

### Parámetros

| Parámetro | Por defecto | Significado |
| --- | --- | --- |
| `scopes` | `["es"]` | Ámbitos, o `"all"` (`es` más los autonómicos) |
| `events` | según el ámbito | Elecciones a evaluar (`YYYY-MM-DD`), las mismas para todos los ámbitos; por defecto las cinco generales desde 2015 en `es` y las `featured` celebradas desde 2019 en un autonómico |
| `horizons` | `[6, 14, 30, 60, 90, 180]` | Horizontes en días |
| `n_sim` | `1000` | Simulaciones por caso y modo |
| `seed` | `42` | Semilla |
| `max_fc` | `10` | Pasos máximos del pronóstico |
| `nowcast_only` | `false` | Sin la ejecución a horizonte (columnas `_h`) |
| `house_effects` | `true` | Restar los efectos de casa (M6) |
| `industry_bias` | `false` | Desplazar el promedio por el sesgo del sector (M6) |
| `dispersion` | `true` | Ponderar cada casa por su muestra efectiva (M12) |
| `herding` | `true` | Rebajar el peso de las casas menos dispersas de lo que permite su muestra (M13) |
| `composition` | `null` | Sorteo conjunto de los partidos nacionales (M7): `"auto"` o una razón en (0, 1]; otro valor falla con `ValueError` antes de empezar |
| `regional_noise` | `true` | Oscilaciones por comunidad y provincia (M9) |
| `min_events` | `null` | Elecciones `featured` que necesita un autonómico para ajustar los estimadores con las propias en vez de con `es` (M11); `1` fuerza las propias |
| `error_model` | `"polls"` | El error terminal `e` (método 15): `"polls"`, el de los sondeos sueltos, o `"average"`, el del propio promedio (lee la tabla `average_errors`, que rellena la acción del mismo nombre del job `compute`; sin ella avisa y usa `"polls"`); otro valor falla con `ValueError` antes de empezar |
| `drift_scale` | `null` | Factor de la varianza de la deriva (método 15): `null` (1), `"auto"` (ajustado sobre `average_errors` con las elecciones anteriores) o un número positivo |
| `tail_dof` | `null` | Grados de libertad fijos de la t del sorteo y del abanico (método 15): `null` (los de la regresión) o un entero de al menos 2 |
| `flat_ratings` | `false` | Pesa todos los sondeos con rating 1 (fase C, método 16); excluyente con recompute_ratings |
| `rating_exponent` | `1.0` | Exponente del peso por rating de cada sondeo (fase C2a, método 16); 0 equivale a flat_ratings |
| `config` | `null` | Configuración del promedio (método 14): un diccionario o la ruta de un JSON (el `best.json` del job `tune`), validada antes de empezar. Sus parámetros van al `Simulator`, y sus `house_effects`, `dispersion`, `herding` y `max_fc` mandan (un indicador que la contradiga falla con `ValueError`); con `weights`, los pesos se recalculan en cada corte. `run.json` la guarda y `meta.csv` registra `config` (la etiqueta) y `n_overrides`. Su `reg_params` admite `field_days` (`true` o `false`): la cercanía de cada sondeo medida sobre los días de su trabajo de campo (método 20), activa por defecto en el modelo desde el 2026-12-01; con `false` se compara con la cercanía anterior. La ruta se lee del disco de quien corre el job (ver "Afinar el promedio") |
| `action` | `run` | `run` evalúa y escribe las tablas; `push` las copia de `out` (la copia del repositorio) al sistema de ficheros de la app; `pull`, al revés; otro valor falla con `ValueError` antes de empezar |
| `out` | sistema de ficheros de la app (`backtest/results`) | Carpeta local de resultados (`es` en la raíz, los demás en `out/{ámbito}`); con `push` y `pull` es la copia del repositorio y por defecto `backtest/results` |
| `stop_on_error` | `false` | Parar al primer ámbito (o acción) que falla en vez de seguir con todos e informar al final |
| `verbose` | `1` | Detalle de la salida por consola (niveles abajo) |

Niveles de `verbose`:

| Nivel | Qué sale |
| --- | --- |
| 0 | Sólo la cabecera (`backtest: 18 ámbitos · 1000 simulaciones · <destino>`; con `push` o `pull`, `backtest push: 18 ámbitos · backtest/results → s3://…/backtest/results`) y el resumen final |
| 1 (por defecto) | Lo anterior más, por ámbito, `[i/n] ámbito: empezando`, la línea de resultado en el momento, los avisos en vivo (`· aviso:`, los casos omitidos) y la tabla `by_horizon` |
| 2 | Lo anterior más la línea de cada caso del backtest (`Backtest 2023-07-23 at 6 days...`) |

### Estados y resumen

Cada ámbito termina `completed`, `skipped` (sin elecciones evaluables o sin ningún caso evaluado: no se escribe nada)
o `failed`; `results[ámbito]` lleva el `status`, las cifras (`n_cases`, `n_events`, `n_horizons`, `events`,
`horizons`, `folder`, `seconds`) o el `reason`, y los `warnings`. Los casos que el backtest omite por falta de
sondeos útiles (por ejemplo, un ciclo corto a 180 días) quedan en `meta.csv` con su motivo y salen como avisos del
ámbito, contados en la línea de resumen:

```
es: backtest completed (30 cases, 5 events, 6 horizons) in <s> s
es-md: backtest completed (6 cases, 3 events, 2 horizons) in <s> s · 2 avisos
es-ri: skipped (no elections to evaluate)
es-ar: failed (KeyError: 'x')
```

Con `push` y `pull` la línea de cada ámbito dice cuántos ficheros copió y cuántos borró en el destino:

```
es-md: backtest pushed (8 files, 1 removed) to s3://…/backtest/results/es-md
es-md: backtest pulled (9 files) to backtest/results/es-md
```

Un ámbito fallido no detiene a los demás; al final el job termina con `RuntimeError: backtest: failed scopes: es-ar`.
El aviso final, el recorte de Pushover y el código de salida son los de "Aviso final y código de salida"
en "Publicar".

En Docker: `RUN_JOB='backtest {"scopes":"all"}'`; en ECS, `python deploy/ecs/job.py backtest '{"scopes":"all"}'`
(ver "Jobs desde ECS").

### Tras un cambio del modelo

1. `python deploy/ecs/job.py backtest '{"scopes":"all"}'`: la tarea de ECS escribe las tablas en S3.
2. `set -a; . deploy/elections.env; set +a; python job.py backtest '{"action":"pull","scopes":"all"}'`: desde el
   portátil, las trae a la copia del repositorio (el `.env` de la raíz, que carga `mtpy.run()`, sirve igual si
   tiene `S3_BUCKET`). Revisar `by_horizon.csv` frente a la ejecución anterior y hacer commit.
3. `python deploy/ecs/job.py publish '{"what":["backtest","event"],"scopes":"all","event_date":"all"}'`.

**Siembra inicial**: con el código nuevo, antes de cualquier `publish backtest` o `publish event` (desde ECS o desde el
portátil con `S3_BUCKET` fijo), hay que sembrar S3 desde el portátil con

```
set -a; . deploy/elections.env; set +a; python job.py backtest '{"action":"push","scopes":"all"}'
```

que lee `backtest/results` del repositorio y escribe en S3 (el `.env` de la raíz, que carga `mtpy.run()`, sirve
igual si tiene `S3_BUCKET`). Sin ella S3 no tiene tablas: `publish event` rehúsa (`refused`, «run backtest push (or
force)») las fechas publicadas con modelo o serie en vez de republicarlas sin ellos; con `force` las publicaría con
`has_model: false`.

## Afinar el promedio

`python job.py tune '{...}'` (`mtpy/jobs/Tune.py`) afina la configuración del promedio con los sondeos publicados después de cada corte (método 14, `docs/analisis-2026-09/metodo-14-sondeos-futuros.md`). Es la forma job de `backtest/run_tuning.py`. Protocolo, tablas y coste en `backtest/README.md`, "Sondeos futuros"; lógica en `mtpy/lib/tuning.py`. Lee la base y no escribe en ella.

### Modos y acciones

| `mode` | Qué hace |
| --- | --- |
| `smoothing` | Fase 1: descenso sobre `bw`, `bw_cap`, `poly_deg`, `max_fc` y `wspan`, con efectos de casa, muestra efectiva y rebaño apagados. Escribe `best.json` |
| `shrinkage` | Fase 2: descenso sobre `tau`, `he_n_iter` y `herd_prior`, con todo encendido y desde el `best.json` de la fase 1. Con `cycles` es una parte de la fase: evalúa las 18 configuraciones del producto y no escribe `best.json` |
| `merge` | Une las partes de la fase 2 de la carpeta y repite el descenso: el mismo `best.json` que la fase de una vez |
| `check` | El `best.json` frente a la configuración vigente en los ciclos reservados (2023 y el ciclo en curso) |
| `evaluate` | Puntúa las configuraciones de `configs` (`"default"` o ajustes de la rejilla). Su `"default"` es `default_config()` tal cual, con los pesos guardados (miran al futuro); la fila `default` de `check` es el default normalizado, con los pesos recalculados en el corte: se llaman igual y no coinciden |

Acciones:

- `run` (por defecto) ejecuta el modo y escribe en el sistema de ficheros de la app (S3 con `S3_BUCKET`; `files/` sin él) bajo `backtest/tuning/` (`es` en la raíz, los demás en `{ámbito}/`), o en la carpeta local `out`.
- `push` copia las tablas de la copia del repositorio (`backtest/tuning`) a la app.
- `pull` las trae de la app a la copia del repositorio.

Otros parámetros:

- `scopes` (`["es"]` o `"all"`);
- `cycles`, `cut_days`, `horizons` (`[7, 28]`), `rounds` y `grid` (un subconjunto de `tuning.GRID`, sólo en los modos de búsqueda);
- `workers` (procesos para los cortes de cada evaluación; 1 por defecto);
- `stop_on_error` y `verbose` (0-2, los niveles de `backtest`).

Los ámbitos están aislados como en `backtest`. Un ámbito sin nada que afinar, o sin el `best.json` del que parten `shrinkage`, `check` y `merge`, queda `skipped`.

```
python job.py tune '{"scopes":["es"],"mode":"smoothing","workers":8}'
python job.py tune '{"scopes":["es"],"mode":"shrinkage","cycles":["2019-11-10"]}'
python job.py tune '{"scopes":["es"],"mode":"merge"}'
python job.py tune '{"scopes":["es"],"mode":"check","workers":8}'
python job.py tune '{"scopes":["es"],"mode":"evaluate","configs":["default",{"bw":["fixed",45]}]}'
python job.py tune '{"action":"pull","scopes":["es"]}'
```

Duraciones de `es` en el portátil con `"workers":8`: la fase 1 tardó 1,85 h, la fase 2 0,5 h y la comprobación 0,4 h. Cada corte tarda 6-7 s con los efectos apagados y 30-55 s con todo encendido. Repartir la fase 2 por ciclos en tareas de ECS cuesta el triple de CPU (18 configuraciones por parte en vez de 6).

### `config` en ECS

El job `backtest` lee la ruta de `config` del disco de quien lo corre:

- **En el portátil**, es la copia del repositorio.
- **En una tarea de ECS**, es la copia que lleva la imagen (`COPY . .`). No es el sistema de ficheros de la app, que es donde `tune` escribe `best.json` en S3.

Para correr en ECS el backtest de una configuración recién afinada, elige una de estas dos vías:

1. Tráela con `tune` `pull`, commitea `backtest/tuning/best.json` y reconstruye la imagen.
2. Pasa la configuración como diccionario en el JSON del job:

```
python deploy/ecs/job.py backtest '{"scopes":["es"],"config":{"reg_params":{"bw_cap":1.0},"house_effects":true,"he_params":{},"dispersion":true,"herding":true,"disp_params":{},"weights":{"wspan":4},"max_fc":0,"label":"bw_cap=1.0; max_fc=0"},"out":"backtest/results_phase1"}'
```

Ojo: con `out` la tarea escribe en su disco efímero, y al terminar no queda nada. No quites `out` para conservarlas: sin `out` el job escribe en S3 bajo `backtest/results` y pisa la referencia publicada. Los backtests con `config` se corren en el portátil, con `backtest/run_backtest.py --config ... --out backtest/results_<nombre>` (unos 50 minutos en `es`), y sus tablas se quedan en esa carpeta. El ejemplo de ECS sólo sirve para comprobar que la configuración corre.

Estado del 03-11-2026: la configuración afinada no cumple el criterio A8 y los valores por defecto no cambian. La siguiente revisión es tras el 29-N (método 14, «Decisión»).

## Publicar

`python job.py publish` lleva al paquete `site/v1` de `app.fs` lo que la web dibuja del modelo. Solo `forecast`
produce runs: ejecuta el modelo, escribe un run inmutable y mueve los punteros (`history.json` por ámbito y
`manifest.json`). El análisis de casas, las elecciones pasadas y el backtest (`analysis`, `event`, `backtest`) no son
runs: sobrescriben su carpeta y no tocan los punteros. `manifest`, `point` y `unpublish` solo mueven punteros.
Los estudios (`study`, enmienda 2026-10-20: hoy el del voto CERA) tampoco son runs: se calculan desde ficheros de
`data/cera/`, sobrescriben `studies/{estudio}/` y solo tocan su entrada del manifest (ver "Estudios").
Contrato de los ficheros: `docs/web/contrato.md`. El código está en el paquete `mtpy/lib/publish/` (`common`,
`forecast`, `analysis`, `backtest`, `events`, `studies` y `pointers`); el job lo usa como `publish`.

### Qué hace cada acción y cuándo lanzarla

Antes de publicar está la carga, que no es cosa de este job: `python job.py load` (la vía normal para `es`, ver
"Cargar los sondeos"), los notebooks de `notebooks/data-load/` y
`load/run_load.py` (para los autonómicos: `--what urls polls results compute ratings`) meten en la base los sondeos y
los resultados y recalculan ahí las series derivadas (pesos, errores, deriva, efectos de casa, herding) y los
ratings de las encuestadoras (el job `compute`; ver "Calcular las series y los ratings"). La web lee los ratings de la base en vivo (`/api/v1/ratings` y el ranking de `/casas`),
así que un recálculo de ratings se ve sin publicar nada. Todo lo demás sale del paquete y hay que publicarlo.

| Acción | Qué escribe | Cuándo lanzarla | Guarda LOREG | Punteros |
| --- | --- | --- | --- | --- |
| `forecast` | Un run inmutable por ámbito en `runs/{ámbito}/{run_id}/`: promedio de hoy, pronóstico de la elección, sondeos del ciclo y titular (páginas Promedios y Escaños, portada) | Cada vez que se cargan sondeos nuevos de un ámbito; a diario en campaña. Con `scopes: "all"` se publica un run nuevo en todos los ámbitos con sondeos (los que no tienen bastantes quedan `skipped`); con una lista, solo en esos | Sí | Mueve `latest` al run nuevo |
| `analysis` | `analysis/{ámbito}/`: efectos de casa del ciclo, herding, errores por sondeo de las elecciones pasadas y datos del estimador de error (tarjetas de `/casas`; histograma, diana y tabla de `/elecciones`); en `es` y sólo con `rating_check`, también `rating-check` (la validación del rating sobre las elecciones de todos los ámbitos: tarjeta «Cómo lo comprobamos» de `/metodo/rating`) | Con cada `forecast`, en la misma llamada (`"what":["forecast","analysis"]`); también tras un recálculo de ratings y tras cargar los resultados de una elección, porque entra en los errores históricos. Tras `compute ratings`, la de `es` con `"rating_check":true` para rehacer `rating-check`: la diaria (y `update`) no lo pasa y deja la parte anterior como estaba | Sí | No |
| `event` | `events/{ámbito}/{fecha}/`: error de cada encuestadora y de cada sondeo frente al resultado, los sondeos del ciclo tal como se publicaron, resultado oficial y lo que el modelo habría dicho a cada horizonte (detalle de `/elecciones?date=`) | Una vez por elección celebrada, con los resultados oficiales cargados (`event_date` obligatorio). De nuevo, con `"event_date":"all"`, si se corrigen sondeos de elecciones pasadas o se rehace el backtest, porque su parte "modelo" sale de `backtest/results` | No | No |
| `backtest` | `backtest/{ámbito}/`: las tablas de `backtest/results` (sistema de ficheros de la app, o la carpeta `source`) convertidas al paquete (`/metodo/backtest`) | Tras cada ejecución del job `backtest` (ver "Backtest del modelo"), es decir, cuando cambia el método. No ejecuta el modelo ni lee la base: solo convierte ficheros | No | No |
| `study` | `studies/{estudio}/`: las ocho partes del estudio con sus gemelos CSV (`meta`, `census`, `participation`, `vote`, `placement`, `prediction`, `sensitivity`, `check`), que leen `/analisis`, `/analisis/{estudio}` y la banda de Inicio. Hoy solo `voto-cera` | Cada mes, tras bajar el libro del INE (`run_load --what cera`); una vez, con `register`, para registrar la predicción antes del 29-N; y tras el escrutinio CERA, con los ficheros del 29-N cargados, para que aparezca la comprobación (ver "Estudios") | No | No |
| `manifest` | Solo `manifest.json` | Congelar y descongelar la web en la veda (`freeze`). `forecast` ya reescribe el manifest, así que sola solo hace falta para eso | No | Sí |
| `point` | Solo `manifest.json` | Volver a un run anterior sin borrar nada (`latest` nunca retrocede por sí solo) | No | Mueve `latest` al run indicado |
| `unpublish` | Borra la carpeta del run y reconstruye `history.json` | Retirar un run malo; si era `latest`, vuelve al anterior | No | Sí |

`what` admite las acciones de la tabla y las ejecuta en ese orden; `event` exige `event_date` y no se combina con
`forecast`, y `study` exige `study` (las tres cosas fallan con `ValueError` antes de empezar). `backtest` y `event` pueden ir en la misma
llamada: los dos leen `backtest/results` del sistema de ficheros de la app (o de la carpeta local `source`), no el paquete.

Rutina, por situación:

- **Campaña (a diario, hasta el 23 de noviembre)**: cargar los sondeos y lanzar dos llamadas: `es` con 10.000
  simulaciones, `{"what":["forecast","analysis"],"scopes":["es"],"n_sim":10000}` (unos 10 min), y los autonómicos
  con las 1.000 por defecto, `{"what":["forecast","analysis"],"scopes":["es-an","es-ar","es-as","es-ib","es-cn",
  "es-cb","es-cl","es-cm","es-ct","es-vc","es-ex","es-ga","es-md","es-mc","es-nc","es-pv","es-ri"]}` (o sólo los
  ámbitos con sondeos nuevos). En ECS son dos tareas, la segunda cuando termine la primera (ver "Jobs desde ECS"):
  `python deploy/ecs/job.py publish '{"what":["forecast","analysis"],"scopes":["es"],"n_sim":10000}' --follow` y
  después la del segundo JSON con `--follow`. Desde el 30 de octubre de 2026 `es` va con 10.000
  porque su P(mayoría) es el titular y con 1.000 depende de la semilla (±0,5 pp y extremos del rango 95 % que
  bailan hasta 3 escaños, medido con 10 semillas); con 10.000 el error baja a ±0,15 pp y ±0,3 escaños, con la
  mayoría en el 97,8 % de aquel día. El error crece al acercarse la probabilidad al 50 %: con la mayoría en el 88 %
  del 23 de noviembre es de ±0,3 pp (una desviación típica; ±0,6 al 95 %), y un ensayo con 40.000 simulaciones del
  26-11 (5 min y 2 GB en el portátil, `dist.json` de 1,3 MB por modo, las 10.000 primeras idénticas a las
  publicadas) dio 88,4 % donde las 10.000 dan 87,9 %. Por eso la web escribe las probabilidades sin decimales
  desde ese día y `es` sigue con 10.000. Los
  autonómicos no llevan probabilidades en titular y multiplicar por 5 su tiempo no compensa. Comprobar en el
  resumen que cada ámbito termina `published` y mirar los "· n avisos".
- **Veda (del 24 al 28)**: no se publica nada; `manifest` con `freeze` el 23 y la noche del 29 (ver "Veda"). La
  guarda rechaza `forecast` y `analysis` en todos los ámbitos hasta el 29 incluido.
- **Tras una elección**: cargar los resultados oficiales y lanzar `event` de esa fecha (no pasa por la guarda, así
  que puede ir la misma noche); desde el día siguiente (la guarda cubre el propio día de la elección), `analysis`
  para que sus errores entren en el histórico, y `forecast` cuando haya sondeos del ciclo siguiente.
- **Tras un cambio del modelo** (ver "Backtest del modelo", "Tras un cambio del modelo"): con el código nuevo y S3
  todavía sin sembrar, primero `python job.py backtest '{"action":"push","scopes":"all"}'` desde el portátil. Después
  `python deploy/ecs/job.py backtest '{"scopes":"all"}'`, `python job.py backtest '{"action":"pull","scopes":"all"}'`
  (revisar `by_horizon.csv` y hacer commit), `python deploy/ecs/job.py publish
  '{"what":["backtest","event"],"scopes":"all","event_date":"all"}'` y por último `forecast`, para que `latest` lleve
  el modelo nuevo.
- **Tras recalcular ratings** (`python job.py compute '{"what":["ratings"],"scopes":"all"}'`, `run_load --what
  ratings` o los notebooks de carga): el ranking de `/casas` cambia solo; `forecast` y `analysis` para que el paquete
  use los ratings nuevos, el `analysis` de `es` con `"rating_check":true` para rehacer la comprobación del rating
  (`python job.py publish '{"what":["analysis"],"scopes":["es"],"rating_check":true}'`).
- **Estudio del voto CERA**: cada mes, `python load/run_load.py --scopes es --what cera` (baja el libro del INE del
  año; confirmar el diff de `data/cera/ine/`) y `{"what":["study"],"study":"voto-cera"}`. Una sola vez, antes del
  29-N y con el árbol limpio, lo mismo con `"register":true` para registrar la predicción. Tras el escrutinio CERA,
  con los ficheros del 29-N en `data/`, publicar otra vez: la comprobación se rellena sola (ver "Estudios").
- **Incidencias**: `unpublish` para retirar un run malo o `point` para taparlo con uno anterior (ver "Retirada de
  un run"). `dry_run` ensaya `forecast`, `analysis`, `event` y `backtest` en `site-dry/v1` sin punteros (el manifest
  no se escribe); `backfill` reconstruye días pasados de la evolución (ver "Relleno retroactivo"); `force` salta la
  guarda y deja el run marcado con `meta.freeze: true`.

### Ejemplos

```
python job.py publish '{"what":["forecast"],"scopes":["es"]}'
python job.py publish '{"what":["forecast"],"scopes":"all"}'
python job.py publish '{"what":["manifest"],"freeze":{"active":true,"message":"..."}}'
python job.py publish '{"what":["point"],"scopes":["es"],"run":"20261007-141503"}'
python job.py publish '{"what":["unpublish"],"scopes":["es"],"run":"20261007-141503"}'
python job.py publish '{"what":["forecast"],"scopes":["es"],"n_sim":20,"dry_run":true}'
python job.py publish '{"what":["forecast"],"scopes":["es"],"backfill":{"from":"2026-10-05","to":"2026-10-08"}}'
python job.py publish '{"what":["analysis"],"scopes":"all"}'
python job.py publish '{"what":["backtest"],"scopes":["es"]}'
python job.py publish '{"what":["event"],"scopes":["es"],"event_date":"2023-07-23"}'
python job.py publish '{"what":["event"],"scopes":["es"],"event_date":"all"}'
python job.py publish '{"what":["backtest"],"scopes":"all"}'
python job.py publish '{"what":["forecast"],"scopes":["es"],"backfill":{"from":"2026-10-05","to":"2026-10-08","replace":true}}'
python job.py publish '{"what":["forecast", "analysis"],"scopes":["es"], "verbose": 3}'
python job.py publish '{"what":["study"],"study":"voto-cera"}'
python job.py publish '{"what":["study"],"study":"voto-cera","register":true}'
```

1. Publica el pronóstico de `es` (nowcast y forecast, 1000 simulaciones) y actualiza su entrada del manifest.
2. Lo mismo para `es` y todos los ámbitos autonómicos; los que no tienen sondeos quedan `skipped`.
3. Solo reescribe el manifest; con `freeze` activa o desactiva el aviso editorial de congelación.
4. Apunta el manifest de `es` a un run anterior (no borra nada).
5. Borra un run malo, reconstruye `history.json` y, si era el último, apunta al anterior (o quita el ámbito).
6. Ensayo: escribe en `site-dry/v1` con 20 simulaciones, sin `history.json` ni manifest.
7. Relleno retroactivo: un run por día del 5 al 8 de octubre de 2026, cada uno con solo los sondeos publicados
   hasta ese día (ver "Relleno retroactivo").
8. Análisis de casas de `es` y de todos los ámbitos autonómicos (enmienda 2026-10-10; ver "Análisis de casas").
9. Backtest del modelo de `es`, convertido desde `backtest/results` (enmienda 2026-10-11; ver "Backtest").
10. La elección general del 23 de julio de 2023 de `es` (enmienda 2026-10-11; ver "Elecciones pasadas").
11. Todas las elecciones `featured` de `es` anteriores a hoy.
12. El backtest de `es` y de todos los ámbitos autonómicos; los que no tienen resultados quedan `skipped`.
13. El mismo relleno que el 7 recalculando los días que ya existen (enmienda 2026-10-17; ver "Relleno retroactivo").
14. Pronóstico de `es` con análisis de casas y toda la salida del modelo por consola.
15. Calcula y publica el estudio del voto CERA; conserva el registro anterior si lo había (enmienda 2026-10-20;
    ver "Estudios").
16. Lo mismo registrando la predicción: exige el árbol limpio y falla si ya estaba registrada (salvo `force`).

### Parámetros

| Parámetro | Por defecto | Significado |
| --- | --- | --- |
| `what` | `["forecast"]` | Acciones a ejecutar |
| `scopes` | `["es"]` | Ámbitos, o `"all"` (`es` más los ámbitos con padre) |
| `event_date` | siguiente evento del ámbito | Fecha de la elección (`YYYY-MM-DD`; si no es una fecha ISO, el ámbito queda `failed`). Para `event` es obligatorio y admite una cadena, una lista de fechas o `"all"` (las elecciones `featured` del ámbito anteriores a hoy); una fecha no ISO deja el ámbito `failed` (enmienda 2026-10-11) |
| `n_sim` | `1000` | Simulaciones por modo; `es` se publica con `10000` desde el 30-10-2026 (ver "Campaña") |
| `seed` | `42` | Semilla |
| `drange` | `6` | Ventana de sondeos del pronóstico |
| `max_fc` | `10` | Pasos máximos del pronóstico |
| `alpha` | `0.05` | Nivel de los intervalos |
| `correctors` | `null` | Cambios sobre los correctores por defecto (`house_effects`, `dispersion`, `regional_noise` activos) |
| `freeze` | `null` | Aviso del manifest: `{"active": bool, "message": str}` y, opcional, `"since": "YYYY-MM-DD"` (la fecha que la web escribe en «congelado desde …»; sin ella la congelación no lleva fecha, enmienda 2026-11-25). La web enseña la congelación en los títulos («Pronóstico definitivo»); `message` queda en el manifest y la web ya no lo pinta (la barra amarilla de la veda se quitó el 2026-11-26) |
| `run` | `null` | `run_id` para `point` y `unpublish` (obligatorio en ambos) |
| `dry_run` | `false` | Escribir en `site-dry/v1` sin punteros |
| `force` | `false` | Publicar `forecast`/`analysis` dentro de la ventana LOREG; con `study` y `register`, sustituir un registro que ya existía (enmienda 2026-10-20); con `event`, publicar una fecha aunque falten las tablas del backtest y el evento en vivo tuviera el corte del modelo o la serie, que entonces se retiran (sin `force` la fecha queda `refused`; enmienda 2026-10-31) |
| `study` | `null` | Slug del estudio (hoy solo `voto-cera`). Obligatorio para `study` (enmienda 2026-10-20) |
| `register` | `false` | Con `study`, registrar la predicción del estudio (`registered_at`, `registered_commit`, `registered`); exige el árbol de git limpio y que no hubiera registro, salvo `force` (enmienda 2026-10-20; ver "Estudios") |
| `rating_check` | `false` | Con `analysis`, escribir también la parte `rating-check` (sólo en `es`; en otro ámbito se ignora sin error). Tarda unos 3 minutos contra la base y se calcula antes de escribir nada, así que un fallo deja el análisis publicado intacto; sin el flag, la parte anterior se queda. Lanzarlo tras `compute ratings` (enmienda 2026-11-04) |
| `backfill` | `null` | Relleno retroactivo (enmienda 2026-10-09): `{"from": "YYYY-MM-DD", "to": "YYYY-MM-DD"}`; `to` es opcional (por defecto `from`), `from <= to` y `to` anterior a hoy (Europe/Madrid): como mucho ayer, porque el pronóstico de hoy es la publicación normal. Con `backfill`, `forecast` publica un run por día en vez de uno de hoy; exige `forecast` en `what`. Con `"replace": true` (enmienda 2026-10-17), un día cuyo run ya existe se borra antes (como `unpublish`) y se recalcula en vez de saltarse |
| `source` | `backtest/results` del sistema de ficheros de la app | Carpeta local de resultados del backtest que leen `backtest` y el corte del modelo y la serie de `event`: `source` para `es` y `source/{ámbito}` para los demás; `"source":"backtest/results"` lee la copia del repositorio (enmiendas 2026-10-11 y 2026-10-31) |
| `today` | hoy (Europe/Madrid) | Solo para pruebas y ensayos (fija la fecha de la guarda LOREG, el tope de `backfill` y el ancla `as_of` del promedio, que se lee ese día y nunca después, `YYYY-MM-DD`; a diferencia de `force`, no deja huella en `meta.freeze`, pero un `today` pasado publica un run leído en el pasado) |
| `stop_on_error` | `false` | Parar al primer ámbito (o acción) que falla en vez de seguir con todos e informar al final; el manifest de los ámbitos ya publicados se escribe igualmente |
| `verbose` | `1` | Detalle de la salida por consola (niveles abajo) |

Niveles de `verbose`:

| Nivel | Qué sale |
| --- | --- |
| 0 | Sólo la cabecera de la acción (`publish forecast: 18 ámbitos · run …`) y el resumen final (con "· n avisos" en cada línea) |
| 1 (por defecto) | Lo anterior más, por ámbito, `[i/n] ámbito: empezando`, la línea de resultado en el momento y los avisos del modelo en vivo (en todas las acciones que recorren ámbitos) |
| 2 | Lo anterior más las líneas de fase del pronóstico (`simulador listo`, `promedio ajustado`, `simulación de hoy`, …) |
| 3 | Lo anterior más la salida propia del modelo (`Simulator`/`Computer`, que reciben `verbose - 2`) |

### Estados y resumen

Cada ámbito termina en `published`, `skipped` (sin evento próximo, sin sondeos o promedio no ajustable),
`refused` (guarda LOREG) o `failed` (cualquier otro error, incluido un fallo de validación del paquete; el
resto de ámbitos continúa). El job reúne un resumen de una línea por ámbito (el aviso final, más abajo):

```
es: published 20261008-181100 (as_of 2026-10-13, 315 polls) in 121 s
es-md: skipped (<motivo>)
es: refused (es 2026-11-29: inside the LOREG window (art. 69.7); pass force=true to publish)
es: failed (<Excepción>: <mensaje>)
es: published 20261005-120000 (as_of 2026-10-05, 290 polls, backfill 2026-10-05) in 118 s    # backfill, un día
es: skipped 2026-10-05 (run exists)                                                           # backfill, día ya publicado
es: failed 2026-10-06 (incomplete run exists; unpublish it first)                             # backfill, día a medias
es: published 20261007-141503          # point y unpublish
manifest: 1 scopes, freeze off
manifest: not written (dry run)
es: backtest published (28 cases, 5 elections) in 0 s                                         # backtest
<ámbito>: backtest skipped (no backtest results for <ámbito>)
es: event 2023-07-23 published (<n> polls, <n> pollsters) in <s> s                            # event, una línea por fecha
es: event 2020-01-01 skipped (2020-01-01 is not a featured election of es)
es: event all skipped (no past featured elections)
voto-cera: study published (sin registro, sin comprobar) in 4 s                             # study
voto-cera: study published (registrado el 2026-10-20, comprobado) in 4 s
voto-cera: study refused (study: register needs a clean tree)
voto-cera: study refused (study: already registered on 2026-10-20)
```

Con `event`, `results[ámbito]` es una lista con un resultado por fecha (`event_date`, `status`, ...). Con `study`,
`results[estudio]` lleva `status`, `registered_at`, `checked` y `seconds`; `refused` es aquí la negativa a registrar
(árbol sucio o registro previo sin `force`), no la guarda LOREG, y entonces no se escribe nada.

Si algún ámbito falla, el job termina con error (código de salida 1) después de escribir el manifest y
el resumen; un ámbito fallido conserva su entrada anterior en el manifest.

Con `backfill`, `results[ámbito]` es una lista con un resultado por día (`day`, `status`, ...) y el
resumen tiene una línea por día. Si un día falla a medias (queda la carpeta del run sin `headline.json`),
al repetir se informa `failed 2026-10-05 (incomplete run exists; unpublish it first)` y el job termina con
error: hay que retirarlo antes con `unpublish` (`{"what":["unpublish"],"scopes":["es"],"run":"20261005-120000"}`)
y volver a lanzar el relleno, o repetirlo con `"replace": true`, que lo retira y lo recalcula (enmienda 2026-10-17).
Los días completos se informan `skipped (run exists)`, o `published ... replaced` con `replace`.

#### Aviso final y código de salida

Los cuatro jobs (`load`, `compute`, `backtest` y `publish`) cierran igual. Con `stop_on_error` en `false` (por
defecto) un ámbito o una acción que falla no detiene a los demás y el fallo se informa al final; con `true` el job
para en el primero, y `publish` escribe igualmente el manifest de los ámbitos ya publicados.

El aviso (`alert`) es uno solo y final. Su primera línea es la cabecera: `<Job> job executed in <duración> :-)` si
todo fue bien, `<Job> job executed in <duración> with n failure(s)` si algo falló, o
`<Job> job interrupted after <duración>` si la tarea se detuvo. Siguen las líneas del resumen: primero las de los
ámbitos o acciones fallidos y después las demás, en el orden de ejecución. Pushover recibe como mucho 1.024
caracteres: si el texto se recorta, la última línea lo dice y remite al log
(`… (resumen recortado; el texto completo está en el log)`); el texto entero va siempre al `logger`. Un error de
Pushover se registra y nunca interrumpe el job.

Las líneas del resumen se imprimen por consola cuando el `logger` no las repite (`APP_VERBOSE` vacío); con
`APP_VERBOSE=1` salen una sola vez, por el `logger`.

El proceso termina con código de salida 1 si algún ámbito o acción falló, si el job reventó antes de empezar
(un `what` desconocido, un JSON mal formado, un `stop_on_error` que no es booleano: `ValueError: <job>:
stop_on_error must be true or false`) o si lo pararon con `SIGTERM` (la línea del resumen y del aviso es
`interrumpido en <pipeline>.<ámbito>: SIGTERM`); en cualquier otro caso, 0. Los `skipped` y los `refused` no son
fallos.

### Relleno retroactivo

`backfill` rellena la evolución de las publicaciones con runs "a fecha de" un día pasado:

- Un run por día del rango, con `run_id` `YYYYMMDD-120000` y `run_at` `YYYY-MM-DDT12:00:00Z`. El corte de
  sondeos es `drange`, derivado de `<día>` como hace el backtest: su límite inferior sube a los días entre
  `<día>` y `event_date`, así que solo entran los sondeos publicados hasta ese día (incluido) y los efectos de
  casa se reajustan con ellos; el simulador recibe además `limit_date=<día>`, que solo ancla `as_of` en ese
  día (no filtra sondeos). El run lleva `meta.limit_date = <día>`, la ventana efectiva en `meta.drange`
  (`[55, null]` para el 2026-10-05) y `headline.backfill = true` (y por tanto la fila de `history.json`).
- El peso por solape (`weight_over`) también es el de ese día (enmienda 2026-11-25): se calcula con los sondeos
  de la ventana del run y no con el guardado en la base, que conoce las olas publicadas después. Con el guardado,
  la última ola de un tracking a fecha del run quedaba a 0 por una ola posterior que el run no ve, y la casa
  contaba con un sondeo más antiguo o no contaba (en `es`, del 13 al 20 de noviembre de 2026, hasta 0,6 puntos
  en un partido). Los pesos por muestra y por rating siguen siendo los de hoy, y un run de hoy usa los pesos
  guardados. Las tablas `polls` y `weights` del run llevan el peso por solape de su día.
- Es una reconstrucción, no lo que se publicó entonces: usa los ratings, la deriva y el catálogo de hoy y el
  evento de hoy (2026-11-29), incluso para días anteriores a la convocatoria. La web los dibuja como puntos
  huecos con "estimación retrospectiva".
- Un día cuyo run ya existe se salta (`skipped`, "run exists"): repetir el relleno es idempotente y además
  reconstruye `history.json` y la entrada del manifest (con la misma regla de `latest`), así que un reintento
  repara unos punteros que quedaron a medias. Un run a medias (sin `headline.json`) no se salta: falla.
- Con `"replace": true` en `backfill` (enmienda 2026-10-17) no se salta nada: el run existente de cada día,
  completo o a medias, se borra como hace `unpublish` (se reconstruye `history.json` y, si era el `latest`,
  el manifest apunta al anterior) y el día se recalcula con el mismo `run_id`; el resultado lleva `replaced`
  y la línea de resumen ", replaced". El borrado va después de la guarda LOREG, así que un día rechazado
  conserva su run; si el nuevo run falla, el borrado ya no figura en `history.json` ni como `latest`, y
  repetir el relleno con `replace` recalcula el run a medias que dejó. Con `dry_run` solo se borra la
  carpeta de `site-dry/v1`.
- `latest` no retrocede: un relleno solo mueve el `latest` del ámbito si su run más nuevo tiene un `run_id`
  mayor que el actual (o no hay ninguno); si no, el manifest queda intacto, de modo que un run al que se
  volvió con `point` nunca se reactiva. Una publicación normal sigue apuntando al run recién producido.
  Excepción conocida (2026-10-09): si se vuelve con `point` a un día retrospectivo y después se repite el
  relleno de un rango que incluye un día retrospectivo posterior ya publicado, el reintento vuelve a dejar
  `latest` en ese día posterior (los reintentos reparan los punteros y no distinguen esa situación de un
  manifest a medias); en ese caso, repetir el `point`.
- `es` tarda unos 2 min por día contra la RDS. `to` tiene que ser como mucho ayer (hoy o después se
  rechaza): el pronóstico de hoy es la publicación normal, y un run a las 12:00 UTC de hoy se ordenaría de
  forma rara respecto a los runs reales de hoy.
- La guarda LOREG se aplica al momento de la publicación (el hoy real), como en cualquier publicación.
- `point`, `unpublish`, `manifest` y `dry_run` no cambian (`dry_run` con `backfill` escribe en `site-dry/v1`
  sin punteros).

### Análisis de casas

Enmienda 2026-10-10 (fase 4). `{"what":["analysis"],"scopes":"all"}` calcula, para cada ámbito, el análisis de
casas que lee la página `/casas` (efectos de casa, herding, errores de los sondeos y datos del estimador de
error) y lo escribe bajo `analysis/{ámbito}/` del paquete (formato en "Análisis" de `docs/web/contrato.md`):

- Sobrescribe el análisis anterior del ámbito (no hay runs ni histórico) y escribe `meta.json` el último: un
  análisis sin `meta.json` está incompleto y la API responde 404 `analysis not published`. Si el cálculo falla
  a medias, quedan partes nuevas junto a las viejas y manda `meta.json`.
- No toca el manifest ni los punteros, pasa por la guarda LOREG (ver "Guarda LOREG") y con `dry_run` escribe en `site-dry/v1/analysis/`.
- Cada ámbito termina `published`, `skipped` (sin sondeos del siguiente evento), `refused` (guarda LOREG) o `failed`; el resto continúa y
  el job termina con error si alguno falla. Resumen de una línea por ámbito, por ejemplo
  `es: analysis published (event 2026-11-29, <n> pollsters) in <s> s` o `es-md: analysis skipped (<motivo>)`.
- Duración estimada de ≈ 1,5 min por ámbito (el análisis de `es` tardó 44 s en el test de integración contra la
  RDS). Va bien a mano o desde la imagen, igual que `forecast`.
- Cadencia: repetirlo tras cada carga de sondeos (lo normal es en la misma llamada que `forecast`), tras cada
  recálculo de ratings (`run_load --what ratings` o los notebooks de carga) y tras cargar los resultados de una
  elección; el análisis no se actualiza solo (ver "Qué hace cada acción y cuándo lanzarla").

Publicar en local o en S3 funciona como para `forecast` (ver abajo; en local, `S3_BUCKET=` delante):

```
S3_BUCKET= python job.py publish '{"what":["analysis"],"scopes":["es"]}'
set -a; . deploy/elections.env; set +a; python job.py publish '{"what":["analysis"],"scopes":"all"}'
```

### Elecciones pasadas

Enmienda 2026-10-11 (fase 5). `{"what":["event"],"scopes":["es"],"event_date":...}` publica, para cada fecha, la
elección pasada que lee `/elecciones?date=` bajo `events/{ámbito}/{fecha}/` del paquete (formato en "Eventos" de
`docs/web/contrato.md`): el error de cada casa y de cada sondeo frente al resultado (un `Computer` de esa elección
sola, como `notebooks/PollstersEvent.ipynb`), los sondeos del ciclo tal como se publicaron, con los escaños de las casas
que los dan (parte `cycle`, desde 2026-10-14: la tabla "Todas las encuestas" del detalle), el resultado oficial
(región 0), el corte del backtest del modelo de esa elección (del sistema de ficheros de la app, o de `source`;
vacío si el backtest no la tiene) y la serie
diaria del promedio del modelo del horizonte más corto del backtest (parte `series`, desde 2026-10-19: la curva
"Promedio de sondeos" del detalle), solo si las tablas del backtest (sistema de ficheros de la app, o la carpeta
local `source`) tienen `series.csv`
(fuera de git, pero ya no ata la publicación a la máquina del backtest; sin ella la parte no se escribe y se borra la
de una publicación anterior), con el
error del sector en `meta.summary`:

- `event_date` es una fecha, una lista de fechas o `"all"` (las elecciones `featured` del ámbito anteriores a hoy).
  Lee la base (elecciones, resultados y sondeos): en local, la del `.env` de la raíz.
- Sobrescribe la publicación anterior de la fecha y escribe `meta.json` el último: una elección sin `meta.json` está
  incompleta y la API responde 404 `event not published`. Al republicar se borran los gemelos `model-*` cuyas tablas
  ya no están. No toca el manifest ni los punteros, no tiene guarda LOREG y con `dry_run` escribe en
  `site-dry/v1/events/`.
- Lee las tablas del backtest antes de escribir nada. Si la publicación en vivo de la fecha tiene el corte del
  modelo (`has_model`) o la serie y las tablas encontradas no los tienen (casi siempre, un S3 sin `push`), la fecha
  queda `refused` (`backtest tables for {ámbito} missing in {carpeta}: run backtest push (or force)`) y no se toca;
  `"force":true` la publica igualmente, sin modelo ni serie.
- Cada fecha termina `published`, `skipped` (no es una elección `featured` del ámbito, no tiene resultados oficiales
  o no tiene sondeos), `refused` o `failed`; el resto continúa y el job termina con error si alguna falla.
- Una elección de `es` tardó 15 s en el test de integración contra la RDS (2026-10-11).
- Cuándo relanzar: tras cargar los resultados oficiales de una elección (y tras corregir sus sondeos) y tras un
  nuevo backtest, porque el corte del modelo y la serie salen de sus tablas. Las del job `backtest` en ECS ya están
  en S3; las de `backtest/run_backtest.py` van a la copia del repositorio, así que antes `push` (con `S3_BUCKET`) o
  `"source":"backtest/results"` en `publish`. `series.csv` ya no ata `publish event` a la máquina del backtest. Y
  una vez con `"event_date":"all"` en cada ámbito tras desplegar la fase 7e, para que las elecciones ya publicadas
  tengan la parte `cycle` (hasta entonces su detalle avisa de que los sondeos del ciclo no están publicados); y otra
  vez, tras correr el backtest con la serie (2026-10-19), para que tengan la parte `series` (hasta entonces el
  detalle avisa de que el promedio del ciclo no está publicado).

### Backtest

Enmienda 2026-10-11 (fase 5). `{"what":["backtest"],"scopes":["es"]}` convierte las tablas que deja
el job `backtest` (`backtest/results/` del sistema de ficheros de la app para `es`, `backtest/results/{ámbito}/`
para los autonómicos, o la carpeta local `source`; ver "Backtest del modelo") en `backtest/{ámbito}/` del paquete (`meta`, `metrics`, `by-horizon`, `blocks`, `shares`, `seats` y, si la carpeta
trae `calibration.csv`, `calibration`, con sus gemelos CSV; formato en "Backtest" de `docs/web/contrato.md`), que lee `/modelo`:

- **No necesita base de datos** ni ejecuta el modelo: solo lee las tablas del backtest (del sistema de ficheros de la app
  o de `source`) y tarda menos de un segundo por ámbito.
- Sobrescribe el backtest anterior del ámbito y escribe `meta.json` el último. No toca el manifest ni los punteros y
  con `dry_run` escribe en `site-dry/v1/backtest/`.
- Cada ámbito termina `published`, `skipped` (sin `metrics.csv` en su carpeta: `no backtest results for {ámbito}`) o
  `failed`.
- Cuándo relanzar: tras cada nueva ejecución del job `backtest` (ver "Backtest del modelo"), y
  después `publish event` de las elecciones afectadas para refrescar su corte del modelo.
- **Caso `ban`.** `backtest {"scopes":["es"],"ban":true}` añade, por cada elección con sondeos publicados durante la
  veda, un caso a horizonte 0 con ellos dentro; sus filas de `shares` van a `ban.csv`, aparte de las métricas (que no se
  mueven), y `run.json` registra el flag. Sin el flag se borra el `ban.csv` anterior. `publish backtest` no lo publica
  como parte: lo lee `publish event`, que lo pone en la clave `ban` de `model` de la elección; el estudio `andorra` lo
  lee de ahí. Se corre en el portátil sobre la copia del repositorio (`"out":"backtest/results"`, el flujo de
  "Backtest del modelo"), se comprueba y después se siembra:

  ```
  cp backtest/results/series.csv /tmp/series-antes.csv
  python job.py backtest '{"scopes":["es"],"ban":true,"out":"backtest/results"}'
  git diff --stat backtest/results; cmp backtest/results/series.csv /tmp/series-antes.csv
  set -a; . deploy/elections.env; set +a; python job.py backtest '{"action":"push","scopes":["es"]}'
  ```

  La comprobación de identidad espera `metrics.csv`, `by_horizon.csv`, `shares.csv` y `series.csv` sin cambios y sólo
  `ban.csv` y `run.json` nuevos o cambiados (`meta.csv`, como mucho en `seconds` y en columnas de parámetros nuevas);
  si cambia algo más, parar antes del `push`. Después, commit de `ban.csv` con `run.json` y `publish event` de las
  elecciones. **Sin `out` no**: el job escribiría en el sistema de ficheros de la app (S3 con `S3_BUCKET`, `files/` sin
  él) y el `push`, que replica en él la copia del repositorio y borra lo que ésta no tiene, se llevaría el `ban.csv`.

Publicar en local o en S3 funciona como para `forecast` (en local, `S3_BUCKET=` delante; sin `source`, `publish
backtest` y `publish event` leen las tablas del mismo sistema de ficheros que escribe el job `backtest`, y con
`S3_BUCKET=` vacío salen de `files/`, no de la copia del repositorio: para eso, `source`):

```
S3_BUCKET= python job.py publish '{"what":["backtest"],"scopes":["es"],"source":"backtest/results"}'
set -a; . deploy/elections.env; set +a; python job.py publish '{"what":["backtest"],"scopes":"all"}'
set -a; . deploy/elections.env; set +a; python job.py publish '{"what":["event"],"scopes":["es"],"event_date":"all"}'
```

### Estudios

Enmienda 2026-10-20 (análisis del voto CERA). `{"what":["study"],"study":"voto-cera"}` calcula el estudio del voto
CERA (`mtpy/lib/studies/cera/`) desde los ficheros de `data/cera/` (censo mensual y tablas de la convocatoria del
INE, escrutinios CERA de Interior, autonómicas, consulados y `params.json`; ver `data/README.md`) y lo escribe en
`studies/voto-cera/` del paquete: las partes `census`, `participation`, `vote`, `placement`, `prediction`,
`sensitivity` y `check`, cada una con sus gemelos CSV, y `meta` la última (formato en "Estudios" de
`docs/web/contrato.md`). Lo leen `/analisis`, `/analisis/voto-cera`, la banda "Análisis" de Inicio y
`/api/v1/studies[/{estudio}/{parte}]`.

- **No necesita base de datos** ni ejecuta el modelo: solo lee ficheros del repositorio y tarda unos segundos.
- Sobrescribe el estudio anterior y actualiza su entrada `manifest.studies` (`published_at`, `registered_at`,
  `checked`); no toca runs, análisis ni punteros. Con `dry_run` escribe en `site-dry/v1/studies/`. No pasa por la
  guarda LOREG porque no publica sondeos.
- **Antes de publicar**, `python load/run_load.py --scopes es --what cera` baja a `data/cera/ine/` el libro mensual
  del INE del año en curso y las tablas de la convocatoria que falten (ignora `--scopes`). Los ficheros van en git:
  revisar el diff y confirmarlo, sobre todo antes de registrar.
- **Registro de la predicción** (`"register":true`): escribe en `meta` `registered_at` (la fecha del día),
  `registered_commit` (el commit corto de `HEAD`) y `registered` (la afirmación comprobable con su umbral y los
  escaños proyectados). Exige el árbol de git limpio (`git status --porcelain` vacío, también sin ficheros nuevos
  sin seguimiento) y que no hubiera registro; si no, el estudio termina `refused` y no se escribe nada. Con
  `"force":true` sustituye el registro conservando `registered_at` y anotando `registered_changed_at`. Las
  publicaciones posteriores sin `register` conservan el registro (leen el `meta` anterior). Sin registro, la página
  presenta la predicción como borrador.
- **Comprobación tras el 29-N**: con `data/cera/escrutinio/es-2026-11-29.csv` y su entrada en
  `candidatures.json` (sin ella el cálculo para), y `infoelectoral/es/PROV_02_202611_1.xlsx` con su `.json`
  cargados como en cada elección, la siguiente publicación rellena la parte `check` y `checked_at`. Cotejar antes
  `params.blocks` con las siglas de 2026: una sigla de izquierda fuera de los bloques cae en «Otros» y altera el
  saldo que decide el acierto. Mientras falte el escrutinio, la publicación lo deja fuera y lo anota en
  `meta.skipped_scrutinies`.
- Cada estudio termina `published`, `refused` (solo el registro) o `failed`; el resumen dice si está registrado y
  comprobado (`voto-cera: study published (registrado el 2026-10-20, sin comprobar) in 4 s`).

**Sesgo del CIS.** `{"what":["study"],"study":"sesgo-cis"}` calcula «El sesgo del CIS de Tezanos»
(`mtpy/lib/studies/lean/`) y lo escribe en `studies/sesgo-cis/` (partes `summary`, `elections`, `houses`, `matrix` y
`election` con sus gemelos CSV, y `meta` la última). **Sólo lee partes ya publicadas** del paquete vivo (`site/v1/`,
también con `dry_run`): los análisis de los ámbitos, las elecciones y sus resultados; por eso hay que publicarlos
antes, y en una cadena va tras el análisis: `["analysis","study"]`. No necesita base de datos ni tiene registro
(`"register":true` termina `refused` y no se escribe nada) ni comprobación (`checked` es siempre falso).

**Rebaño en la recta final.** `{"what":["study"],"study":"rebano"}` calcula «¿Se copian las encuestadoras en la recta
final?» (`mtpy/lib/studies/herd/`) desde los sondeos de cada ciclo de las generales (`cycle`), las curvas publicadas del
promedio (`series` de la elección y del run `latest`), los errores por casa (`pollsters`) y el rebaño del análisis
nacional (`herding`); sin base de datos ni registro.

**Voto oculto.** `{"what":["study"],"study":"voto-oculto"}` calcula «¿Voto oculto de quién?» (`mtpy/lib/studies/shy/`)
desde los sondeos finales (`cycle`) y los resultados (`results`) de todas las elecciones publicadas de los ámbitos del
catálogo y los sondeos del run `latest` de `es` (`polls`), con los linajes y la tabla del Gobierno de
`data/voto-oculto/`; sin base de datos ni registro; es un estudio vivo (`studies` lo republica en cada `update`).

**Mercado de la fruta.** `{"what":["study"],"study":"andorra"}` calcula «El mercado de la fruta en Andorra»
(`mtpy/lib/studies/ban/`: los sondeos «clandestinos», los hechos durante la veda, se publiquen fuera de España esos
días o en España al cerrar las urnas, frente al último legal de cada casa y frente al promedio congelado) y lo escribe en `studies/andorra/` (partes `summary`, `pairs`, `elections`, `cells`,
`houses` y `latest` con sus gemelos CSV, y `meta` la última). Es vivo, como el rebaño: lo republica `studies`. **Sólo lee
partes ya publicadas** del paquete vivo: de cada elección, `meta`, `ban`, `pollsters`, `results` y `model` (con la
clave `ban` del backtest), y el run de `es` para la elección en curso; sin base de datos ni registro. Tras el 29-N: añadir
`2026-11-29` a `DEFAULT_EVENTS` (`mtpy/lib/backtest.py`), `backtest {"scopes":["es"],"ban":true,"out":"backtest/results"}`
en el portátil (con `out`: ver "Caso `ban`" en "Backtest"), `git diff backtest/results` (sólo filas nuevas de
`2026-11-29`, más `by_horizon.csv` y `run.json`), `backtest push`, commit de `backtest/results`, `publish event
es/2026-11-29` y `publish study andorra`.

**`studies`** republica, una vez por job y sin ámbito, los estudios vivos (`sesgo-cis`, `rebano`, `voto-oculto` y
`andorra`, los de `live` en `publish.STUDY_RUNNERS`), y es el último paso de `update`: la tarea diaria recalcula la
página con el run del día.

Publicar en local o en S3 funciona como para `forecast` (en local, `S3_BUCKET=` delante):

```
S3_BUCKET= python job.py publish '{"what":["study"],"study":"voto-cera"}'
S3_BUCKET= python job.py publish '{"what":["study"],"study":"sesgo-cis"}'
S3_BUCKET= python job.py publish '{"what":["analysis","study"],"scopes":"all","study":"sesgo-cis"}'
S3_BUCKET= python job.py publish '{"what":["study"],"study":"rebano"}'
S3_BUCKET= python job.py publish '{"what":["study"],"study":"voto-oculto"}'
S3_BUCKET= python job.py publish '{"what":["study"],"study":"andorra"}'
S3_BUCKET= python job.py publish '{"what":["analysis","studies"],"scopes":["es"]}'
set -a; . deploy/elections.env; set +a; python job.py publish '{"what":["study"],"study":"voto-cera","register":true}'
```

### Publicar en local

Con `S3_BUCKET` vacío, `mtpy.run()` construye el sistema de ficheros local y el paquete queda en
`files/site/v1`. Si el `.env` de la raíz define `S3_BUCKET`, hay que anteponer `S3_BUCKET=` (vacío) al
comando, porque `load_dotenv` no pisa las variables ya exportadas y, sin ello, se publicaría en el bucket:

```
S3_BUCKET= python job.py publish '{"what":["forecast"],"scopes":["es"],"n_sim":20,"dry_run":true}'
S3_BUCKET= python job.py publish '{"what":["forecast"],"scopes":["es"]}'
S3_BUCKET= python job.py publish '{"what":["forecast"],"scopes":["es"],"backfill":{"from":"2026-10-05","to":"2026-10-08"}}'
```

El paquete local lee la base de datos configurada en el `.env` de la raíz.

### Publicar en S3 contra la RDS

Desde el portátil:

```
set -a; . deploy/elections.env; set +a; python job.py publish '{"what":["forecast"],"scopes":["es"]}'
set -a; . deploy/elections.env; set +a; python job.py publish '{"what":["forecast"],"scopes":["es"],"backfill":{"from":"2026-10-05","to":"2026-10-08"}}'
```

Un run retrospectivo es una reconstrucción (ratings, deriva y catálogo de hoy; solo los sondeos publicados
hasta ese día), `es` tarda unos 2 min por día, los días ya publicados se saltan y `latest` no retrocede
(ver "Relleno retroactivo").

Desde la imagen (`RUN_JOB` es el nombre del job, la primera palabra, y después el JSON, que puede llevar espacios:
`init.sh` lo pasa como un solo argumento; enmienda 2026-10-13, revisión final):

```
docker run --rm --env-file deploy/elections.env -e RUN_JOB='publish {"what":["forecast"],"scopes":["es"]}' elections-model:<tag>
```

Antes de la primera publicación a S3, `check_s3` debe dar `OK` en todos los pasos.

### Jobs desde ECS

Cualquier job (`load`, `compute`, `backtest`, `publish`, `update`) corre como una tarea puntual de ECS Fargate que lanza
`deploy/ecs/job.py` desde el portátil, con las credenciales de AWS de tu perfil (la cadena normal de boto3; no
importa `mtpy`). Sus claves `ECS_*` van en `deploy/elections.env`, el fichero de configuración general (ver
"Fichero de configuración").

```
python deploy/ecs/job.py --register
python deploy/ecs/job.py publish '{"what":["forecast","analysis"],"scopes":["es"],"n_sim":10000}' --follow
python deploy/ecs/job.py backtest '{"scopes":"all"}'
python deploy/ecs/job.py update '{"scopes":["es"],"n_sim":10000}' --follow
```

- `--register` crea la definición `elections-model-job` (o una revisión nueva) derivándola de la definición viva del
  servicio web: mismo fichero de entorno, roles, imagen y grupo de logs, 2 vCPU y 4 GB, sin puertos, `RUN_JOB`
  vacío, `DB_STATEMENT_TIMEOUT` vacío (el timeout de la web nunca se aplica a los jobs) y prefijo de logs `job`.
  Imprime `registered elections-model-job:<revisión>`. Se ejecuta la primera vez y, con la etiqueta `latest`, sólo
  cuando cambia la definición de la web (el ARN del fichero de entorno, los roles o el nombre de la imagen), no con
  cada imagen nueva. Si el clúster no tiene el servicio sale con código 1 (`service … not found in cluster …`).
- El lanzador exige el nombre del job; el JSON, en una sola línea (`init.sh` pasa a Python todo lo que sigue al
  primer espacio como un solo argumento). Rechaza con código 2 un job vacío, un JSON mal formado o de varias líneas,
  `load` con `params` en `what` (reescribe `data/params.json` y se lanza en el portátil con `python job.py load
  '{"what":["params"]}'`), `backtest` con `action` `push` o `pull` o con `out` (usan la copia del repositorio) y el
  job `pipeline` con `select` `load.params`, o `backtest.backtest` con esas acciones o con `out`.
- Toma la red (subredes, grupos de seguridad e IP pública) del despliegue actual del servicio; `ECS_SUBNETS`,
  `ECS_SECURITY_GROUPS` y `ECS_PUBLIC_IP` de `deploy/elections.env` la sustituyen si se rellenan. Lanza la tarea con el
  override `RUN_JOB='<job> <json>'` y la definición `ECS_TASK_FAMILY` (`elections-model-job`).
- `--cpu <vCPU>` y `--memory <GB>` cambian el tamaño sólo para esa tarea, sin tocar la definición (2 vCPU y 4 GB):
  `python deploy/ecs/job.py update '{"scopes":["es"],"n_sim":10000}' --cpu 4 --follow`. `--cpu` admite 1, 2, 4, 8 o
  16 y, sin `--memory`, pide 2 GB por vCPU; `--memory` sola deja la CPU de la definición. Un valor no válido sale
  con código 2 sin lanzar nada, igual que cualquiera de las dos con `--register`; las combinaciones que admite
  Fargate las comprueba AWS al lanzar (código 1 con su motivo).
- Imprime `task <id>`, el comando `aws logs tail /ecs/elections-model --log-stream-names job/Main/<id> --follow
  --since 1h` y, si `AWS_REGION` está definida, el enlace a la tarea en la consola de ECS. Si ECS no puede arrancarla
  (`failures` en la respuesta) o AWS devuelve un error del cliente, imprime el motivo y sale con código 1.
- Sin `--follow` termina al lanzar la tarea (código 0). Con `--follow` sigue el flujo `job/Main/<id>` hasta que la
  tarea se detiene, imprime `stopped: <motivo>` y sale con el código de salida del contenedor, que es el del job
  (1 si ECS no lo da). Se puede cerrar la terminal sin `--follow`: la tarea sigue y el aviso llega igual.
- **Dónde está el log**: grupo `/ecs/elections-model`, flujo `job/Main/<id>`. Hay una sola copia de cada línea:
  `CWL_GROUP` está vacío y `awslogs` captura la salida estándar (ver "Despliegue en ECS").
- **El aviso**: el job envía un único aviso de Pushover al final, con la cabecera y los fallos delante y como mucho
  1.024 caracteres; un job que no puede ni construirse (nombre desconocido, JSON roto) avisa igualmente. Las reglas
  están en "Aviso final y código de salida".
- **Códigos de salida**: el job termina con 1 si algún ámbito o acción falló, si reventó antes de empezar o si lo
  pararon con `SIGTERM`, y con 0 en otro caso; ECS lo recoge como código del contenedor. El lanzador sale con 2 por un
  error de uso o de configuración (`deploy/elections.env` ausente o sin `ECS_CLUSTER` y `ECS_SERVICE`), con 1 si la tarea no
  arranca y, con `--follow`, con el del contenedor.
- **`stop_on_error`** va dentro del JSON del job, como en local: con `true` la tarea para en el primer ámbito que
  falla (y `publish` escribe igualmente el manifest de los ya publicados).
- **Una publicación cada vez**: el manifest es un leer-modificar-escribir sin bloqueo, así que dos tareas de
  `publish` a la vez pueden pisarse. Lanza la segunda cuando termine la primera (`--follow` en la primera, o espera
  al aviso).
- **Parar una tarea**: `aws ecs stop-task --cluster elections-model-cluster --task <id>` manda `SIGTERM` a Python
  (`init.sh` usa `exec`), que cierra con el aviso `interrumpido` y código 1. Un run a medias queda sin `headline.json`: se retira
  con `unpublish` (ver "Retirada de un run").
- **Qué corre en ECS y qué no**: `compute`, `backtest` y `publish`, y `load` salvo `params`, corren en ECS. Lo que
  usa la copia del repositorio queda en el portátil: `load params` (reescribe `data/params.json`) y `backtest` con
  `push`, `pull` u `out` (`pull` trae las tablas a la copia del repositorio para el commit, `push` siembra S3 con
  ella).
- Un `run-task` de `elections-model-job` sin el override de `RUN_JOB` (por ejemplo, a mano) ya no se queda esperando:
  `init.sh` imprime `Nothing to run: set RUN_JOB, APP_API, APP_CRONTAB or APP_QUEUE` y sale con código 1.
- **Coste**: del orden de 10 céntimos por hora de tarea (2 vCPU y 4 GB en eu-west-1). La memoria de `publish forecast
  es` con 10.000 simulaciones se mide en la primera tarea (ver "Duraciones medidas").

La procedencia de los runs publicados desde ECS (`meta.commit`, el commit del pie de la web) sale de `GIT_COMMIT`,
que la imagen lleva desde el `docker build` (ver "Construir la imagen"), con `dirty: false`.

Pasos de Luis, una sola vez:

1. Añadir a `deploy/elections.env` las claves `ECS_*` de `.env.example` con los valores reales (`ECS_CLUSTER=elections-model-cluster`,
   `ECS_SERVICE=elections-model-service`, `ECS_TASK_FAMILY=elections-model-job`, `ECS_LOG_GROUP=/ecs/elections-model`;
   las de red vacías) y volver a subir el fichero a S3 (los contenedores no las usan).
2. `python deploy/ecs/job.py --register`.
3. Construir la imagen con `GIT_COMMIT` y subirla (ver "Procedimiento" en "Despliegue en ECS"); repetir
   `--register` sólo si cambia la definición del servicio web (fichero de entorno, roles, nombre de la imagen).
4. Sembrar S3 desde el portátil, antes de cualquier `publish backtest` o `publish event` con el código nuevo:
   `set -a; . deploy/elections.env; set +a; python job.py backtest '{"action":"push","scopes":"all"}'` (el `.env`
   de la raíz, que carga `mtpy.run()`, sirve igual si tiene `S3_BUCKET`; ver "Backtest del modelo", "Tras un cambio
   del modelo").
5. Rehacer el backtest de `es-md` antes de republicar sus elecciones: su `series.csv` local quedó sólo con la
   cabecera tras un incidente, así que la siembra no le lleva serie. `python deploy/ecs/job.py backtest
   '{"scopes":["es-md"]}'` y, al terminar, `set -a; . deploy/elections.env; set +a; python job.py backtest
   '{"action":"pull","scopes":["es-md"]}'` para la copia del repositorio.
6. Primera tarea: `python deploy/ecs/job.py publish '{"what":["forecast"],"scopes":["es"],"n_sim":10000}' --follow`,
   anotando la duración y la memoria en "Duraciones medidas".

### Veda

Plan de la elección general del 2026-11-29: la veda de sondeos va del 24 al 28 (LOREG art. 69.7).

**23 de noviembre** (con los sondeos del día cargados como siempre):

1. `python deploy/ecs/job.py publish '{"what":["forecast"],"scopes":"all"}' --follow` publica el pronóstico
   definitivo de todos los ámbitos como tarea de ECS (ver "Jobs desde ECS"). La alternativa local es
   `python job.py publish '{"what":["forecast"],"scopes":"all"}'` con `S3_BUCKET` y la RDS, como en "Publicar en S3
   contra la RDS"; lo mismo para el paso 3 y el descongelado. Lanzarlo con margen, mucho
   antes de medianoche: la guarda lee la fecha de hoy (Europe/Madrid) al llegar a cada ámbito, así que los ámbitos
   que se publiquen pasadas las 00:00 del 24 quedan `refused` y el manifest queda mezclado (unos ámbitos con el
   run del 23 y otros con el anterior).
2. Comprobar el manifest (ver "Leer el manifest publicado").
3. `python deploy/ecs/job.py publish '{"what":["manifest"],"freeze":{"active":true,"message":"<texto>"}}' --follow`
   congela la web (en local, `python job.py publish '{...}'`). La congelación no lleva fecha (`manifest.freeze.since` queda en `null` y la web no escribe «congelado desde …»; enmienda 2026-11-25: antes se guardaba la fecha del día); para ponerla, añadir `"since":"2026-11-24"` a `freeze`. La web la enseña en los títulos («Pronóstico definitivo»); el texto queda en el manifest para quien lo lea, pero la web ya no lo pinta (la barra amarilla que lo llevaba se quitó el 2026-11-26). Texto sugerido: "Pronóstico definitivo, publicado el 23
   de noviembre. Durante la veda electoral no se publican sondeos nuevos ni se actualiza el pronóstico."
4. `bash deploy/check-api.sh https://<host>` comprueba el manifest y, congelado, la cabecera `x-freeze: active`.

**Noche del 29**: `python deploy/ecs/job.py publish '{"what":["manifest"],"freeze":{"active":false}}' --follow` (`since`
vuelve a `null`; en local, `python job.py publish '{...}'`). **Después**, con los resultados oficiales cargados,
`python deploy/ecs/job.py publish '{"what":["event"],"scopes":["es"],"event_date":"2026-11-29"}' --follow` (`event` no
pasa por la guarda).

**Sondeos durante la veda**: cargarlos es seguro. El cargador marca los de prohibición (`wban`) y los de
boca de urna (`exit`) y el modelo y la API los excluyen. No recalcular ratings ni publicar (`forecast`,
`analysis`, relleno) hasta el 30: la guarda lo rechaza en cualquier ámbito hasta el 29 incluido.

#### Ensayo

Todo en local (`S3_BUCKET=` vacío, paquete en `files/site/v1`); nada toca S3 ni la RDS pública. Repetirlo la
semana del 17 de noviembre.

1. `S3_BUCKET= python job.py publish '{"what":["forecast"],"scopes":["es"],"today":"2026-11-25","dry_run":true}'`
   termina `refused`; lo mismo con un autonómico (`"scopes":["es-md"]`).
2. Con `"force":true` se publica en `site-dry` con `meta.freeze: true`.
3. `S3_BUCKET= python job.py publish '{"what":["manifest"],"freeze":{"active":true,"message":"Ensayo"}}'` sobre
   el paquete local.
4. `S3_BUCKET= DB_HOST= uvicorn api:api --port 8001` y `bash deploy/check-api.sh http://127.0.0.1:8001`
   comprueba la cabecera `x-freeze: active`.
5. Desactivar: `S3_BUCKET= python job.py publish '{"what":["manifest"],"freeze":{"active":false}}'`.

### Leer el manifest publicado

Sin la CLI de AWS:

```
set -a; . deploy/elections.env; set +a
python -c "from mtpy import mtpy; app = mtpy.run(); print(app.fs.read_bytes('site/v1/manifest.json').decode())"
```

Cada run guarda en su `meta.json` los `seconds` por paso (`init`, `fit`, `nowcast`, `forecast`, `export`,
`total`), a 1 decimal; `nowcast` y `forecast` miden solo las simulaciones y `export` todas las escrituras.

### Retirada de un run

- Volver a un run anterior sin borrar nada: `{"what":["point"],"scopes":["es"],"run":"<run_id>"}`.
- Quitar un run malo: `{"what":["unpublish"],"scopes":["es"],"run":"<run_id>"}`. Borra su carpeta,
  reconstruye `history.json` y repunta el manifest al run anterior si apuntaba a él.
- `point` y `unpublish` se ven en la web en 2 minutos como máximo: 60 s de caché de la API (por proceso) más
  60 s de la de nginx. Los runs pedidos con `?run=` son inmutables en el navegador (un año). (Más hasta 60 s
  del `max-age` del navegador: unos 3 minutos para un visitante que ya tenía la página, como dicen las notas
  de operación de "La web".)

### Guarda LOREG

Enmienda 2026-10-13 (fase 6). La guarda cubre todos los ámbitos: el job se niega a publicar (`refused`) un
`forecast` (incluido el relleno retroactivo) o un `analysis` si hoy cae en los 5 días previos a la elección
del ámbito o en el propio día, **o** en la misma ventana de la elección general (la de `es` de hoy o la próxima:
la ventana nacional también cubre el propio día de la elección; enmienda 2026-10-13, revisión final), porque
la prohibición de publicar sondeos (LOREG art. 69.7) es general. El motivo nombra la elección que cierra la
ventana (la propia tiene prioridad), por ejemplo `es-md 2027-05-23: inside the LOREG window (art. 69.7) of es
2026-11-29; pass force=true to publish`. En `forecast`, un ámbito sin elección próxima se salta (`skipped`, `no
upcoming event`); en `analysis` no: el análisis se calcula desde su última elección y solo lo guarda la ventana
nacional (enmienda 2026-10-13, revisión final). `event`, `backtest`, `manifest`, `point` y `unpublish` no pasan
por la guarda.

`{"force":true}` publica igualmente: el `forecast` queda marcado con `meta.freeze: true` y el `analysis` no
deja marca (su `meta` no la tiene). La fecha de hoy es la de Europe/Madrid; `today` la fija solo para pruebas y
ensayos. `manifest.freeze` es otra cosa: el interruptor editorial que se fija con `what: ["manifest"]` (ver
"Veda").

### Un pipeline suelto

Cada acción de un job es un pipeline de MTpy en `mtpy/pipelines/<job>/` y los jobs son `SequenceJob`s que los
encadenan. Uno solo se puede lanzar con el `Pipeline` genérico de `job.py`, donde `select` es `grupo.pipeline` y
`chunks` la lista de ámbitos separados por comas:

```bash
python job.py pipeline '{"select":"publish.backtest","chunks":"es,es-md"}'
python pipeline.py publish.backtest publish es es-md    # nombre, acción y ámbitos
```

Con `select: "compute.compute"` también se saltan los ámbitos sin nada cargado desde su último compute; con
`"overwrite": true` en el JSON se fuerza. El segundo lanzador imprime las líneas del resumen y no envía ningún aviso. `job.py pipeline` para al primer ámbito
que falla (el valor por defecto del framework), salvo que se pase `"stop_on_error": false` en el JSON; `pipeline.py`
no tiene aviso y termina con 1 si algún ámbito falló. Ninguno de los dos resuelve `"all"`
(los ámbitos van nombrados) ni valida lo que cruza entre acciones, como sí hace el job; ese cuidado es de quien lo
lanza. Los quince pipelines, por grupo:

| Grupo | Pipelines |
| --- | --- |
| `load` | `load.polls`, `load.params` |
| `compute` | `compute.catalogues`, `compute.compute`, `compute.ratings` |
| `backtest` | `backtest.backtest` |
| `publish` | `publish.forecast`, `publish.analysis`, `publish.event`, `publish.backtest`, `publish.study`, `publish.parties`, `publish.manifest`, `publish.point`, `publish.unpublish` |

## Actualizar: carga, series y publicación de una vez

`python job.py update '{...}'` (`mtpy/jobs/Update.py`) encadena en una sola tarea los tres jobs de la rutina diaria,
`load`, `compute` y `publish`, para los ámbitos pedidos. Sirve para lanzar una actualización completa como tarea de
ECS (ver "Jobs desde ECS") sin tener que esperar a cada paso desde el portátil.

### Qué hace y cuándo lanzarlo

Tres grupos, en este orden y cada uno sobre todos los ámbitos antes de empezar el siguiente:

1. `load.polls`: carga los sondeos nuevos de Wikipedia (o, con `overwrite`, reemplaza el ciclo entero: `rebulk`).
2. `compute.compute`: calcula las series del modelo. Sin `overwrite` se salta los ámbitos sin nada cargado desde su
   último compute, que se lee de las marcas `loaded_at` y `computed_at` de `events` (las escriben los cargadores y el
   propio compute); esos ámbitos terminan `skipped` y siguen a la publicación. Donde corre, va en el modo que pide lo
   pendiente (`mode` `auto`): `light`, pesos y rebaño, lo único que cambian los sondeos del ciclo en curso (la rutina
   diaria, unos minutos), o `full`, todas las fases, con `overwrite` o cuando una elección pendiente tiene resultado
   oficial (uno cargado con `load` o desde el cuaderno). Los errores del promedio (`average_errors`) no entran: se
   lanzan con `compute`.
3. `publish.forecast` y `publish.analysis` por ámbito, y `publish.parties` y `publish.studies` una vez al final (el catálogo de partidos y los estudios vivos).

Son los mismos pipelines de los jobs `load`, `compute` y `publish`: cada línea, estado y nivel de `verbose` es el de
su job. La cadena de publicación acaba con `studies`, que republica los estudios vivos con el run del día (va el
último para que un estudio que falle no deje el catálogo sin publicar). Los `ratings` y los catálogos no entran (se lanzan con `compute`).

`overwrite` es el único interruptor de rehacerlo todo: reemplaza el ciclo de sondeos y computa la serie, en `full`,
aunque no haya nada nuevo; se usa tras un cambio de código o de parámetros. `"mode": "full"` fuerza la serie entera un
día con sondeos nuevos; sin nada pendiente el compute se salta igual (para recalcular sin recargar el ciclo,
`compute` con `overwrite`). `update` para en el primer fallo, a diferencia de los
otros tres jobs: si un ámbito falla, el job se detiene en ese ámbito: ni los ámbitos que faltan de ese grupo ni los
grupos siguientes corren (con `"scopes":"all"`, una casa sin mapear en un autonómico deja también sin publicar a
`es`). Así nunca se publica un pronóstico sobre sondeos que no se cargaron o series que no se calcularon. Con
`"stop_on_error": false` corren todos los grupos en todos los ámbitos, se publica lo que haya y el job termina con
error al final. El aviso final es uno solo, con el resumen de toda la cadena.

`force` llega a la carga y a la publicación a la vez: en `update` es publicar dentro de la veda y, en la carga, dar de
alta las encuestadoras y los medios que falten; para dar de alta casas se lanza antes `load` con `force`, por separado.
`event_date` se rechaza (forzaría a la vez la elección de la carga y la del pronóstico; usa `load` o `publish`), `what`
también (usa `load`, `compute` o `publish`) y `years` no se combina con `overwrite` (`ValueError` antes de empezar). Sin sistema de ficheros (ni `S3_BUCKET` ni un
`files/` local) falla al empezar con `update: no file system configured`.

### Ejemplos

```
python job.py update '{"scopes":["es"],"n_sim":10000,"verbose":3}'
python job.py update '{"scopes":"all"}'
python job.py update '{"scopes":["es"],"overwrite":true}'
python job.py update '{"scopes":["es"],"mode":"full"}'
python job.py update '{"scopes":["es"],"n_sim":20,"dry_run":true}'
```

1. La actualización diaria de `es` con 10.000 simulaciones y toda la salida (la serie en `light` si sólo hay sondeos
   nuevos).
2. Todos los ámbitos; los que no tienen artículo de sondeos terminan `skipped` en la carga y no cuentan como fallo.
3. Tras un cambio de código o de parámetros: recarga el ciclo y recalcula la serie entera aunque no haya nada nuevo.
4. La serie entera de `es` un día con sondeos nuevos; sin nada pendiente, el compute se salta.
5. Ensayo: la carga lee y comprueba sin escribir y la publicación va a `site-dry/`.

### Parámetros

| Parámetro | Por defecto | Significado |
| --- | --- | --- |
| `scopes` | `["es"]` | Ámbitos, o `"all"` (`es` más los ámbitos con padre) |
| `overwrite` | `false` | Reemplazar el ciclo de sondeos y computar la serie (en `full`) aunque no haya nada cargado desde el último compute |
| `mode` | `auto` | Fases de la serie donde corre el compute: `auto` elige según lo pendiente (`full` con `overwrite` o con una elección pendiente con resultado; `light` si no); `light` o `full` las fuerzan, sin evitar el salto de un ámbito sin nada pendiente; un `light` con una elección pendiente con resultado termina `failed` y, con la parada por defecto, no se publica nada |
| `dry_run` | `false` | No escribir nada: la carga lee y comprueba, la serie se detiene tras las desviaciones (`full`) o tras los pesos (`light`) y la publicación va a `site-dry/v1` |
| `verbose` | `1` | Detalle de la salida por consola (los niveles de `publish`: 0 cabeceras y resumen, 1 líneas por ámbito, 2 fases, 3 salida del modelo) |
| `stop_on_error` | `true` | Parar al primer fallo; `false` sigue con todo, publica lo que haya e informa al final |
| `force` | `false` | Publicar dentro de la veda y dar de alta las encuestadoras y los medios nuevos en la carga |
| `n_sim` | `1000` | Simulaciones por modo; `es` se publica con `10000` |
| `seed` | `42` | Semilla |
| `drange` | `6` | Ventana de sondeos del pronóstico |
| `max_fc` | `10` | Pasos máximos del pronóstico |
| `alpha` | `0.05` | Nivel de los intervalos |
| `today` | hoy (Europe/Madrid) | Sólo para pruebas y ensayos (fecha de la guarda LOREG y ancla `as_of` del promedio, `YYYY-MM-DD`) |
| `years` | `null` | Años del artículo que lee la carga (`["2026"]`); no se combina con `overwrite` |

### Estados y resumen

`results[ámbito]` agrupa los cuatro resultados del ámbito (`polls`, `compute`, `forecast`, `analysis`) y
`results['parties']` el del catálogo de partidos; cada uno lleva los estados de su pipeline (`loaded`/`checked`,
`computed`, `published`, y `skipped`, `refused` o `failed`). Un ejemplo de salida:

```
es: polls loaded (5 read, 2 saved, 2026-11-29) in 38 s
es: series computed (light, polls pending: 4010 polls, 15 events) in 180 s
es: series computed (full, results pending: 4010 polls, 15 events, 7 featured) in 900 s
es: series skipped (nothing loaded since the last compute)
es: published 20261104-101500 (...)
es: analysis published (event 2026-11-29, 31 pollsters) in 12 s
parties: 112 partidos
```

Con la parada por defecto, un fallo termina con `RuntimeError: update: failed scopes: es (polls)` (o `(series)`)
sin que el grupo siguiente haya empezado. Esa es la excepción cuando el pipeline deja un estado `failed` (lo que
hacen hoy los pipelines); si un pipeline lanza una excepción, se relanza la original. El aviso final, el recorte de
Pushover y el código de salida son los de "Aviso final y código de salida" en "Publicar".

### Pasos de Luis

1. Crear las marcas en la base: `ALTER TABLE elections.events ADD COLUMN loaded_at timestamp, ADD COLUMN computed_at
   timestamp;`. El `ALTER` va antes de desplegar la imagen y antes de usar `dev` contra cualquier base (la local
   incluida): sin las columnas falla toda lectura de `events`, la web incluida; el orden inverso es inocuo.
2. Desplegar la imagen con el código nuevo (y `python deploy/ecs/job.py --register` sólo si cambió la definición de
   la web, ver "Jobs desde ECS").
3. Lanzar el primer `update` sin `overwrite`: como todas las elecciones cuentan como pendientes, computa todo una vez;
   desde entonces la serie sólo se recalcula donde se cargó algo.

En Docker: `RUN_JOB='update {"scopes":["es"],"n_sim":10000}'`. Como tarea de ECS:
`python deploy/ecs/job.py update '{"scopes":["es"],"n_sim":10000}' --follow`.

## Ensayos de operación

Cuatro ensayos antes de la semana de la elección. Los tres primeros se repiten con cada cambio de despliegue.

### Carga

`bash deploy/load-test.sh BASE_URL [CONCURRENCIA=4] [SEGUNDOS=20]` mide `/api/v1/forecast/es/nowcast/summary` y
`/` con `hey` (`-z ${SEGUNDOS}s -c $CONCURRENCIA -q 5`) o, si no está instalado, con `ab`. Imprime p95 y
códigos de respuesta, y luego hace 50 `curl -sI` a la ruta de la API contando `X-Cache: HIT`. Sale con 1 si hay
alguna 5xx o si la primera petición responde 429, y con 2 si falta la herramienta. `-q 5` limita cada cliente a 5 peticiones por segundo, pero nginx admite 20 r/s por IP y todos los clientes
salen de la misma: detrás de nginx o del ALB hay que mantener `CONCURRENCIA × 5 ≤ 20` (la concurrencia por defecto,
4, da justo 20 r/s) o esperar 429. Con `hey`, las líneas `[429]` y `[5xx]` fallan la prueba; con `ab` (sin límite por cliente) cualquier
respuesta no 2xx (`Non-2xx responses`) la falla, así que la carga debe quedar por debajo del límite por IP. Una
primera petición que no sea 2xx/3xx (host caído, 000) también sale con 1.

- Contra ECS: `bash deploy/load-test.sh https://<host>` con `hey` instalado. Todos los clientes salen de una IP,
  así que el límite por IP se aplica al conjunto. (Enmienda 2026-10-13: la concurrencia por defecto era 50, que
  supera los 20 r/s por IP y falla con 429; desde la revisión final es 4. `ab` no limita el ritmo por cliente:
  detrás de nginx o del ALB, usar `hey`.)
- Contra local: `bash deploy/load-test.sh http://127.0.0.1:8043` (nginx) o, sin caché, contra
  `S3_BUCKET= DB_HOST= uvicorn api:api --port 8001` (`http://127.0.0.1:8001`).
- Criterios de la spec: p95 de la API < 200 ms, p95 de las páginas < 500 ms, mayoría de `HIT` y sin 5xx.
- Si no se cumplen: mover a `asyncio.to_thread` las rutas que leen la base o el bundle (decisión E3), subir
  `GUNICORN_WORKERS` o la CPU de la tarea, y repetir.

### Retirada de un run (`point` y `unpublish`)

Siempre sobre una copia del paquete local, con `S3_BUCKET=` vacío (el `.env` de la raíz apunta al bucket real):

1. `cp -R files/site files/site.bak`
2. Hacen falta al menos dos runs en `files/site/v1/runs/es`. Si solo hay uno, copiar su carpeta con otro id
   y sustituir el id dentro de sus `.json` (`point` lee el `run_id` de `headline.json`).
3. `S3_BUCKET= python job.py publish '{"what":["point"],"scopes":["es"],"run":"<run antiguo>"}'`: el
   `latest` de `files/site/v1/manifest.json` pasa a ese run.
4. `S3_BUCKET= python job.py publish '{"what":["unpublish"],"scopes":["es"],"run":"<run más reciente>"}'`: se
   borra su carpeta y `runs/es/history.json` queda solo con los runs restantes.
5. Restaurar: `rm -rf files/site && mv files/site.bak files/site`, y comprobar que `latest` y las carpetas de
   `runs/es` son las de antes.

### Congelación

Ver "Veda" → "Ensayo" (guarda `refused`, `force`, `manifest.freeze` y `check-api.sh` en local). Repetirlo la
semana del 17 de noviembre.

### Copia y restauración de la base

La RDS tiene copias automáticas; esta es la copia lógica del esquema `elections` y comprueba que se restaura:

```
pg_dump -Fc -n elections -h <rds> -U <usuario> elections > elections-$(date +%F).dump
aws s3 cp elections-$(date +%F).dump s3://<bucket>/backups/
pg_restore -d <base local> --clean --if-exists elections-<fecha>.dump
python -m pytest -m integration -q
```

El criterio es que `python -m pytest -m integration -q` pase contra la base restaurada. Las credenciales de la
RDS no están en el repositorio: el ensayo lo ejecuta Luis (no se ha ejecutado en la fase 6).

## Duraciones medidas

Primer paquete local de `es` (2026-10-08, contra la RDS, `n_sim=1000`): 121 s en total (init 35,5; ajuste
42,5; nowcast 21,0; forecast 21,5; exportación 0,8). Ensayo con `n_sim=20`: 86 s. La duración de
`scopes: "all"` contra la RDS está pendiente de medir. El análisis de casas de `es` (`what: ["analysis"]`)
tardó 44 s en el test de integración contra la RDS (2026-10-10).

`es` con `n_sim=10000` (2026-10-30, contra la RDS, portátil): 673 s en total (init 17,6; ajuste 57,4; nowcast
276; forecast 310; exportaciones 11). Las dos fases de simulación escalan lineales con `n_sim` (22 s cada una con
1.000); `dist.json` pasa de 34 a 336 KB por modo (87 KB comprimido en la página Escaños).

Compute de `es` (2026-11-03, contra la RDS, portátil): la serie entera con los errores del promedio como última fase,
unos 45 minutos (`average_errors` ≈ 37, las otras fases ≈ 8-13). Desde ese día la serie tiene dos modos y los errores
del promedio son una acción aparte: el `light` (una pasada de pesos sobre el ámbito entero y un Forecaster por ciclo
para el rebaño) tardó 4 min 58 s en ECS y 4 min 50 s desde el portátil (2026-11-19, 17 ciclos), casi todo en el
rebaño; el `full` sin `average_errors`, en los 8-13 minutos de antes.

Rebaño de `es` (2026-11-19, perfil con cProfile desde el portátil, sin guardar): con los 17 ciclos, 325 s con el
medidor (unos 240 s sin él), el 78 % en los ajustes del promedio sin cada casa (432 ajustes, unas 459.000
regresiones locales, casi la mitad del tiempo en el `MultiIndex` que construye cada una en `mtpy/core/utils/stat.py`)
y el 20 % en 255 consultas a la base (cada ciclo crea su Forecaster). Desde el 2026-11-20 el `light` sólo mide los
ciclos sin resultado oficial: 26 s para el ciclo del 29-N (15 casas, las mismas cifras que la tabla guardada, con
una diferencia máxima de 0,00005 por el redondeo de la tabla).

Núcleos de la tarea de ECS (2026-11-20, el mismo bucle de pandas y numpy solo y en varios procesos a la vez, una
tarea por tamaño): con 2 vCPU y 4 GB (Intel Xeon 8259CL, un núcleo con dos hilos) tarda 56 s solo y 85 s cada uno con
dos a la vez, 1,32 veces más rápido que en serie; con 4 vCPU y 8 GB (AMD EPYC 9R14, cuatro núcleos) tarda 27 s solo,
27 s cada uno con dos a la vez y 45 s con cuatro. El portátil (M5) lo hace en 11 s. Es una muestra por tamaño y
Fargate no garantiza el procesador.

Procesador de la tarea de ECS (2026-11-20, simulador real de `es` en tareas de sólo lectura: ajuste del promedio y
300 simulaciones, extrapoladas a 10.000): el tiempo lo decide el procesador que Fargate asigna a cada tarea, no su
tamaño ni los hilos de numpy. En x86, Xeon 6975P-C (4 vCPU, un hilo) 100 s de ajuste y 543 s por simulación; Xeon
8488C (4 vCPU) 122 s y 665 s; Xeon 8259CL (2 vCPU, con un hilo y con dos) 214 s y 1.165-1.185 s. En ARM (Graviton,
con una imagen arm64 de prueba ya retirada): 2 vCPU 170 s y 968 s, y en otra tarea 209 s y 1.180 s; 4 vCPU 168 s
y 949 s. El `update` de `es` con `--cpu 4` de esa noche tardó 44 min 7 s (ajuste 213 s,
simulaciones de 1.115 s y 1.123 s), como el Xeon 8259CL; el de la tarde anterior con 2 vCPU, 27 min 36 s (101 s y
550 s). El portátil (M5) hace cada simulación en 275 s.

Perfil del bucle del simulador (2026-11-20, portátil, cProfile sobre 300 simulaciones de `es`; igual en las de hoy
y en las de la elección, 265 s y 272 s por 10.000): casi todo el tiempo es indexado de pandas, no cálculo.
`simulate` se lleva el 47 %, y de eso el reparto D'Hondt de las 52 circunscripciones es el 2 %: el resto son los
`.loc` del bucle por provincia. `build_umat` el 44 % (`apply_source_rules` 15 %, `_add_swing_noise` 12 %,
`apply_geo_rules` 5 %, `swing_shares` 4 %, montaje del resultado 8 %) y `build_frame` el 7 %. Cada simulación hace
unas 260.000 llamadas a funciones para un cálculo que cabe en unas pocas operaciones de numpy. Primer paso, el
mismo día: `simulate` lee las tablas una vez como matrices en lugar de indexarlas provincia a provincia, y las
10.000 simulaciones bajan en el portátil de unos 280-300 s a unos 150 s, con `frames`, `units`, `results` y el
reparto central idénticos a los de antes (300 simulaciones de cada modo, semilla 42). Segundo paso: `build_umat` y
sus piezas (`apply_source_rules`, `logistic_swing`, `apply_geo_share`, el ruido regional y provincial y el montaje
de la tabla) hacen la aritmética sobre matrices, con las mismas firmas, y `run` lee la tabla sin indexarla: unos
50 s por 10.000 simulaciones en el portátil (270-280 s con el código de partida), con las cifras guardadas
idénticas en `es`, `es-cn`, `es-ct` y `es-vc` y la tabla de `build_umat` igual bit a bit antes de redondear. Lo
que queda es sobre todo `build_frame` (más del 40 %). Tercer paso: `build_frame` llena el marco como una
matriz y el bucle queda en unos 32-34 s por 10.000 simulaciones, con las mismas cifras guardadas.

Ajuste del promedio (2026-11-20, portátil, `es`): en cada punto del promedio la regresión local ajustaba su recta y
predecía con ella todos los puntos (más de mil) para quedarse con el suyo, montando un índice de pandas cada vez:
de 94 s con cProfile, 39 s eran esas predicciones y otros 12 s el indexado del resultado. Ahora cada ajuste local
predice sólo su punto (`LeastSquaresEstimator.predict_values`) y la tabla se monta una vez: `fit_forecast` baja de
47 s a 11 s. La media sale idéntica bit a bit, y con ella los efectos de casa, la dispersión y las 300 simulaciones
de cada modo; el error de la regresión (`err`, y con él `cmin` y `cmax`) cambia en el último bit (diferencia
relativa de hasta 2e-13), porque numpy no suma igual una fila que mil. Lo que queda del ajuste son los 142.000
ajustes locales de un `update` de `es`, a unos 80 microsegundos cada uno.

Carga de sondeos (2026-10-26, contra la RDS, sólo lectura): `python job.py load '{"scopes":["es"],"dry_run":true}'`
tarda 3 s (descarga del artículo, 521 sondeos leídos, nombres y selección); con `scopes: "all"` el ensayo de los
18 ámbitos tarda unos 30 s (un artículo por ámbito, cuatro ámbitos `skipped` sin artículo). La primera carga real
(`save`, pesos incluidos) la mide Luis; la recarga entera del ciclo de `es` con `overwrite` desde el cuaderno,
la misma secuencia, está en el orden del minuto.

Ensayo de carga local (2026-10-13), `bash deploy/load-test.sh http://127.0.0.1:8001 10 5` contra
`S3_BUCKET= DB_HOST= uvicorn api:api --port 8001` (un proceso, sin nginx ni caché), con `ab`: API 30 622
peticiones, 6 111 r/s, p95 2 ms, 0 fallos; portada `/` 4 392 peticiones, 878 r/s, p95 12 ms, 0 fallos; sin 5xx.
`X-Cache: HIT` en 0 de 50 (no hay nginx delante). Sin nginx local en el puerto 8043: sin cifras de caché.
Es una referencia de la máquina de desarrollo, no de ECS; las de ECS las mide Luis con `https://<host>`.

Arranque de un worker (2026-10-13, `S3_BUCKET= DB_HOST= python -X importtime -c "import api"` y
`ru_maxrss` tras `import api`, macOS, tres ejecuciones): antes de los imports perezosos de `helpers.py` y
`dates.py` 1,55 s y 325 MB de RSS; después 0,82 s y 232 MB (`sklearn` y `statsmodels` ya no se cargan al
arrancar; `scipy` sí, a través de `dask`, que importa `mtpy.core.data` desde `PostgreSQL.py`).

`S3_BUCKET= /usr/bin/time -l python job.py publish '{"what":["backtest"],"scopes":["es"]}'` (único job sin base):
2,3 s y 360 MB de RSS máximo (343 MiB). La memoria de `publish forecast es` con 10.000 simulaciones la mide Luis con
la primera tarea de ECS (la métrica de memoria de la tarea en CloudWatch) para ajustar los 4 GB de la definición de
jobs.

Primera tarea de ECS (2026-11-01, `python deploy/ecs/job.py publish '{"what":["forecast","analysis"],"scopes":["es"],"n_sim":10000}' --follow`):
18 min 19 s, frente a unos 10 min desde el portátil (el bucle de simulación usa un solo núcleo). Memoria máxima
pendiente de anotar.

`update` de `es` en ECS (2026-11-05, `python deploy/ecs/job.py update '{"scopes":["es"],"n_sim":10000,"verbose":2}'
--follow`, sin sondeos nuevos): 26 min 8 s en total. La carga tarda 2 s (530 leídos, 0 guardados), el compute se salta
y el forecast lleva 25 min 18 s (simulador 3,9 s; ajuste del promedio 131 s; simulación de hoy 688 s y de la elección
690 s; exportaciones 5 s). El análisis tarda 45 s y el catálogo de partidos menos de 1 s. Cada simulación de 10.000
tarda en ECS unos 11,5 min, frente a los 5 min del portátil. A eso hay que sumar unos 40 s desde el lanzamiento
hasta que arranca el contenedor.

Relleno de `es` desde el portátil (2026-11-05, `backfill` del 5-10 al 4-11 con `replace` y `n_sim=1000`, 31 días):
1 h 14 min, unos 130 s por día (227 s el día más lento).
