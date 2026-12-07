"""Tests de los ficheros de despliegue (supervisord, init.sh y nginx) y de los activos de marca."""
import re
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    """Devuelve el texto de un fichero del repositorio."""
    return (ROOT / path).read_text()


def test_dockerfile_bakes_the_commit():
    """La imagen lleva el commit como variable de entorno (no hay `.git` dentro)."""
    dockerfile = read('Dockerfile')
    assert 'ARG GIT_COMMIT=' in dockerfile and 'ENV GIT_COMMIT=${GIT_COMMIT}' in dockerfile


def test_supervisord_and_init_take_the_workers_from_the_environment():
    """gunicorn toma los workers de GUNICORN_WORKERS y init.sh lo exporta con 4 por defecto."""
    conf = read('deploy/docker/supervisord.conf'); init = read('deploy/docker/init.sh')
    assert '-w %(ENV_GUNICORN_WORKERS)s' in conf and '/proc/1/fd/1' in conf
    assert 'GUNICORN_WORKERS="${GUNICORN_WORKERS:-4}"' in init
    assert subprocess.run(['bash', '-n', 'deploy/docker/init.sh'], cwd=ROOT).returncode == 0


def fake_python(tmp_path, code=0):
    """Un `python` falso en el PATH que anota sus argumentos y termina con `code`."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    script = bin_dir / 'python'
    script.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "{}"\nexit {}\n'.format(tmp_path / 'args', code))
    script.chmod(0o755)
    return bin_dir


def run_init(tmp_path, env):
    """Ejecuta `init.sh` con el `python` falso delante en el PATH y solo las variables dadas."""
    import os
    bin_dir = fake_python(tmp_path, code=3)
    full = {'PATH': '{}:{}'.format(bin_dir, os.environ['PATH']), **env}
    return subprocess.run(['bash', 'deploy/docker/init.sh'], cwd=ROOT, env=full, capture_output=True, text=True)


def test_init_execs_the_job_with_the_json_as_one_argument_and_returns_its_exit_code(tmp_path):
    """El nombre del job es la primera palabra, el resto un solo argumento (JSON con espacios) y el contenedor
    termina con el código de salida del job."""
    init = read('deploy/docker/init.sh')
    assert 'exec python /app/job.py "$job_name" ${job_params:+"$job_params"}' in init
    done = run_init(tmp_path, {'RUN_JOB': 'publish {"what":["manifest"],"freeze":{"active":true,"message":"Veda electoral"}}'})
    assert done.returncode == 3
    assert (tmp_path / 'args').read_text().splitlines() == ['/app/job.py', 'publish', '{"what":["manifest"],"freeze":{"active":true,"message":"Veda electoral"}}']


def test_init_refuses_an_idle_container(tmp_path):
    """Sin `RUN_JOB` ni servicios el contenedor termina con 1 en vez de quedarse ocioso."""
    done = run_init(tmp_path, {})
    assert done.returncode == 1 and 'Nothing to run' in done.stderr
    assert subprocess.run(['bash', '-n', 'deploy/docker/init.sh'], cwd=ROOT).returncode == 0


def test_check_api_asks_a_frozen_site_for_the_header_and_not_for_a_banner():
    """Con la publicación congelada, `check-api.sh` comprueba la cabecera `x-freeze` de la API; la barra de la veda
    ya no existe (2026-11-26) y pedirla haría fallar la comprobación de un despliegue sano."""
    script = read('deploy/check-api.sh')
    assert 'check_header /api/v1/scopes x-freeze active' in script
    assert 'freeze-banner' not in script and 'banner' not in script.lower()


def test_nginx_trusts_only_the_app_runner_proxy_and_reports_the_client():
    """nginx sólo confía en el rango de enlace local, desde el que llega el proxy de App Runner, y /healthz informa
    de la IP del cliente; `check-api.sh` avisa si esa IP es la de un proxy."""
    conf = read('deploy/docker/nginx.conf')
    assert r'169\.254\.' in read('deploy/check-api.sh')
    assert re.findall(r'^\s*set_real_ip_from\s+(\S+);', conf, re.M) == ['169.254.0.0/16']
    assert 'real_ip_header X-Forwarded-For;' in conf and 'real_ip_recursive on;' in conf
    assert 'X-Client-IP $remote_addr always' in conf


def nginx_location(conf, header):
    """Directivas (líneas sin espacios alrededor) del bloque `location` cuya cabecera es `header`."""
    body = conf[conf.index(header + ' {') + len(header) + 2:]
    return [line.strip() for line in body[:body.index('}')].splitlines() if line.strip() and not line.strip().startswith('#')]


def test_nginx_refreshes_only_the_history_page_in_the_background():
    """`/elecciones` se sirve desde la copia guardada mientras se refresca por detrás, y cierra la conexión para que
    nadie haga cola detrás del refresco; el resto, como siempre."""
    conf = read('deploy/docker/nginx.conf')
    everything, history = nginx_location(conf, 'location /'), nginx_location(conf, 'location = /elecciones')
    assert set(history) - set(everything) == {'proxy_cache_background_update on;', 'keepalive_timeout 0;'}
    assert set(everything) <= set(history) and len(history) == len(everything) + 2
    assert any(line.startswith('proxy_cache_use_stale') and ' updating ' in line for line in history)
    assert conf.index('location = /elecciones {') < conf.index('location / {')
    assert 'inactive=10m' in conf  # the bound of the age of the copy that is served
    assert subprocess.run(['bash', '-n', 'deploy/nginx-stale-check.sh'], cwd=ROOT).returncode == 0


def test_load_test_script_is_valid_bash():
    """El script de carga existe, es ejecutable y es bash válido."""
    path = ROOT / 'deploy' / 'load-test.sh'
    assert path.is_file()
    assert subprocess.run(['bash', '-n', 'deploy/load-test.sh'], cwd=ROOT).returncode == 0


def test_brand_assets_match_the_templates_and_nginx_serves_the_favicon():
    """Los iconos y el logotipo que enlazan las plantillas existen en `web/dist/img`, el ICO trae 16, 32 y 48 px, el
    logotipo SVG declara el nombre y el tamaño que repite `_brand.html`, y nginx sirve `/favicon.ico`."""
    img = ROOT / 'web' / 'dist' / 'img'
    linked = set(re.findall(r'/dist/img/([\w.-]+)', read('web/templates/_icons.html') + read('web/templates/_brand.html')))
    assert linked == {'logo.svg', 'favicon.svg', 'favicon.ico', 'apple-touch-icon.png'}
    for name in linked:
        assert (img / name).is_file(), name
    logo = read('web/dist/img/logo.svg')
    assert logo.startswith('<svg xmlns="http://www.w3.org/2000/svg"') and '<title id="title">Demoscopio</title>' in logo
    width, height = re.search(r' width="([\d.]+)" height="([\d.]+)"', logo).groups()
    assert 'width="{}" height="{}"'.format(round(float(width)), round(float(height))) in read('web/templates/_brand.html')
    assert read('web/dist/img/favicon.svg').startswith('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 600">')
    with Image.open(img / 'favicon.ico') as ico:
        assert ico.info['sizes'] == {(16, 16), (32, 32), (48, 48)}
    with Image.open(img / 'apple-touch-icon.png') as png:
        assert png.size == (180, 180)
    conf = read('deploy/docker/nginx.conf')
    assert 'location = /favicon.ico {' in conf and 'alias /app/web/dist/img/favicon.ico;' in conf
    assert conf.index('location = /favicon.ico') < conf.index('location / {')


def test_site_fonts_are_vendored_and_licensed():
    """Las dos fuentes variables que `site.css` declara existen en `web/dist/vendor/fonts`, pesan lo que un
    subconjunto latino, están en `LICENSE` y las antiguas ya no se referencian."""
    css = read('web/dist/css/site.css')
    faces = re.findall(r"@font-face\s*{[^}]*font-family:\s*'([^']+)'[^}]*font-weight:\s*([\d ]+);[^}]*url\('/dist/vendor/fonts/([\w.-]+)'\)", css, re.S)
    assert {(family, weight) for family, weight, _ in faces} == {('DM Sans', '400 700'), ('Outfit', '700 800')}
    licence = read('web/dist/vendor/fonts/LICENSE')
    for _, _, name in faces:
        path = ROOT / 'web' / 'dist' / 'vendor' / 'fonts' / name
        assert path.is_file() and path.stat().st_size < 70_000, name
        assert name in licence, name
    assert 'Source Serif' not in css and 'Source Sans' not in css
    assert 'Indian Type Foundry' in licence and 'Outfit Project Authors' in licence
    assert "--font-body: 'DM Sans'" in css and "--font-head: 'Outfit'" in css
    assert 'font-variant-numeric: tabular-nums' in css


def test_wordmark_is_set_in_outfit_and_the_old_fonts_are_gone():
    """El wordmark se genera con Outfit (la fuente variable del sitio, instanciada al peso 800), las fuentes Source
    ya no están y el favicon no cambia."""
    source = read('web/brand/build.py')
    assert "'Outfit.woff2'" in source and 'WEIGHT = 800' in source and 'SourceSerif4' not in source
    fonts = ROOT / 'web' / 'dist' / 'vendor' / 'fonts'
    assert not list(fonts.glob('Source*')) and 'Source' not in read('web/dist/vendor/fonts/LICENSE')
    logo = read('web/dist/img/logo.svg')
    assert logo.count('<path d=') == 9  # D e m o s c o p i: nueve glifos, la lente aparte
    assert read('web/dist/img/favicon.svg').startswith('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 600">')


def test_og_image_is_the_16_9_brand_image():
    """La imagen de los enlaces compartidos existe, es un PNG de 1200×675 ligero, deja sólo fondo en las franjas que
    recortan X y Facebook, lleva el logotipo y la lente donde dice la spec y repite el lema del sitio."""
    path = ROOT / 'web' / 'dist' / 'img' / 'og-image.png'
    assert path.stat().st_size < 300_000
    background, ink, accent = (244, 245, 248), (26, 28, 34), (29, 79, 134)
    with Image.open(path) as png:
        assert (png.format, png.mode, png.size) == ('PNG', 'RGB', (1200, 675))
        for band in ((0, 0, 1200, 24), (0, 651, 1200, 675)):
            assert png.crop(band).getcolors() == [(1200 * 24, background)]
        assert png.getpixel((96, 267)) == ink  # the stem of the "D" of the wordmark
        assert png.getpixel((763, 338)) == accent  # the ring of the lens, at its left
        assert png.getpixel((1190, 338)) == background  # nothing bleeds off the right edge
    source = read('web/brand/build.py')
    lines = re.search(r"OG_TAGLINE = \('([^']+)', '([^']+)'\)", source).groups()
    assert "SITE_TAGLINE = '{}'".format(' '.join(lines)) in read('mtpy/lib/pages/common.py')
    assert "OG_DOMAIN = 'demoscopio.es'" in source and "'og-image.png'" in source
