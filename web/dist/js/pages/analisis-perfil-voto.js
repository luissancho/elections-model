// The page of the profile study (`/analisis/perfil-voto`): what the selector of the six votes changes, drawn in HTML
// and CSS from the data embedded by the server (`initial`, `island` of `mtpy/lib/pages/profile.py`): «Lo más marcado»,
// the ten panels of the variables of question 3, the group of «Lo que parece y no es» of the vote, the ideology
// columns and the profile table of «Ver los datos»; and the buttons that download each card as an image. The rest of
// the page (texts, verdicts, the charts of question 1 and the tables of question 2) comes from the server.
import {wireCardImages} from '../card-image.js';
import {DASH, fileSlug} from '../format.js';
import {mountWhenReady, readInitial, showError, tryDraw} from './common.js';

const NUMBER_FORMATS = new Map();
const TICK = new Intl.NumberFormat('es-ES', {maximumFractionDigits: 4});

function missing(x) {
  return x === null || x === undefined || Number.isNaN(x);
}

function numberFormat(digits) {
  if (!NUMBER_FORMATS.has(digits)) {
    NUMBER_FORMATS.set(digits, new Intl.NumberFormat('es-ES', {minimumFractionDigits: digits, maximumFractionDigits: digits}));
  }
  return NUMBER_FORMATS.get(digits);
}

/** A number with the typographic minus, as `pages/profile.py` writes it: '−4,1'. */
function num(x, digits = 0) {
  if (missing(x)) {
    return DASH;
  }
  const text = numberFormat(digits).format(Math.abs(x));
  return (x < 0 && /[1-9]/.test(text) ? '−' : '') + text;
}

/** A count with the thousands always marked: '1.234'. */
function count(x) {
  return missing(x) ? DASH : String(Math.round(x)).replace(/\B(?=(\d{3})+(?!\d))/g, '.');
}

/** A percentage in a chart or a table ('32%') and in the prose ('32 %'). */
const pctChart = (x, digits = 0) => (missing(x) ? DASH : `${num(x, digits)}%`);
const pctText = (x, digits = 0) => (missing(x) ? DASH : `${num(x, digits)} %`);
const ratio = (x) => num(x, 2);
const pval = (p) => (missing(p) ? DASH : (p < 0.001 ? '&lt; 0,001' : num(p, 3)));  // for markup

function esc(text) {
  return String(text).replace(/[&<>"]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
}

/** A list in prose, «A, B y C», with Vox as the texts write it. */
function names(items) {
  items = items.map((item) => (item === 'VOX' ? 'Vox' : item));
  return items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} y ${items[items.length - 1]}`;
}

/** A position or a width in %, with two decimals. */
const round = (x) => Math.round(100 * x) / 100;

/** Whether an estimate passes the Holm correction. */
const passes = (layer, alpha) => Boolean(layer) && !missing(layer.p_holm) && layer.p_holm < alpha;

/** The scale of the odds ratios of a vote: powers of two around 1 that hold every interval, from ¹⁄₁₆ to 16. */
function oddsDomain(panels) {
  let lo = 1;
  let hi = 1;
  for (const panel of panels) {
    for (const row of panel.rows) {
      if (row.reference) {
        continue;
      }
      for (const layer of [row.alone, row.adjusted]) {
        if (layer && !missing(layer.lo) && !missing(layer.hi) && layer.lo > 0) {
          lo = Math.min(lo, layer.lo);
          hi = Math.max(hi, layer.hi);
        }
      }
    }
  }
  const a = Math.max(-4, Math.min(-1, Math.floor(Math.log2(lo))));
  const b = Math.min(4, Math.max(1, Math.ceil(Math.log2(hi))));
  return [2 ** a, 2 ** b];
}

/** The odds ratios of a row: the white circle alone, the black one with every variable, each with its interval. */
function oddsMarks(row, xo, dom, on) {
  const {alone, adjusted} = row;
  let marks = `<span class="one" style="left:${xo(1)}%"></span>`;
  if (alone && !missing(alone.odds_ratio)) {
    marks += `<span class="ci a" style="left:${xo(alone.lo)}%;width:${xo(alone.hi) - xo(alone.lo)}%"></span>`
      + `<span class="pt a" style="left:${xo(alone.odds_ratio)}%"></span>`;
  }
  if (adjusted && !missing(adjusted.odds_ratio)) {
    const off = on ? '' : ' off';
    marks += `<span class="ci d${off}" style="left:${xo(adjusted.lo)}%;width:${xo(adjusted.hi) - xo(adjusted.lo)}%"></span>`
      + `<span class="pt d${off}" style="left:${xo(adjusted.odds_ratio)}%"></span>`;
  }
  if ((adjusted && adjusted.hi > dom[1]) || (alone && alone.hi > dom[1])) {
    marks += '<span class="clip" style="right:-2px">›</span>';
  }
  if ((adjusted && adjusted.lo < dom[0]) || (alone && alone.lo < dom[0])) {
    marks += '<span class="clip" style="left:-2px">‹</span>';
  }
  return marks;
}

/** The tooltip of a row: its share with the interval, the relative risk and the two odds ratios. */
function rowTitle(row) {
  if (row.reference) {
    return `${row.category}: ${pctChart(row.pct)} (grupo de referencia)`;
  }
  const layer = (e) => (e ? `${ratio(e.odds_ratio)} (${ratio(e.lo)}–${ratio(e.hi)})` : DASH);
  return `${row.category}: ${pctChart(row.pct)} (${pctChart(row.lo)}–${pctChart(row.hi)}); riesgo relativo `
    + `${ratio(row.relative_risk)}; razón de probabilidades a solas ${layer(row.alone)}, con todas las variables `
    + `${layer(row.adjusted)}`;
}

/** A panel of a variable: the share of each group that voted the option and its odds ratio against the reference. */
function panel(item, vote, dom, pmax, alpha) {
  const L0 = Math.log(dom[0]);
  const L1 = Math.log(dom[1]);
  const xo = (v) => round(Math.max(0, Math.min(100, 100 * (Math.log(v) - L0) / (L1 - L0))));
  const xp = (v) => (missing(v) ? 0 : round(Math.max(0, Math.min(100, 100 * v / pmax))));
  const rows = item.rows.map((row) => {
    const on = passes(row.adjusted, alpha);
    const value = row.reference ? '<span class="orv ref">ref.</span>'
      : `<span class="orv${on ? '' : ' off'}">${row.adjusted && !missing(row.adjusted.odds_ratio) ? ratio(row.adjusted.odds_ratio) : DASH}</span>`;
    const marks = row.reference ? `<span class="one" style="left:${xo(1)}%"></span>` : oddsMarks(row, xo, dom, on);
    return `<div class="pv-row${row.reference ? ' ref' : ''}" title="${esc(rowTitle(row))}">`
      + `<div class="lab">${esc(row.category)}${row.fades ? '<span class="tag">parece y no es</span>' : ''}<small>${count(row.n)} entrevistas</small></div>`
      + `<div class="pv-bar"><i style="width:${xp(row.pct)}%;background:${vote.color}"></i><u style="left:${xp(row.lo)}%;width:${Math.max(0, xp(row.hi) - xp(row.lo))}%"></u></div>`
      + `<span class="val">${pctChart(row.pct)}</span><div class="pv-or">${marks}</div>${value}</div>`;
  }).join('');
  const ticks = [];
  for (let t = dom[0]; t <= dom[1] + 1e-9; t *= 2) {
    ticks.push(t);
  }
  const shares = [0, pmax / 2, pmax];
  return `<div class="pv-var"><h4>${esc(item.title)}</h4>`
    + `<p class="csub">Grupo de referencia: ${esc(item.reference || DASH)}${missing(item.test_p) ? '' : ` · independencia: p ${pval(item.test_p)}`}</p>`
    + `<div class="pv-hd"><span class="h0"></span><span class="h1">% que votó ${esc(vote.to)}</span><span class="h2">Razón frente a la referencia</span></div>`
    + rows
    + `<div class="pv-ax"><span></span><div class="b">${shares.map((t) => `<span style="left:${xp(t)}%">${num(t)}%</span>`).join('')}</div>`
    + `<span></span><div class="t">${ticks.map((t) => `<span style="left:${xo(t)}%">${TICK.format(t)}</span>`).join('')}</div><span></span></div>`
    + '</div>';
}

/** «Lo más marcado»: the strongest adjusted effects that pass the correction, one per variable. */
function topBox(vote) {
  const items = vote.top.map((item) => `<li><b>${esc(item.title)}</b>: «${esc(item.category)}», ${pctText(item.pct)} `
    + `frente al ${pctText(item.ref_pct)} de «${esc(item.reference || DASH)}» (razón con todas las variables, ${ratio(item.odds_ratio)}).</li>`);
  const lead = items.length ? ': los efectos más fuertes con todas las variables a la vez, uno por variable.'
    : ': con todas las variables a la vez, ningún efecto pasa la corrección.';
  return `<div class="pv-top"><b>Lo más marcado del voto ${esc(vote.to)}</b>${lead}${items.length ? `<ul>${items.join('')}</ul>` : ''}</div>`;
}

/** The view of question 3 for a vote: «Lo más marcado», the legend, the ten panels and the counts. */
function voteView(vote, alpha) {
  const dom = oddsDomain(vote.panels);
  const tops = vote.panels.flatMap((item) => item.rows.map((row) => (missing(row.hi) ? row.pct : row.hi)))
    .filter((x) => !missing(x));
  const pmax = Math.max(20, Math.ceil(Math.max(0, ...tops) / 20) * 20);
  return topBox(vote)
    + `<div class="pv-legend"><span><i style="background:${vote.color}"></i>% que votó ${esc(vote.to)}, con su intervalo</span>`
    + '<span><i class="ring"></i>razón a solas</span><span><i class="disc"></i>razón con todas las variables</span>'
    + '<span><i class="disc off"></i>no pasa la corrección</span></div>'
    + `<div class="pv-vars">${vote.panels.map((item) => panel(item, vote, dom, pmax, alpha)).join('')}</div>`
    + `<p class="tnote">${count(vote.n)} votantes con partido en la muestra; ${count(vote.n_adjusted)} contestan a todas `
    + 'las variables y entran en la regresión con todas. Escala de las razones logarítmica: el 2 está tan lejos del 1 como el 0,5.</p>';
}

/** The ideology of the voters of an option: the share that voted it in each position of the scale. */
function ideologyView(vote) {
  const columns = vote.ideology.map((item) => `<div class="col"><b>${pctChart(item.pct)}</b><i style="height:${Math.max(0, item.pct)}%;background:${vote.color}"></i></div>`);
  const axis = vote.ideology.map((item) => `<span>${item.position}</span>`);
  return `<div class="pv-ideo">${columns.join('')}</div><div class="pv-ideo-ax">${axis.join('')}</div>`
    + '<div class="pv-ideo-ends"><span>Izquierda</span><span>Derecha</span></div>';
}

/** The profile table of «Ver los datos»: every group of every variable, with all the statistics. */
function profileTable(vote) {
  const head = '<tr><th class="l">Variable</th><th class="l">Grupo</th><th>Entrevistas</th><th>% voto</th><th>Error est.</th>'
    + '<th>IC 95 %</th><th>Riesgo rel.</th><th>Razón a solas</th><th>IC 95 %</th><th>p</th><th>p Holm</th>'
    + '<th>Razón ajustada</th><th>IC 95 %</th><th>p</th><th>p Holm</th><th>Independencia p</th></tr>';
  const interval = (e) => (e && !missing(e.lo) ? `${ratio(e.lo)}–${ratio(e.hi)}` : DASH);
  const rows = vote.panels.flatMap((item) => item.rows.map((row) => {
    const a = row.alone || {};
    const d = row.adjusted || {};
    return `<tr><td class="l">${esc(item.title)}</td><td class="l">${esc(row.category)}${row.reference ? ' (ref.)' : ''}</td>`
      + `<td>${count(row.n)}</td><td>${num(row.pct, 1)}</td><td>${num(row.se, 2)}</td><td>${num(row.lo, 1)}–${num(row.hi, 1)}</td>`
      + `<td>${ratio(row.relative_risk)}</td><td>${ratio(a.odds_ratio)}</td><td>${interval(row.alone)}</td><td>${pval(a.p)}</td>`
      + `<td>${pval(a.p_holm)}</td><td>${ratio(d.odds_ratio)}</td><td>${interval(row.adjusted)}</td><td>${pval(d.p)}</td>`
      + `<td>${pval(d.p_holm)}</td><td>${pval(item.test_p)}</td></tr>`;
  }));
  return `<table id="profile-table"><caption class="sr-only">Perfil del voto ${esc(vote.to)}: entrevistas, porcentaje de `
    + 'voto con su error e intervalo, riesgo relativo y razón de probabilidades a solas y con todas las variables, con sus '
    + `p-valores.</caption><thead>${head}</thead><tbody>${rows.join('')}</tbody></table>`;
}

function setHtml(id, markup) {
  const el = document.getElementById(id);
  if (el) {
    el.innerHTML = markup;
  }
}

/** Draw what the selector changes for `key`, and name the image of question 3 after the vote. */
function paintVote(data, key) {
  const vote = data.votes[key];
  if (!vote) {
    return;
  }
  tryDraw(() => setHtml('vote-view', voteView(vote, data.alpha)), `the panels of ${key}`);
  for (const group of document.querySelectorAll('.pv-fades-vote')) {
    group.hidden = group.dataset.vote !== key;
  }
  const sub = document.getElementById('ideo-sub');
  if (sub) {
    sub.textContent = `% que votó ${vote.to} en cada posición de la escala`
      + (vote.ideology_parties.length ? ` · suma de ${names(vote.ideology_parties)}` : '');
  }
  tryDraw(() => setHtml('ideo-view', ideologyView(vote)), `the ideology of ${key}`);
  const label = document.getElementById('data-vote');
  if (label) {
    label.textContent = vote.to;
  }
  tryDraw(() => setHtml('profile-table-wrap', profileTable(vote)), `the profile table of ${key}`);
  const button = document.querySelector('#p3 .card-img-btn');
  if (button) {
    button.dataset.base = button.dataset.base || button.dataset.file.replace(/\.png$/, '');
    button.dataset.file = `${button.dataset.base}-${fileSlug(vote.label)}.png`;
  }
}

function paint() {
  const data = readInitial();
  const seg = document.getElementById('vote-seg');
  if (!seg || !data.votes) {
    return;
  }
  seg.addEventListener('change', (event) => {
    if (event.target.name === 'vote') {
      paintVote(data, event.target.value);
    }
  });
  const first = seg.querySelector('input:checked') || seg.querySelector('input');
  if (first) {
    paintVote(data, first.value);
  }
}

mountWhenReady(paint, 'No se pudieron dibujar los perfiles.');
wireCardImages(document, showError);
