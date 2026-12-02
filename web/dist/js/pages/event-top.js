// The top of the pages of an election, shared by the event page (`/{scope}`, Promedios) and the detail of a past
// election (`/elecciones/{scope}/{date}`): the sparkline of each party card and the arrows of their carousel, and the
// index of the sections in the event bar, which scrolls in place and lands on the section the URL asks for.
import {sparklineSvg} from '../sparkline.js';
import {dropParam, sectionTarget, withSection} from '../url-state.js';

/** Days of the average the sparkline of a party card covers, and the sampling step. */
const SPARK_DAYS = 365;
const SPARK_STEP = 7;

/**
 * Draw the sparkline of every party card (`article.pc[data-name]`): the mean of the last year of the average,
 * one point a week. On a past election the average ends at the shortest horizon of its model, so the year is the
 * one before the vote.
 *
 * @param {object} initial the page's initial data (`series.mean`)
 */
export function paintCards(initial) {
  const mean = (initial.series && initial.series.mean) || {};
  for (const card of document.querySelectorAll('article.pc[data-name]')) {
    const svg = card.querySelector('svg.spark');
    const values = mean[card.dataset.name];
    if (!svg || !values) {
      continue;
    }
    const recent = values.slice(-SPARK_DAYS);
    const sampled = recent.filter((_, i) => i % SPARK_STEP === 0 || i === recent.length - 1);
    sparklineSvg(svg, sampled);
  }
}

/**
 * Wire the arrows of the party carousel (`#pcards`): shown when the strip overflows, each scrolls one view, the one
 * at an end disabled. Touch and trackpads scroll the strip on their own.
 */
export function wireCardsCarousel() {
  const strip = document.getElementById('pcards');
  const prev = document.querySelector('.pcarousel .pc-arrow.prev');
  const next = document.querySelector('.pcarousel .pc-arrow.next');
  if (!strip || !prev || !next) {
    return;
  }
  const update = () => {
    const overflow = strip.scrollWidth > strip.clientWidth + 1;
    prev.hidden = !overflow;
    next.hidden = !overflow;
    prev.disabled = strip.scrollLeft <= 0;
    next.disabled = strip.scrollLeft + strip.clientWidth >= strip.scrollWidth - 1;
  };
  prev.addEventListener('click', () => strip.scrollBy({left: -strip.clientWidth, behavior: 'smooth'}));
  next.addEventListener('click', () => strip.scrollBy({left: strip.clientWidth, behavior: 'smooth'}));
  strip.addEventListener('scroll', update, {passive: true});
  new ResizeObserver(update).observe(strip);
  update();
}

/** Ids of the sections of the page (the `section.event-section` it renders). */
export const sectionIds = () => [...document.querySelectorAll('section.event-section[id]')].map((section) => section.id);

/**
 * Scroll to the section the URL asks for (`seccion` of the query, which the old seats URLs bring, or a loose token
 * of the fragment such as `#resultados&coalition=PP,VOX`, which the browser does not scroll to by itself), once the
 * charts above it are drawn, and drop `seccion` from the query, keeping the fragment.
 *
 * @param {string[]} ids the ids the URL can ask for (the sections, and any card a page lands on)
 */
export function scrollToSection(ids) {
  const {pathname, search, hash} = window.location;
  const target = sectionTarget(search, hash, ids);
  if (target) {
    document.getElementById(target).scrollIntoView();
  }
  if (new URLSearchParams(search).has('seccion')) {
    window.history.replaceState(null, '', pathname + dropParam(search, 'seccion') + hash);
  }
}

/**
 * Catch the links of the index of the sections (`.event-index`): scroll to the section and write its anchor in the
 * fragment without losing the state of the controls (`withSection`). Without JavaScript they are plain anchors.
 */
export function wireSectionIndex() {
  const ids = sectionIds();
  for (const link of document.querySelectorAll('.event-index a[href^="#"]')) {
    const id = link.getAttribute('href').slice(1);
    if (!ids.includes(id)) {
      continue;
    }
    link.addEventListener('click', (event) => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
        return;
      }
      event.preventDefault();
      document.getElementById(id).scrollIntoView({behavior: 'smooth'});
      const {pathname, search, hash} = window.location;
      window.history.replaceState(null, '', pathname + search + withSection(hash, id));
    });
  }
}
