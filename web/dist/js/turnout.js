// Pure logic of the participation view of «Resultado por territorio» on the page of a past election: one row per
// district or per community with its census, voters, turnout and blank and invalid votes, in the shape the territory
// table sorts (`sortTerritory` of `territory.js`: `name` and `values`). The page script reads the controls, calls
// these functions and writes the DOM.

/** Columns of the participation view, in order: key, header and decimals (`null`: a count in full). */
export const TURNOUT_COLUMNS = [
  {key: 'registered', label: 'Censo', digits: null},
  {key: 'voters', label: 'Votantes', digits: null},
  {key: 'turnout', label: 'Participación', digits: 2},
  {key: 'blank_pct', label: 'En blanco', digits: 2},
  {key: 'invalid_pct', label: 'Nulos', digits: 2},
];

const COUNTS = ['registered', 'voters', 'valid', 'blank', 'invalid'];

const isNumber = (x) => typeof x === 'number' && !Number.isNaN(x);

/**
 * A share in percent rounded to two decimals, as the publication rounds those of each district.
 *
 * @param {(number|null)} part numerator
 * @param {(number|null)} whole denominator
 * @returns {(number|null)} the share, or null without both or with no whole
 */
function share(part, whole) {
  return isNumber(part) && isNumber(whole) && whole > 0 ? Math.round((10000 * part) / whole) / 100 : null;
}

/**
 * The values of a row from the counts of a territory (a `participation` of the part, or the sum of several).
 *
 * @param {object|null} counts `registered`, `voters`, `valid`, `blank` and `invalid`
 * @returns {object} the values of `TURNOUT_COLUMNS`, null where a count is missing
 */
export function turnoutValues(counts) {
  const c = counts || {};
  return {
    registered: isNumber(c.registered) ? c.registered : null,
    voters: isNumber(c.voters) ? c.voters : null,
    turnout: share(c.voters, c.registered),
    blank_pct: share(c.blank, c.valid),
    invalid_pct: share(c.invalid, c.voters),
  };
}

/**
 * Rows of the participation view.
 *
 * @param {Array} regions `districts.regions` of the part (`id`, `name`, `community`, `participation`)
 * @param {string} level `prov`, or `ccaa` to add up the districts of each community (in order of first
 *   appearance)
 * @returns {Array} rows with `id` (null for a community), `name` and `values`; a community with a district without
 *   its count keeps that value null, since a partial sum would mislead
 */
export function turnoutRows(regions, level = 'prov') {
  if (level !== 'ccaa') {
    return regions.map((region) => ({id: region.id, name: region.name, values: turnoutValues(region.participation)}));
  }
  const groups = new Map();
  for (const region of regions) {
    const code = region.community ? region.community.code : `r${region.id}`;
    if (!groups.has(code)) {
      groups.set(code, {name: region.community ? region.community.name : region.name, members: []});
    }
    groups.get(code).members.push(region);
  }
  return [...groups.values()].map(({name, members}) => {
    const sums = {};
    for (const key of COUNTS) {
      const values = members.map((region) => (region.participation || {})[key]);
      sums[key] = values.every(isNumber) ? values.reduce((sum, value) => sum + value, 0) : null;
    }
    return {id: null, name, values: turnoutValues(sums)};
  });
}
