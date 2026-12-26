// One picture per question, made only from fields of the report. A picture that cannot find its fields returns nothing,
// and the report's own text, which is always offered below, has to do.
import { h, s, known, num, share, short } from './util.js';

const finite = v => typeof v === 'number' && Number.isFinite(v);
const up = (v, to) => Math.ceil(v / to - 1e-9) * to;
const caption = text => h('p', { class: 'muted cap' }, text);

function bar(value, max, cls) {
  return h('span', { class: `meter ${cls || ''}`, 'aria-hidden': 'true' }, h('i', { css: { width: `${Math.max(0, Math.min(100, 100 * value / (max || 1)))}%` } }));
}
const bars = rows => h('div', { class: 'bars' }, rows.map(([label, value, max, shown, cls]) =>
  h('div', { class: 'row' }, h('span', { class: 'label' }, label), h('span', { class: 'value' }, shown), bar(value, max, cls))));

// A horizontal scale with marks at percentages of its width, for dot plots that must stay readable at 400 px.
function scale(low, high, format, rows) {
  const at = v => `${100 * (v - low) / (high - low || 1)}%`;
  return h('div', { class: 'dots' }, rows.map(row => h('div', { class: 'row' }, h('span', { class: 'label' }, row.label),
    h('span', { class: 'track' },
      row.band ? h('i', { class: 'band', css: { left: at(row.band[0]), width: `${100 * (row.band[1] - row.band[0]) / (high - low || 1)}%` } }) : null,
      known(row.zero) ? h('i', { class: 'zero', css: { left: at(row.zero) } }) : null,
      row.link ? h('i', { class: 'link', css: { left: at(Math.min(...row.link)), width: `${100 * Math.abs(row.link[1] - row.link[0]) / (high - low || 1)}%` } }) : null,
      row.marks.map(([v, cls, title]) => h('i', { class: `dot ${cls}`, title, css: { left: at(v) } })),
      known(row.median) ? h('i', { class: 'median', css: { left: at(row.median) } }) : null),
    h('span', { class: 'value' }, row.shown || ''))),
  h('div', { class: 'row axis' }, h('span', {}), h('span', { class: 'ends' }, h('span', {}, format(low)), h('span', {}, format(high))), h('span', {})));
}

function lineChart(points, series, { xLabel, yMax, chosen, format = v => num(v), xFormat = v => num(v) }) {
  const W = window.innerWidth < 560 ? 360 : 560, H = 190, L = 44, R = 12, T = 12, B = 34;
  const xs = points.map(p => p.x), x0 = Math.min(...xs), x1 = Math.max(...xs);
  const top = yMax || Math.max(...series.flatMap(k => points.map(p => p[k.key]))) * 1.15 || 1;
  const x = v => L + (v - x0) / (x1 - x0 || 1) * (W - L - R), y = v => T + (1 - v / top) * (H - T - B);
  return h('figure', {}, series.length > 1 ? h('figcaption', { class: 'legend' }, series.map(k => h('span', {}, h('i', { class: k.cls }), k.name))) : null,
    s('svg', { class: 'chart', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${series.map(k => k.name).join(' and ')} by ${xLabel}` },
      [0, 0.5, 1].map(f => [s('line', { x1: L, x2: W - R, y1: y(top * f), y2: y(top * f), class: 'grid' }), s('text', { x: L - 6, y: y(top * f) + 4, class: 'tick end' }, format(top * f))]),
      known(chosen) ? [s('line', { x1: x(chosen), x2: x(chosen), y1: T, y2: H - B, class: 'chosen' })] : null,
      series.map(k => [s('path', { d: 'M' + points.map(p => `${x(p.x)},${y(p[k.key])}`).join('L'), class: `line ${k.cls}` }),
        points.map(p => s('circle', { cx: x(p.x), cy: y(p[k.key]), r: 3.5, class: `pt ${k.cls}` }, s('title', {}, `${k.name} ${format(p[k.key])} at ${xFormat(p.x)}`)))]),
      [x0, x1].map((v, i) => s('text', { x: x(v), y: H - B + 16, class: `tick ${i ? 'end' : 'start'}` }, xFormat(v))),
      s('text', { x: (L + W - R) / 2, y: H - 4, class: 'tick mid' }, xLabel)));
}

const times = gain => { const f = Math.exp(Math.abs(gain)); return f >= 2 ? `${num(f, 1)} times` : `${num((f - 1) * 100, 1)} %`; };
const middle = list => { const v = [...list].sort((a, b) => a - b), n = v.length >> 1; return v.length % 2 ? v[n] : (v[n - 1] + v[n]) / 2; };

// Every run on one axis, A above and B below.
function duel(d) {
  const runs = d.runs;
  if (!runs?.length) return null;
  const all = runs.flatMap(r => [r.A, r.B]);
  if (!all.every(finite)) return null;
  const high = Math.max(...all) * 1.08, unit = d.spec?.metric ? '' : ' s';
  const value = v => `${Number(v.toPrecision(3))}${unit}`;
  return h('div', {},
    d.verdict && known(d.gain) && d.verdict !== 'same' ? h('p', { class: 'answer dup' }, `${d.verdict} wins, by about ${times(d.gain)} in a typical pair.`) : null,
    scale(0, high, value, ['A', 'B'].map(k => {
      const mid = middle(runs.map(r => r[k]));
      return { label: k, median: mid, shown: value(mid), marks: runs.map((r, i) => [r[k], k === 'A' ? 'ring' : 'solid', `${k}, pair ${i + 1}: ${value(r[k])}`]) };
    })),
    caption(`${runs.length} ${runs.length > 1 ? 'pairs' : 'pair'}, one dot for each run; the upright mark and the number are the median. ${d.spec?.metric ? 'The number each run printed' : 'Time of each run'}${d.spec?.lower ? ', lower is better' : ''}.`),
    d.spec?.A ? h('dl', { class: 'ab' }, ['A', 'B'].flatMap(k => [h('dt', {}, k), h('dd', {}, h('code', {}, short(d.spec[k].join(' '), 200)))])) : null);
}

function why(d) {
  if (!d.found && d.served === null) return null;
  const found = d.found || {}, cause = new Set(found.cause || []);
  const scores = Object.entries(found.scores || {}).filter(([, v]) => Array.isArray(v) && finite(v[0]));
  const most = Math.max(0.05, ...scores.map(([, v]) => Math.abs(v[0])));
  return h('div', {},
    d.served ? h('p', {}, h('span', { class: 'muted' }, 'The served answer, '), h('strong', {}, d.served_right ? 'right' : 'wrong'), h('span', { class: 'muted' }, ':')) : null,
    d.served ? h('blockquote', {}, short(d.served, 400)) : null,
    d.dice ? caption(`Asked again with other dice, it was right ${d.dice.right} of ${d.dice.of} times.`) : null,
    found.sentences?.length ? h('p', { class: 'answer' }, 'The sentence that caused it:') : null,
    (found.sentences || []).map(([part, , sentence]) => h('blockquote', { class: 'guilty' }, h('mark', {}, sentence), h('div', { class: 'muted' }, `in “${part}…”`))),
    !cause.size && found.note ? h('p', {}, `No cause named: ${found.note}.`) : null,
    scores.length ? h('div', {}, caption(`How many more answers were right when a part of the question was left out (${found.reruns} reruns).`),
      h('div', { class: 'bars' }, scores.map(([name, v]) => h('div', { class: `row ${cause.has(name) ? 'guilty' : ''}` },
        h('span', { class: 'label', title: name }, name), h('span', { class: 'value' }, `${v[0] >= 0 ? '+' : '−'}${Math.round(Math.abs(v[0]) * 100)}`),
        bar(Math.max(0, v[0]), most, cause.has(name) ? 'strong' : ''))))) : null);
}

function jam(d) {
  const rows = d.rows || d.limits;
  if (d.question === 'blame' && rows?.length && rows.every(r => finite(r.share) && finite(r.tokens))) {
    return h('div', {}, h('div', { class: 'legend' }, h('span', {}, h('i', { class: 'soft' }), 'share of the tokens (what a bill would show)'), h('span', {}, h('i', { class: 'solid' }), 'share of the waiting they caused')),
      h('div', { class: 'pairs' }, rows.map(r => h('div', { class: 'pair' }, h('span', { class: 'label' }, r.tenant),
        h('div', {}, h('div', { class: 'line2' }, bar(r.tokens, 1, 'soft'), h('span', {}, share(r.tokens))), h('div', { class: 'line2' }, bar(r.share, 1, 'strong'), h('span', {}, share(r.share)))),
        h('span', { class: 'muted' }, `the others waited ${num(r.wait)} s`)))));
  }
  if (d.question === 'what if' && rows?.length && rows.every(r => finite(r.e2e) && finite(r.e2e_new))) {
    const high = Math.max(...rows.flatMap(r => [r.e2e, r.e2e_new])) * 1.05;
    return h('div', {}, h('div', { class: 'legend' }, h('span', {}, h('i', { class: 'ring' }), 'now'), h('span', {}, h('i', { class: 'solid' }), 'with the limit')),
      scale(0, high, v => `${num(v)} s`, rows.map(r => ({ label: r.tenant, link: [r.e2e, r.e2e_new], shown: `${num(r.e2e, 1)} → ${num(r.e2e_new, 1)} s`,
        marks: [[r.e2e, 'ring', 'now'], [r.e2e_new, 'solid', 'with the limit']] }))), caption('Mean time for an answer, per tenant.'));
  }
  return null;
}

function smallestPrompt(e) {
  const lines = [];
  let skipped = 0;
  const flush = () => { if (skipped) lines.push(h('div', { class: 'gone' }, `${skipped} ${skipped > 1 ? 'lines' : 'line'} not needed`)); skipped = 0; };
  const text = new Map(e.kept.map((k, i) => [k, e.text[i]]));
  for (let i = 0; i < e.pieces; i++) {
    if (!text.has(i)) { skipped++; continue; }
    flush();
    if (text.get(i).trim()) lines.push(h('div', {}, short(text.get(i).trim(), 200)));
  }
  flush();
  return h('section', {}, h('h4', {}, `${e.kept_tokens} of ${e.tokens} tokens were enough for the same answer`), h('div', { class: 'prompt' }, lines),
    h('blockquote', {}, short(String(e.answer).replace(/<\|[^|]*\|>/g, ''), 200)));
}

function insights(d) {
  const out = [], ok = k => d[k] && !d[k].error ? d[k] : null;
  const small = ok('smallest prompt')?.each;
  if (small?.length) out.push(smallestPrompt(small.reduce((a, b) => a.kept_tokens / a.tokens <= b.kept_tokens / b.tokens ? a : b)));
  const reads = (ok('where it reads')?.each || []).filter(e => e.generated_same);
  if (reads.length) {
    const e = reads.reduce((a, b) => a.kept <= b.kept ? a : b), used = new Set(e.reading);
    out.push(h('section', {}, h('h4', {}, `Only ${used.size} of ${e.layers} layers have to read the document`),
      h('div', { class: 'cells', role: 'img', 'aria-label': `layers that read it: ${e.reading.map(i => i + 1).join(', ')}` },
        Array.from({ length: e.layers }, (_, i) => h('i', { class: used.has(i) ? 'on' : '', title: `layer ${i + 1}` }))),
      caption(`Layer 1 to ${e.layers}. ${share(1 - e.kept)} of its attention memory was deleted and the answer stayed the same.`)));
  }
  const seats = ok('free seats');
  if (seats?.step_ms?.length > 1) {
    out.push(h('section', {}, h('h4', {}, seats.gain > 1.2 ? `${seats.batch} at once made ${num(seats.gain, 1)} times the tokens per second` : 'Few free seats'),
      lineChart(seats.step_ms.map(([b, ms]) => ({ x: Math.log2(b), ms })), [{ key: 'ms', name: 'ms for one step', cls: 'solid' }],
        { xLabel: 'texts in one batch', yMax: up(Math.max(...seats.step_ms.map(p => p[1])) * 1.25, 10), xFormat: v => num(2 ** v), format: v => `${num(v)}` }),
      caption('Milliseconds for one step. A flat line means a bigger batch is nearly free.')));
  }
  const early = ok('decided early');
  if (early?.count?.length) {
    const most = Math.max(...early.count) || 1;
    out.push(h('section', {}, h('h4', {}, `The choice is made by layer ${num(early.mean)} of ${early.layers}, on average`),
      h('div', { class: 'columns', role: 'img', 'aria-label': 'at which layer the final choice was first on top' },
        early.count.map((c, i) => h('span', { title: `layer ${i}: ${c}` }, h('i', { css: { height: `${100 * c / most}%` } })))),
      caption('For how many words the final choice was first on top at each layer, first layer on the left.')));
  }
  const room = ok('speed limit');
  if (room && finite(room.share)) {
    out.push(h('section', {}, h('h4', {}, `One step takes ${num(1 / room.share, 1)} times as long as reading the weights once`),
      bars([['reading the weights', 1000 / room.limit, 1000 / room.got, `${num(1000 / room.limit, 1)} ms`], ['one step for one text', 1000 / room.got, 1000 / room.got, `${num(1000 / room.got, 1)} ms`]])));
  }
  const copy = ok('copy meter');
  if (copy?.runs?.length) {
    const most = Math.max(...copy.runs.flatMap(r => [r.plain, r.lookup]));
    out.push(h('section', {}, h('h4', {}, `Guessing from the prompt: ${num(copy.gain, 1)} times as fast`),
      bars(copy.runs.flatMap((r, i) => [[`answer ${i + 1}, plain`, r.plain, most, `${num(r.plain, 2)} s`, 'soft'], [`answer ${i + 1}, guessing`, r.lookup, most, `${num(r.lookup, 2)} s${r.same ? '' : ', changed'}`]]))));
  }
  const again = d.repeated;
  if (again && finite(again.share) && again.share >= 0.05) {
    out.push(h('section', {}, h('h4', {}, 'Prompt tokens that repeat the start of an earlier prompt'),
      bars([[`${num(again.again)} of ${num(again.total)}`, again.share, 1, share(again.share)]])));
  }
  return out.length ? h('div', { class: 'stack' }, out) : null;
}

function dial(d) {
  if (!d.table?.length) return null;
  const points = d.table.map(r => ({ x: r.strength * 100, old: r.old * 100, fresh: r.new * 100 })).sort((a, b) => a.x - b.x);
  if (!points.every(p => finite(p.old) && finite(p.fresh))) return null;
  return h('div', {}, lineChart(points, [{ key: 'old', name: 'old ability', cls: 'p0' }, { key: 'fresh', name: 'new skill', cls: 'p1' }],
    { xLabel: 'strength of the fine-tune', yMax: 100, chosen: known(d.strength) ? d.strength * 100 : null, format: v => `${num(v)} %`, xFormat: v => `${num(v)} %` }),
    known(d.strength) ? caption(`The dashed line is the chosen strength, ${share(d.strength)}.`) : null);
}

function sources(d) {
  const found = d.findings;
  if (!found?.length || !found.every(f => finite(f.change) && finite(f.random))) return null;
  const abilities = [...new Set(found.map(f => f.ability))];
  const most = up(Math.max(0.1, ...found.flatMap(f => [Math.abs(f.change), f.random])) * 1.1, 0.1);
  const signed = v => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.round(Math.abs(v) * 100)}`;
  return h('div', {}, abilities.map(a => h('section', {}, h('h4', {}, a),
    scale(-most, most, v => `${signed(v)} points`, found.filter(f => f.ability === a).map(f => ({ label: f.source, band: [-f.random, f.random], zero: 0,
      shown: signed(f.change) + (f.named ? (f.change < 0 ? ', gives it' : ', takes it') : ''), marks: [[f.change, f.named ? 'solid' : 'ring', `${f.source} ${signed(f.change)}`]] }))))),
    caption('What changes when one source is left out. The grey band is as far as leaving out random rows moves it.'));
}

function preview(d) {
  if (![d.change, d.low, d.high].every(finite)) return null;
  const most = up(Math.max(0.02, Math.abs(d.low), Math.abs(d.high)) * 1.2, 0.05);
  const points = v => `${v >= 0 ? '+' : '−'}${num(Math.abs(v) * 100, 1)}`;
  return h('div', {}, scale(-most, most, v => `${points(v)} points`, [{ label: 'liked answers', zero: 0, link: [d.low, d.high], shown: points(d.change), marks: [[d.change, 'solid', 'predicted']] }]),
    caption(`Predicted change, with its 95 % range. The line in the middle is no change.${known(d.liked) ? ` Now ${share(d.liked)} of ${num(d.reactions)} are liked.` : ''}`));
}

function gate(d) {
  if (d.tests?.approved) {
    const names = { approved: 'approved jobs (should open)', made_up: 'messages the model made up', outside: 'your prompts from outside' };
    return h('div', {}, bars(Object.entries(names).filter(([k]) => d.tests[k]?.count).map(([k, label]) =>
      [label, d.tests[k].opened, d.tests[k].count, `${d.tests[k].opened} of ${d.tests[k].count}`])), caption('For how many prompts the gate opened for the fine-tune.'));
  }
  if (d.counts) {
    const total = Object.values(d.counts).reduce((a, b) => a + b, 0);
    return bars(Object.entries(d.counts).map(([k, v]) => [k, v, total, num(v)]));
  }
  return null;
}

function squares(list, total) {
  return h('div', { class: 'squares', role: 'img', 'aria-label': `${list.filter(x => x[0]).length} of ${total} the same` },
    list.map(([same, title]) => h('i', { class: same ? 'same' : 'diff', title })));
}
function replay(d) {
  if (d.kind === 'try' && d.tried) return h('div', {}, squares(Array.from({ length: d.tried }, (_, i) => [i < d.same, i < d.same ? 'same' : 'different']), d.tried), caption(`${d.same} of ${d.tried} answers computed again bit for bit.`));
  if (!d.answers?.length) return null;
  const list = d.answers.map(a => [!a.wrong, `${a.name}: ${a.wrong || 'every bit the same'}`]);
  for (const c of d.cannot || []) list.push([false, `${c.name}: ${c.why}`]);
  const same = list.filter(x => x[0]).length;
  return h('div', {}, h('p', { class: 'answer dup' }, `${same} of ${list.length} answers computed again, bit for bit.`), squares(list, list.length),
    caption('One square per served answer. A crossed square is not the same.'));
}

function eyetest(d) {
  if (!Array.isArray(d)) return null;
  return h('div', { class: 'stack' }, d.map(model => h('section', {}, h('h4', {}, `${model.model}${model.input ? `, input ${model.input.join(' × ')}` : ''}`),
    model.error ? h('p', {}, `Could not be examined: ${model.error}`) : null,
    (model.findings || []).map(f => {
      const longest = model.input?.[1] - 1;
      return h('div', { class: `seen ${f.level}` }, h('b', {}, f.level === 'problem' ? 'Problem' : f.level === 'waste' ? 'Waste' : 'Fine'), h('div', {}, f.text,
        f.kind === 'reach' && finite(f.reach) && longest > 0 ? h('div', { class: 'ruler' }, bar(f.reach, longest, 'strong'), h('span', { class: 'muted' }, `looks back ${f.reach} of ${longest} tokens`)) : null));
    }))));
}

function check(d) {
  if (!d.findings || d.why) return null;
  const facts = d.facts, counts = facts?.counts;
  return h('div', {},
    d.findings.map(f => h('div', { class: 'seen problem' }, h('b', {}, String(f.kind).replace(/^other: /, '')), h('div', {}, f.why))),
    !d.findings.length ? h('p', {}, 'Nothing was found. That does not prove the script right.') : null,
    counts ? caption(`Looked at ${num(facts.steps)} optimizer steps, ${num(counts.sequences)} sequences and ${num(counts.trained)} trained words.`) : null);
}

function receipts(d) {
  if (!d.answers) return null;
  return h('div', {}, bars([['can be computed again', d.usable, d.answers, `${num(d.usable)} of ${num(d.answers)}`],
    ...Object.entries(d.unusable || {}).map(([why, n]) => [why, n, d.answers, num(n), 'soft'])]),
    d.model ? caption(`${d.model}${d.vllm ? `, vLLM ${d.vllm}` : ''}`) : null);
}

const PICTURES = { check, receipts, duel, why, jam, insights, dial, sources, preview, gate, replay, eyetest };
export const TITLES = { duel: 'Is it really faster?', eyetest: 'What can the model see?', insights: 'What does the job waste?', receipts: 'Receipts', replay: 'Computed again',
  why: 'What caused the answer?', check: 'Does the training script do what was asked?', dial: 'How far to turn the fine-tune down', sources: 'Which data did it?',
  gate: 'Only its own jobs', jam: 'Who makes the others wait?', preview: 'Will people like the new version better?' };

export function featureParts(finding) {
  let picture = null;
  try { picture = PICTURES[finding.feature]?.(finding.data || {}); } catch (error) { console.warn(finding.feature, error); }
  const text = finding.text || finding.data?.text;
  const words = text ? (Array.isArray(text) ? text.join('\n') : String(text)) : '';
  const full = !words ? null : picture ? h('details', {}, h('summary', {}, 'Full report'), h('pre', {}, words)) : h('pre', {}, words);
  return { picture, full };
}

export function featureBlock(finding) {
  const { picture, full } = featureParts(finding);
  return h('div', { class: 'feature' }, picture, full);
}
