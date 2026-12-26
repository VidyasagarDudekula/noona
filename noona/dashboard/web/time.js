// The time picture. The curves and the jobs are one SVG, so that they share one axis.
import { s, h, known, clock, when, gb, num, span, hue, short, stateWord, project, failed } from './util.js';

const HELD = ['idle', 'the power limit', 'heat', 'the hardware', 'a set clock', 'sync boost', 'another reason'];
const IDLE_BELOW = 5;     // percent busy under which the card "stood idle"
const LABEL = 12, LANE = 30, MOST_LANES = 7;

export function heldWords(mask) {
  return HELD.filter((_, i) => i && mask & (1 << i)).join(' and ');
}

const gpuSeries = (data, i, key) => data.gpus?.[i]?.[key] || [];
const memory = (data, i, shared) => shared ? data.ram_gb || [] : gpuSeries(data, i, 'mem_gb');

// Seconds worked, stood idle, and idle while a job was waiting. Only what was recorded counts.
export function account(data) {
  const out = { worked: 0, idle: 0, waiting: 0, recorded: 0, marks: [] };
  const cards = data.gpus || [];
  data.t.forEach((t, i) => {
    const long = Math.min(data.step, data.now - t);   // the newest stretch is not over yet
    const values = cards.map(c => known(c.util_max?.[i]) ? c.util_max[i] : c.util?.[i]).filter(known);
    if (!values.length || long <= 0) return;
    out.recorded += long;
    if (Math.max(...values) >= IDLE_BELOW) { out.worked += long; return; }
    out.idle += long;
    const mid = t + long / 2;
    if ((data.jobs || []).some(j => usesQueueCard(j) && j.submitted <= mid && mid < (j.started ?? j.ended ?? data.now))) {
      out.waiting += long;
      const last = out.marks[out.marks.length - 1];
      if (last && t - last[1] < data.step / 2) last[1] = t + long; else out.marks.push([t, t + long]);
    }
  });
  return out;
}
const usesQueueCard = j => j.gpu_share > 0 || j.gpu_gb > 0 || j.isolation === 'gpu' || j.isolation === 'host';

// The longest stretch in which one job held a good part of the card's memory and did not use the card at all.
// live: only a stretch that is still going on counts.
export function heldIdle(data, total, live = false) {
  if (data.gpus?.length !== 1) return null;
  const c = data.gpus[0], jobs = (data.jobs || []).filter(j => j.started && usesQueueCard(j) && !j.stale);
  let best = null, open = null;
  data.t.forEach((t, i) => {
    const mid = t + Math.min(data.step, data.now - t) / 2, there = jobs.filter(j => j.started <= mid && mid < (j.ended ?? data.now));
    const use = known(c.util_max?.[i]) ? c.util_max[i] : c.util?.[i], mem = c.mem_gb?.[i];
    if (there.length !== 1 || !known(use) || use >= IDLE_BELOW || !known(mem) || mem < Math.max(1, (total || 0) / 4)) { open = null; return; }
    if (open?.job !== there[0]) open = { job: there[0], from: t, to: t, seen: [], waited: false };
    open.to = Math.min(data.now, t + data.step);
    open.seen.push(mem);
    open.waited ||= data.jobs.some(j => j !== open.job && usesQueueCard(j) && j.submitted <= mid && mid < (j.started ?? j.ended ?? data.now));
    if (!best || open.to - open.from >= best.to - best.from) best = open;
  });
  if (live) best = open && data.now - open.to < 3 * data.step + 30 ? open : null;
  if (!best || best.to - best.from < 120) return null;
  return { ...best, gb: best.seen.sort((a, b) => a - b)[best.seen.length >> 1] };   // the median
}

// A path with a gap wherever nothing was recorded, drawn as steps of one bucket: no smoothing, no invented values.
function paths(t, values, step, scale, y, base, now) {
  const x = at => scale(Math.min(at, now));
  let line = '', area = '', run = [];
  const flush = () => {
    if (!run.length) return;
    const pts = run.flatMap(([a, v]) => [`${x(a).toFixed(1)},${y(v).toFixed(1)}`, `${x(a + step).toFixed(1)},${y(v).toFixed(1)}`]);
    line += 'M' + pts.join('L');
    area += `M${x(run[0][0]).toFixed(1)},${base}L${pts.join('L')}L${x(run[run.length - 1][0] + step).toFixed(1)},${base}Z`;
    run = [];
  };
  t.forEach((a, i) => {
    if (!known(values[i])) return flush();
    if (run.length && a - run[run.length - 1][0] > step * 1.5) flush();
    run.push([a, values[i]]);
  });
  flush();
  return { line, area };
}

function gaps(data, values, t0, t1) {
  const out = [];
  let at = t0;
  data.t.forEach((t, i) => {
    if (!known(values[i])) return;
    if (t - at > data.step * 1.5) out.push([at, t]);
    at = Math.max(at, t + data.step);
  });
  const end = Math.min(t1, data.now);
  if (end - at > data.step * 2.5) out.push([at, end]);
  return out;
}

// Whose work a stretch of the curve was: known only while exactly one GPU job ran on a machine with one card.
function owners(data) {
  if (data.gpus?.length !== 1) return [];
  const gpu = (data.jobs || []).filter(j => j.started && (j.gpu_share > 0 || j.gpu_gb > 0) && !j.stale);
  return data.t.map(t => {
    const mid = t + Math.min(data.step, data.now - t) / 2;
    const there = gpu.filter(j => j.started < mid && (j.ended ?? data.now) > mid);
    return there.length === 1 ? hue(there[0].project) : null;
  });
}

const ruler = document.createElement('canvas').getContext('2d');
function widthOf(text) {
  ruler.font = `12px ${getComputedStyle(document.body).fontFamily}`;
  return ruler.measureText(text).width;
}

function ticks(t0, t1, width) {
  const want = Math.max(2, Math.floor(width / 90));
  const size = [10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800].find(v => (t1 - t0) / v <= want) || 604800;
  const shift = new Date(t0 * 1000).getTimezoneOffset() * 60;
  const out = [];
  for (let t = Math.ceil((t0 - shift) / size) * size + shift; t <= t1; t += size) out.push([t, size < 60 ? clock(t, true) : clock(t)]);
  return out;
}

// Jobs go into the first lane where bar and name both fit; a job whose name fits nowhere is drawn without it.
function pack(jobs, x, x0, x1, now, all, own) {
  const lanes = [], placed = [];
  let left = 0;
  const free = (lane, a, b) => (lanes[lane] || []).every(([c, d]) => b + 6 <= c || a >= d + 6);
  // Unfinished jobs get their name first, then the longest.
  const length = j => (j.ended ?? Infinity) - (j.started ?? j.submitted);
  for (const job of [...jobs].sort((a, b) => (b.id === own ? 1 : 0) - (a.id === own ? 1 : 0) || (a.ended ? 1 : 0) - (b.ended ? 1 : 0) || length(b) - length(a) || a.submitted - b.submitted)) {
    const from = Math.max(x0, x(job.submitted)), to = Math.min(x1, Math.max(x(job.ended ?? now), from + 3));
    const name = short(job.name, 28) + (failed(job) ? `  ✕ ${stateWord(job)}` : job.state === 'queued' ? '  waiting' : '');
    const wide = widthOf(name) + 4;
    const wanted = Math.max(x0, job.started ? x(job.started) : from);
    const at = Math.max(x0, Math.min(wanted, x1 - wide));
    const limit = all ? 400 : MOST_LANES;
    let lane = 0, label = true;
    while (lane < limit && !free(lane, Math.min(from, at), Math.max(to, at + wide))) lane++;
    if (lane >= limit) {
      label = false; lane = 0;
      while (lane < limit && !free(lane, from, to)) lane++;
      if (lane >= limit) { left++; continue; }
    }
    (lanes[lane] ||= []).push([label ? Math.min(from, at) : from, label ? Math.max(to, at + wide) : to]);
    placed.push({ job, lane, from, to, at, clipped: at < wanted - 0.5, name: label ? name : null });
  }
  return { placed, lanes: lanes.length, left };
}

export class TimePicture {
  constructor({ compact = false, tools = null } = {}) {
    this.compact = compact;
    this.all = false;
    this.readout = h('p', { class: 'readout', 'aria-live': 'off' });
    this.svg = s('svg', { class: 'time', tabindex: 0, role: 'group', 'aria-label': 'What the card did over time, and the jobs on it. Arrow keys read values.' });
    this.more = h('button', { class: 'quiet', hidden: true, onclick: () => { this.all = !this.all; this.draw(); } });
    this.node = h('div', { class: 'picture' }, h('div', { class: 'above' }, this.readout, tools), this.svg, this.more);
    this.svg.addEventListener('pointermove', e => this.point(this.timeAt(e.clientX - this.svg.getBoundingClientRect().left)));
    this.svg.addEventListener('pointerdown', e => this.point(this.timeAt(e.clientX - this.svg.getBoundingClientRect().left)));
    // On a touch screen the reading stays when the finger is lifted.
    this.svg.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') this.point(null); });
    this.svg.addEventListener('blur', () => this.point(null));
    this.svg.addEventListener('keydown', e => this.key(e));
    this.width = 0;
    this.watch = new ResizeObserver(() => { if (this.node.clientWidth !== this.width) this.draw(); });
    this.watch.observe(this.node);
  }

  set(data, range) {
    this.data = data;
    this.range = range;
    this.draw();
  }

  // "66 % now" beside a strip's name, kept so that it can follow the readings between two drawings.
  said(node, unit, value, from) {
    const write = v => { node.textContent = `${unit === 'GB' ? gb(v) : num(v)} ${unit} now`; };
    write(value);
    this.says.push(range => { const v = from(range); if (known(v)) write(v); });
    return node;
  }

  live(readings) {
    if (!this.range || this.range.past) return;
    Object.assign(this.range, readings);
    for (const say of this.says || []) say(this.range);
  }

  key(e) {
    if (!this.data || e.target !== this.svg) return;
    const [t0, t1] = this.range.window, step = Math.max(this.data.step, (t1 - t0) / 100);
    const at = this.at ?? t1;
    const to = { ArrowLeft: at - step, ArrowRight: at + step, Home: t0, End: t1, Escape: null }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    this.point(to === null ? null : Math.min(t1, Math.max(t0, to)));
  }

  timeAt(px) {
    const [t0, t1] = this.range.window;
    return px < this.x0 || px > this.x1 ? null : t0 + (px - this.x0) / (this.x1 - this.x0) * (t1 - t0);
  }

  point(t) {
    this.at = t;
    const data = this.data;
    if (!data || !this.cross) return;
    if (t === null || t === undefined) {
      this.cross.setAttribute('visibility', 'hidden');
      this.readout.textContent = this.hint;
      return;
    }
    const [t0, t1] = this.range.window;
    const x = this.x0 + (t - t0) / (t1 - t0) * (this.x1 - this.x0);
    this.cross.setAttribute('x1', x);
    this.cross.setAttribute('x2', x);
    this.cross.setAttribute('visibility', 'visible');
    let i = -1;
    for (let k = 0; k < data.t.length; k++) if (data.t[k] <= t && t < data.t[k] + data.step) i = k;
    const parts = [clock(t, true)];
    const cards = data.gpus || [];
    cards.forEach((c, n) => {
      if (i < 0 || !known(c.util?.[i])) return;
      const bits = [`${Math.round(c.util[i])}\u00a0% busy`];
      const mem = memory(data, n, this.range.shared)[i];
      if (known(mem)) bits.push(`${gb(mem)} GB`);
      if (cards.length === 1) {
        if (known(c.power_w?.[i])) bits.push(`${num(c.power_w[i])} W`);
        if (known(c.temp?.[i])) bits.push(`${num(c.temp[i])} °C`);
        if (known(c.clock_gpu?.[i])) bits.push(`${num(c.clock_gpu[i])} MHz`);
        const held = heldWords(c.held?.[i] || 0);
        if (held) bits.push(`held back by ${held}`);
      }
      parts.push((cards.length > 1 ? `card ${n}: ` : '') + bits.join(', '));
    });
    if (parts.length === 1) parts.push('card not recorded');
    const there = (data.jobs || []).filter(j => j.submitted <= t && t < (j.ended ?? data.now));
    const running = there.filter(j => j.started && j.started <= t), waiting = there.length - running.length;
    if (running.length) parts.push(`running: ${running.slice(0, 3).map(j => short(j.name, 24)).join(', ')}${running.length > 3 ? ` and ${running.length - 3} more` : ''}`);
    if (waiting) parts.push(`${waiting} waiting`);
    this.readout.textContent = parts.join('  ·  ');
  }

  draw() {
    const data = this.data, width = this.node.clientWidth;
    this.width = width;
    if (!data || !width) return;
    const focus = this.svg.contains(document.activeElement) ? document.activeElement.getAttribute?.('href') : null;
    const [t0, t1] = this.range.window, cards = data.gpus || [];
    const x0 = width < 500 ? 30 : 44, x1 = width - 1;
    this.x0 = x0; this.x1 = x1;
    const x = t => x0 + (t - t0) / (t1 - t0) * (x1 - x0);
    const kids = [s('defs', {}, s('pattern', { id: this.compact ? 'hatch2' : 'hatch', width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
      s('line', { x1: 0, y1: 0, x2: 0, y2: 6, class: 'hatch' })))];
    const hatch = `url(#${this.compact ? 'hatch2' : 'hatch'})`;
    const times = ticks(t0, t1, x1 - x0);
    let y = 0;
    this.says = [];
    const sums = account(data);
    const whose = owners(data);

    const strip = (title, values, top, height, unit, current, extra = {}) => {
      y += 24;
      const yy = v => y + height - Math.min(1, Math.max(0, v / top)) * height;
      kids.push(s('text', { x: x0, y: y - 8, class: 'title' }, title,
        known(current) && !this.range.past ? this.said(s('tspan', { class: 'now', dx: 8 }), unit, current, extra.from) : null));
      if (!values.some(known)) {
        kids.push(s('rect', { x: x0, y, width: x1 - x0, height, fill: hatch }), s('text', { x: (x0 + x1) / 2, y: y + height / 2 + 4, class: 'note mid' }, 'not recorded'));
      } else {
        for (const [a, b] of gaps(data, values, t0, t1)) {
          const from = Math.max(x0, x(a)), w = Math.min(x1, x(b)) - from;
          if (w < 1) continue;
          kids.push(s('rect', { x: from, y, width: w, height, fill: hatch }));
          if (w > 110 && height >= 30) kids.push(s('text', { x: from + w / 2, y: y + height / 2 + 4, class: 'note mid' }, 'not recorded'));
        }
      }
      for (const [t] of times) kids.push(s('line', { x1: x(t), x2: x(t), y1: y, y2: y + height, class: 'grid' }));
      kids.push(s('line', { x1: x0, x2: x1, y1: y, y2: y, class: 'grid' }), s('line', { x1: x0, x2: x1, y1: y + height, y2: y + height, class: 'base' }));
      kids.push(s('text', { x: x0 - 6, y: y + 8, class: 'tick end' }, num(top)), s('text', { x: x0 - 6, y: y + height, class: 'tick end' }, '0'));
      const inside = s('svg', { x: x0, y: y - 1, width: x1 - x0, height: height + 2, viewBox: `${x0} ${y - 1} ${x1 - x0} ${height + 2}` });
      if (extra.peak) inside.append(s('path', { d: paths(data.t, extra.peak, data.step, x, yy, y + height, data.now).area, class: 'peak' }));
      const p = paths(data.t, values, data.step, x, yy, y + height, data.now);
      if (extra.fill) {
        // Grey where nobody can be named, the project's colour where one job had the card to itself.
        const names = extra.tint ? whose : [];
        for (const who of [null, ...new Set(names.filter(Boolean))]) {
          const part = values.map((v, i) => (names[i] || null) === who ? v : null);
          inside.append(s('path', { d: paths(data.t, part, data.step, x, yy, y + height, data.now).area, class: who ? `area own ${who}` : 'area' }));
        }
      }
      inside.append(s('path', { d: p.line, class: 'line' }));
      let end = values.length - 1;
      while (end >= 0 && !known(values[end])) end--;
      const live = end >= 0 && !this.range.past && data.now - data.t[end] < data.step * 2.5;
      kids.push(inside);
      if (live && extra.tint !== undefined) kids.push(s('circle', { cx: Math.min(x1, x(Math.min(data.now, data.t[end] + data.step))), cy: yy(values[end]), r: 3, class: 'live' }));
      y += height;
    };

    const small = width < 500;
    const busyHeight = small ? 72 : this.compact ? 110 : width >= 900 ? 170 : 130;
    const many = cards.length > 1;
    cards.forEach((c, n) => {
      const g = this.range.gpus[n] || {};
      const total = this.range.shared ? this.range.ramTotal : g.mem_total_gb;
      const mem = memory(data, n, this.range.shared);
      const name = many ? `Card ${n}  ` : '';
      strip(`${name}Busy`, c.util || [], 100, many ? 44 : busyHeight, '%', g.util, { fill: true, tint: true, peak: c.util_max, from: r => r.gpus[n]?.util });
      if (n === 0 && sums.marks.length) {
        for (const [a, b] of sums.marks) {
          const from = Math.max(x0, x(a)), to = Math.min(x1, x(b));
          if (to > from) kids.push(s('rect', { x: from, y: y + 1, width: Math.max(2, to - from), height: 4, class: 'waited' }));
        }
        y += 4;
      }
      strip(name + (this.range.shared ? 'Memory (RAM, shared with the GPU)' : 'Memory'), mem,
        total || Math.ceil(Math.max(1, ...mem.filter(known))), many ? 30 : small ? 52 : this.compact ? 60 : 80, 'GB', this.range.shared ? this.range.ramUsed : g.mem_used_gb,
        { fill: true, tint: true, from: r => r.shared ? r.ramUsed : r.gpus[n]?.mem_used_gb });
      if (!many && !this.compact) {
        const watts = c.power_w || [], temps = c.temp || [];
        if (watts.some(known)) strip('Power', watts, g.power_limit_w || Math.ceil(Math.max(...watts.filter(known)) / 50 + 0.01) * 50, 34, 'W', g.power_w, { from: r => r.gpus[n]?.power_w });
        if (temps.some(known)) strip('Temperature', temps, g.temp_limit || 100, 34, '°C', g.temp, { from: r => r.gpus[n]?.temp });
      }
    });
    if (!cards.length) y += 8;

    y += 16;
    for (const [t, label] of times) {
      const at = x(t), anchor = at - x0 < 20 ? 'start' : x1 - at < 20 ? 'end' : 'mid';
      kids.push(s('text', { x: at, y, class: `tick ${anchor}` }, label));
    }
    y += 12;

    const jobs = (data.jobs || []).filter(j => j.submitted < t1 && (j.ended ?? data.now) > t0);
    const packed = pack(jobs, x, x0, x1, data.now, this.all, this.range.own);
    const laneTop = y;
    for (const [t] of times) if (packed.lanes) kids.push(s('line', { x1: x(t), x2: x(t), y1: laneTop, y2: laneTop + packed.lanes * LANE, class: 'grid' }));
    for (const { job, lane, from, to, at, clipped, name } of packed.placed) {
      const top = laneTop + lane * LANE, bar = top + LABEL + 5;
      const began = job.started ? Math.min(to, Math.max(from, x(job.started))) : to;
      const bad = failed(job);
      const words = `${job.name}, ${project(job.project) || 'no project'}, ${stateWord(job)}` +
        (job.started ? `, ran ${span((job.ended ?? data.now) - job.started)}` : '') + `, submitted ${when(job.submitted)}`;
      kids.push(s('a', { href: `#/job/${encodeURIComponent(job.id)}`, class: `lane ${hue(job.project)}${this.range.own && job.id !== this.range.own ? ' other' : ''}`, 'aria-label': words },
        s('title', {}, words),
        s('rect', { x: from, y: top, width: Math.max(14, to - from), height: LANE - 2, class: 'hit' }),
        began > from ? s('rect', { x: from, y: bar + 3, width: began - from, height: 3, class: 'wait' }) : null,
        job.started && job.started < t1 && to > x0 ? s('rect', { x: began, y: bar, width: Math.max(2, to - began), height: 9, rx: 2, class: 'run' }) : null,
        bad && !name ? s('text', { x: Math.min(x1 - 5, to + 8), y: bar + 9, class: 'cross mid' }, '✕') : null,
        name ? s('text', { x: clipped ? x1 : at, y: top + LABEL, class: clipped ? 'name end' : 'name' }, name) : null));
    }
    y = laneTop + Math.max(1, packed.lanes) * LANE;
    if (!jobs.length) kids.push(s('text', { x: x0, y: laneTop + 18, class: 'note' }, 'No jobs in this time.'));

    this.cross = s('line', { y1: 16, y2: y, class: 'cross-line', visibility: 'hidden' });
    kids.push(this.cross);
    this.svg.setAttribute('width', width);
    this.svg.setAttribute('height', y + 4);
    this.svg.replaceChildren(...kids);
    this.more.hidden = !(packed.left || this.all && packed.lanes > MOST_LANES);
    this.more.textContent = packed.left ? `Draw ${packed.left} more jobs` : 'Fewer lanes';
    this.hint = this.compact ? '' : matchMedia('(hover: none)').matches ? 'Touch the picture to read one moment.' : 'Point at the picture to read one moment.';
    if (focus) this.svg.querySelector(`[href="${CSS.escape(focus)}"]`)?.focus();
    this.point(this.at);
  }
}

// The same numbers as a table.
export function tableOf(data, shared) {
  const size = Math.max(1, Math.ceil(data.t.length / 24));
  const mean = list => { const v = list.filter(known); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
  const rows = [];
  for (let i = 0; i < data.t.length; i += size) {
    (data.gpus || []).forEach((c, n) => {
      const of = key => mean((c[key] || []).slice(i, i + size));
      const mem = mean(memory(data, n, shared).slice(i, i + size));
      if (!known(of('util')) && !known(mem)) return;
      const cell = (v, d) => h('td', { class: 'n' }, known(v) ? d(v) : '');
      rows.push(h('tr', {}, h('td', {}, clock(data.t[i])), data.gpus.length > 1 ? h('td', {}, String(n)) : null,
        cell(of('util'), v => num(v)), cell(mem, gb), cell(of('power_w'), num), cell(of('temp'), num), cell(of('clock_gpu'), num)));
    });
  }
  return h('table', {}, h('thead', {}, h('tr', {}, ['From', data.gpus?.length > 1 ? 'Card' : null, 'Busy %', 'Memory GB', 'Power W', 'Temp °C', 'Clock MHz']
    .filter(Boolean).map((t, i) => h('th', { class: i ? 'n' : null }, t)))), h('tbody', {}, rows));
}
