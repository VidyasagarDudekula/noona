// The readings of the card and the machine, and who waits. What is not reported gets no row.
import { h, known, num, gb, pct, span, short, jobLink, when, project } from './util.js';

const MEANS = { idle: 'nothing to do, so the clocks are low. This is normal.', power: 'the power limit', thermal: 'heat',
  hardware: 'the hardware slowing itself down', app_clocks: 'a clock that was set by hand', sync: 'sync boost between cards', other: 'a reason the driver does not name' };

function meter(value, max) {
  if (!known(value) || !known(max) || !max) return h('span', {});
  return h('span', { class: 'meter', 'aria-hidden': 'true' }, h('i', { css: { width: `${Math.min(100, 100 * value / max)}%` } }));
}
const row = (label, value, bar, note) => h('div', { class: 'row' }, h('span', { class: 'label' }, label), h('span', { class: 'value' }, value),
  bar || h('span', {}), h('span', { class: 'muted note' }, note || ''));

export function cardReadings(gpu, now) {
  const rows = [], missing = [];
  const add = (label, value, shown, bar, note) => known(value) ? rows.push(row(label, shown, bar, note)) : missing.push(label[0].toLowerCase() + label.slice(1));
  const shared = now.shared_memory;
  add('Busy', gpu.util, pct(gpu.util), meter(gpu.util, 100), 'share of time a program ran on it, not how much of the chip');
  if (shared && !known(gpu.mem_used_gb)) {
    add('Memory', now.host.mem_used_gb, `${gb(now.host.mem_used_gb)} of ${gb(now.host.mem_total_gb)} GB`, meter(now.host.mem_used_gb, now.host.mem_total_gb),
      'the RAM, shared between processor and GPU');
  } else {
    add('Memory', gpu.mem_used_gb, `${gb(gpu.mem_used_gb)}${known(gpu.mem_total_gb) ? ` of ${gb(gpu.mem_total_gb)}` : ''} GB`, meter(gpu.mem_used_gb, gpu.mem_total_gb));
  }
  add('Memory traffic', gpu.mem_util, pct(gpu.mem_util), meter(gpu.mem_util, 100), 'share of time memory was being read or written');
  add('Power', gpu.power_w, `${num(gpu.power_w)}${known(gpu.power_limit_w) ? ` of ${num(gpu.power_limit_w)}` : ''} W`, meter(gpu.power_w, gpu.power_limit_w),
    known(gpu.power_limit_w) ? '' : 'limit not reported');
  add('Temperature', gpu.temp, `${num(gpu.temp)} °C`, meter(gpu.temp, gpu.temp_limit), known(gpu.temp_limit) ? `slows down at ${num(gpu.temp_limit)} °C` : '');
  if (known(gpu.temp_mem)) rows.push(row('Memory temperature', `${num(gpu.temp_mem)} °C`));
  add('Fan', gpu.fan, pct(gpu.fan), meter(gpu.fan, 100));
  const clocks = [['Graphics clock', 'clock_gpu'], ['Shader clock', 'clock_sm'], ['Memory clock', 'clock_mem'], ['Video clock', 'clock_video']];
  for (const [label, key] of clocks) {
    const v = gpu[key], max = gpu[key + '_max'];
    add(label, v, `${num(v)}${known(max) ? ` of ${num(max)}` : ''} MHz`, meter(v, max));
  }
  if (known(gpu.enc_util)) rows.push(row('Video encoder', pct(gpu.enc_util), meter(gpu.enc_util, 100)));
  if (known(gpu.dec_util)) rows.push(row('Video decoder', pct(gpu.dec_util), meter(gpu.dec_util, 100)));
  if (known(gpu.pcie_gen)) {
    const max = known(gpu.pcie_gen_max) ? `up to gen ${gpu.pcie_gen_max}${known(gpu.pcie_width_max) ? ` ×${gpu.pcie_width_max}` : ''}` : '';
    rows.push(row('PCIe link', `gen ${gpu.pcie_gen}${known(gpu.pcie_width) ? ` ×${gpu.pcie_width}` : ''}`, null, max));
  } else missing.push('PCIe link');
  add('Performance state', gpu.pstate, gpu.pstate, null, 'P0 is the fastest, higher numbers save power');
  const held = gpu.held_back || [];
  const real = held.filter(x => x.code !== 'idle');
  rows.push(row('Held back by', real.length ? h('strong', {}, real.map(x => MEANS[x.code] || x.text).join(', ')) : Array.isArray(gpu.held_back) ? 'nothing' : 'not reported',
    null, !real.length && held.length ? 'idle: clocks are low because there is nothing to do' : ''));
  return h('div', { class: 'readings' }, rows, missing.length ? h('p', { class: 'muted' }, `Not reported by this machine: ${missing.join(', ')}.`) : null);
}

export function processes(gpu, now) {
  const list = gpu.processes || [];
  if (!list.length && !gpu.unlisted_gb) return h('p', { class: 'muted' }, 'No program is using this card.');
  const names = new Map((now.jobs || []).map(j => [j.id, j.name]));
  return h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, 'Program'), h('th', { class: 'n' }, 'PID'), h('th', { class: 'n' }, 'GB'), h('th', {}, 'Job'))),
    h('tbody', {}, list.map(p => h('tr', {}, h('td', { class: 'wrap', title: p.name }, p.name ? short(String(p.name).split('/').pop(), 40) : 'not reported'),
      h('td', { class: 'n' }, String(p.pid)), h('td', { class: 'n' }, known(p.mem_gb) ? gb(p.mem_gb) : ''),
      h('td', { class: 'wrap' }, p.job ? jobLink(p.job, short(names.get(p.job) || p.job.slice(0, 8), 40)) : h('span', { class: 'muted' }, 'not from the queue')))),
    gpu.unlisted_gb > 0.2 ? h('tr', {}, h('td', { colspan: 2, class: 'muted' }, 'Held by programs that are not listed'), h('td', { class: 'n' }, gb(gpu.unlisted_gb)), h('td', {})) : null));
}

export function machine(now) {
  const m = now.host, out = [];
  const add = (label, value, bar, note) => out.push(row(label, value, bar, note));
  if (known(m.cpu_percent)) add('Processor', pct(m.cpu_percent), meter(m.cpu_percent, 100), `${num(m.cpus)} cores${m.load ? `, load ${num(m.load[0], 1)}` : ''}`);
  if (known(m.mem_used_gb)) add('RAM', `${gb(m.mem_used_gb)} of ${gb(m.mem_total_gb)} GB`, meter(m.mem_used_gb, m.mem_total_gb), m.mem_limited ? 'the limit of this container' : '');
  if (known(m.disk_free_gb)) add('Disk free', `${gb(m.disk_free_gb)} of ${gb(m.disk_total_gb)} GB`, meter(m.disk_total_gb - m.disk_free_gb, m.disk_total_gb), 'bar shows what is used');
  if (known(m.uptime)) add('Up for', span(m.uptime));
  if (now.driver) add('GPU driver', now.driver);
  return h('div', { class: 'readings' }, out);
}

export function coreBars(percents) {
  return h('div', { class: 'each' }, h('p', { class: 'muted' }, 'Each core'), h('div', { class: 'cores', role: 'img', 'aria-label': `${percents.length} processor cores` },
    percents.map((p, i) => h('span', { title: `core ${i}: ${known(p) ? Math.round(p) + ' %' : 'not reported'}` }, h('i', { css: { height: `${known(p) ? p : 0}%` } })))));
}

// The queue's reasons in plain words. Any other reason is shown as it is.
const REASONS = [[/^waiting for fair admission$/, 'waits for its turn'], [/^waiting for reserved resources$/, 'is next, as soon as there is room'],
  [/^waiting for dependencies$/, 'waits until the job before it has succeeded'],
  [/^waiting for (\d+)s (gpu|host) quiet window/, (_, s, what) => `is next, after ${s} s of quiet on the ${what === 'gpu' ? 'card' : 'machine'}, because it measures time`]];

function plainReason(job, now) {
  let text = job.reason || 'no reason given';
  for (const [from, to] of REASONS) text = text.replace(from, to);
  return text.replace(/\b[0-9a-f]{32}\b/g, id => now.jobs.find(j => j.id === id)?.name || id.slice(0, 12));
}

const SHOWN = 6;
let allWaiting = false;   // outside, because the list is drawn again with every answer

export function waiting(now, again = () => {}) {
  const list = now.jobs.filter(j => j.state === 'queued');
  if (!list.length) return null;
  const rest = list.length - SHOWN;
  return h('section', {}, h('h2', {}, `Waiting (${list.length})`), h('ol', { class: 'waitlist' }, list.slice(0, allWaiting || rest < 2 ? 200 : SHOWN).map(j =>
    h('li', {}, jobLink(j.id, short(j.name, 60)), ' ', h('span', { class: 'muted' }, `${j.project ? short(project(j.project), 24) + ', ' : ''}${j.gpu_gb ? `${gb(j.gpu_gb)} GB of the card, ` : ''}since ${when(j.submitted)}`),
      h('div', { class: 'why' }, plainReason(j, now))))),
    rest < 2 ? null : h('button', { class: 'quiet', onclick: () => { allWaiting = !allWaiting; again(); } }, allWaiting ? 'Fewer' : `${rest} more`));
}
