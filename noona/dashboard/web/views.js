// The three views. Each is built once and then updated in place, so that focus and scroll position stay.
import { h, known, num, gb, pct, span, when, clock, short, hue, project, headline, stateWord, jobLink, usesCard, RUNNING, failed, get } from './util.js';
import { TimePicture, account, tableOf, heldIdle } from './time.js';
import { cardReadings, processes, machine, coreBars, waiting } from './card.js';
import { featureBlock, featureParts, TITLES } from './features.js';

const RANGES = [[900, '15 min', '15 minutes'], [3600, '1 h', 'hour'], [21600, '6 h', '6 hours'], [86400, '24 h', '24 hours']];
const SHORTEST = 180;   // s: a younger recording still gets an axis this wide, and fills it from the left
const WORDS = ['No', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine'];
const count = n => n < 10 ? WORDS[n] : num(n);

// The headline.
export function sentence(now) {
  const gpus = now.gpus || [];
  const queued = now.jobs.filter(j => j.state === 'queued').length;
  const tail = !now.queue?.running ? 'The job queue is not running.' : queued ? `${count(queued)} ${queued > 1 ? 'jobs wait' : 'job waits'}.` : 'Nothing is waiting.';
  if (!gpus.length) return { text: `No GPU can be read here. ${tail}`, title: 'no GPU' };
  if (gpus.length > 1) {
    const busy = gpus.filter(g => g.util >= 5).length;
    const how = busy === gpus.length ? `All ${gpus.length}` : `${busy ? count(busy) : 'None'} of ${gpus.length}`;
    return { text: `${how} cards ${busy === 1 ? 'is' : 'are'} busy. ${tail}`, title: `${busy}/${gpus.length} busy` };
  }
  const g = gpus[0];
  const shared = now.shared_memory && !known(g.mem_used_gb);
  const used = shared ? now.host.mem_used_gb : g.mem_used_gb, total = shared ? now.host.mem_total_gb : g.mem_total_gb;
  const whole = v => num(v, Math.abs(v - Math.round(v)) < 0.05 || v >= 100 ? 0 : 1);
  const facts = [known(g.util) ? `${Math.round(g.util)}\u00a0% busy` : null,
    known(used) ? `${gb(used)}${known(total) ? ` of ${whole(total)}` : ''}\u00a0GB of ${shared ? 'shared ' : ''}memory in use` : null].filter(Boolean).join(', ');
  const running = now.jobs.filter(j => RUNNING.includes(j.state) && usesCard(j) && !j.stale);
  const outside = (g.processes || []).filter(p => !p.job);
  const active = g.util >= 5;
  let who, title;
  if (running.length === 1) { who = `${short(running[0].name, 60)} has the card`; title = short(running[0].name, 30); }
  else if (running.length > 1) { who = `${running.length === 2 ? `${short(running[0].name, 30)} and ${short(running[1].name, 30)}` : `${count(running.length)} jobs`} share the card`; title = `${running.length} jobs`; }
  else if (active || outside.length) { who = now.queue?.running ? 'A program outside the queue has the card' : 'The card is in use'; title = 'in use'; }
  else { who = 'The card is idle'; title = 'idle'; }
  return { text: `${who}: ${facts || 'nothing reported'}. ${tail}`, title: `${known(g.util) ? Math.round(g.util) + ' % ' : ''}${title}` };
}

// What the queue noted at the end of a job, if it says more than the word before it.
function why(job) {
  if (job.exit_code === 124 && job.ended) return `: stopped at its time limit${job.max_seconds ? ` of ${span(job.max_seconds)}` : ''}`;
  return job.reason && job.reason !== job.state && job.reason !== 'command exited' ? `: ${job.reason}` : '';
}

function notices(now) {
  const q = now.queue || {}, out = [];
  if (now.gpu_error) out.push(['The GPU cannot be read.', now.gpu_error]);
  if (!q.running) out.push(['The job queue is not running.', `${q.error && !/not running/.test(q.error) ? q.error + '. ' : ''}${now.gpus?.length ? 'The card and the machine are' : 'The machine is'} shown all the same.`]);
  if (q.paused) out.push(['The queue is paused.', 'Running jobs go on, no new one starts until noona resume.']);
  if (q.safe_mode) out.push(['The queue is in safe mode.', q.safe_mode.reason || (typeof q.safe_mode === 'string' ? q.safe_mode : 'See noona status.')]);
  for (const w of q.warnings || []) out.push(['Warning.', typeof w === 'string' ? w : w.warning || JSON.stringify(w)]);
  return out.map(([head, text]) => h('p', { class: 'notice' }, h('strong', {}, head), ' ', text));
}

function finishedRow(j) {
  return h('tr', { class: failed(j) ? 'bad' : '' },
    h('td', { class: 'wrap' }, h('i', { class: `key ${hue(j.project)}` }), jobLink(j.id, short(j.name, 60)), j.found?.length ? h('div', { class: 'muted found' }, 'found: ' + j.found.join(', ')) : null),
    h('td', { class: 'wrap opt', title: j.project }, short(project(j.project), 30)), h('td', {}, (failed(j) ? '✕ ' : '') + stateWord(j)),
    h('td', { class: 'n opt' }, j.started && j.ended ? span(j.ended - j.started) : ''), h('td', { class: 'n' }, when(j.ended)),
    h('td', { class: 'n opt' }, known(j.gpu_peak_gb) && j.gpu_peak_gb > 0 ? `${gb(j.gpu_peak_gb)} GB` : ''));
}

export class NowView {
  constructor(app) {
    this.app = app;
    this.seconds = RANGES.some(r => r[0] === +localStorage.getItem('range')) ? +localStorage.getItem('range') : 3600;
    this.card = 0;
    this.since = null;   // when recording began
    this.ends = new Map();   // how finished jobs ended, which the history's short form does not say
    this.buttons = RANGES.map(([v, label]) => h('button', { 'aria-pressed': String(v === this.seconds), onclick: () => this.setRange(v) }, label));
    this.begun = h('span', { class: 'muted begun' });
    this.picture = new TimePicture({ tools: h('div', { class: 'ranges', role: 'group', 'aria-label': 'How far back' }, this.begun, this.buttons) });
    this.sentence = h('h1', {});
    this.account = h('p', { class: 'account' });
    this.notices = h('div', {});
    this.table = h('div', { class: 'scroll' });
    this.tableBox = h('details', { ontoggle: () => this.fillTable() }, h('summary', {}, 'The same as a table'), this.table);
    this.cardTitle = h('h2', {});
    this.cardPick = h('div', { class: 'pick' });
    this.readings = h('div', {});
    this.procs = h('div', {});
    this.wait = h('div', {});
    this.machine = h('div', {});
    this.cores = h('div', {});
    this.blackbox = h('pre', {}, 'Asking…');
    this.boxWrap = h('details', { hidden: true, ontoggle: () => this.fillBox() }, h('summary', {}, 'Before the last restart (black box)'), this.blackbox);
    this.done = h('tbody', {});
    this.doneNote = h('p', { class: 'muted' });
    this.older = h('button', { class: 'quiet', hidden: true, onclick: () => this.loadDone(true) }, 'Older jobs');
    this.doneWrap = h('table', { class: 'jobs' }, h('thead', {}, h('tr', {}, ['Job', 'Project', 'End', 'Ran for', 'Ended', 'Card peak'].map((t, i) =>
      h('th', { class: [i > 2 ? 'n' : '', [1, 3, 5].includes(i) ? 'opt' : ''].join(' ') }, t)))), this.done);
    this.node = h('div', {}, this.notices, this.sentence, this.account,
      this.picture.node, this.tableBox,
      h('div', { class: 'two' }, this.cardSection = h('section', {}, this.cardTitle, this.cardPick, this.readings),
        h('div', {}, this.wait, this.procSection = h('section', {}, h('h2', {}, 'Programs on the card'), this.procs),
          h('section', {}, h('h2', {}, 'The machine'), this.machine, this.cores, this.boxWrap))),
      h('section', {}, h('h2', {}, 'Finished jobs'), this.doneNote, this.doneWrap, this.older));
    this.loadHistory(true);
    this.loadDone();
    get('api/blackbox').then(b => { this.box = b; this.boxWrap.hidden = !(b.present && b.text); }).catch(() => {});
  }

  fillBox() { if (this.box?.text) this.blackbox.textContent = this.box.text; }

  setRange(v) {
    this.seconds = v;
    localStorage.setItem('range', v);
    this.buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(RANGES[i][0] === v)));
    this.history = null;
    this.loadHistory(true);
  }

  // How many seconds the axis shows: the chosen range, or only as far back as there is anything to show.
  shown() {
    const now = this.app.now?.time;
    return this.since && now ? Math.min(this.seconds, Math.max(SHORTEST, Math.ceil(now - this.since))) : this.seconds;
  }

  async loadHistory(full) {
    if (this.busy && !full) return;
    this.busy = true;
    const chosen = this.seconds, seconds = this.shown();
    try {
      const points = Math.min(600, Math.max(120, Math.round((this.node.clientWidth || 900) / 2)));
      const have = !full && seconds === chosen && this.history;
      const since = have && have.t.length ? have.t[have.t.length - 1] : null;
      let data = await get(`api/history?seconds=${seconds}&points=${points}${since ? `&since=${since}` : ''}`);
      if (chosen !== this.seconds) return;
      if (since) {
        if (data.step === have.step) data = merge(have, data, seconds);
        else data = await get(`api/history?seconds=${seconds}&points=${points}`);
      }
      this.since = data.start;
      // The first answer tells when recording began: if that is recent, ask again for just that much, in finer steps.
      if (this.shown() < seconds * 0.8) { this.busy = false; return this.loadHistory(true); }
      this.history = data;
      this.loaded = Date.now();
      this.draw();
    } catch (error) {
      console.warn(error.message);
    } finally {
      this.busy = false;
    }
  }

  // A job that fills the card and does not use it.
  unused(now) {
    const held = this.history && heldIdle(this.history, now.gpus?.[0]?.mem_total_gb, true);
    if (!held) return [];
    const queued = now.jobs.filter(j => j.state === 'queued').length;
    return [h('p', { class: 'notice' }, h('strong', {}, `${short(held.job.name, 40)} has held ${gb(held.gb)} GB for ${span(held.to - held.from)} without using the card`),
      queued ? `, while ${queued === 1 ? 'one job waits' : `${queued} jobs wait`}.` : '.')];
  }

  // Without a card and without a job there is nothing a picture could show.
  hidePicture() {
    const none = !this.app.now.gpus?.length && !this.history?.jobs?.length;
    this.picture.node.hidden = this.tableBox.hidden = none;
  }

  draw() {
    const data = this.history, now = this.app.now;
    if (!data || !now) return;
    for (const j of data.jobs || []) Object.assign(j, this.ends.get(j.id), now.jobs.find(x => x.id === j.id)?.stale ? { stale: true } : null);
    const young = data.start && data.now - data.start < this.seconds;
    const from = young ? data.start : data.now - this.seconds;
    this.begun.textContent = young ? `recording since ${clock(data.start)}` : '';
    this.hidePicture();
    this.picture.set(data, { window: [from, Math.max(data.now, from + SHORTEST)], gpus: now.gpus, shared: now.shared_memory,
      ramTotal: now.host.mem_total_gb, ramUsed: now.host.mem_used_gb });
    const a = account(data);
    const label = RANGES.find(r => r[0] === this.seconds)[2];
    this.account.replaceChildren();
    if (!data.gpus?.length || !a.recorded) this.account.append(data.gpus?.length ? 'Recording has just begun.' : '');
    else {
      const recorded = a.recorded < this.seconds * 0.95 ? `In the ${span(a.recorded)} recorded so far` : `In the last ${label}`;
      const cards = data.gpus.length > 1 ? 'some card' : 'the card';
      if (a.idle < data.step) this.account.append(`${recorded}, ${cards} was busy the whole time`);
      else if (a.worked < data.step) this.account.append(`${recorded}, ${cards} stood idle the whole time`);
      else this.account.append(`${recorded}, ${cards} worked ${span(a.worked)} and stood idle ${span(a.idle)}`);
      if (a.waiting >= Math.max(10, data.step)) this.account.append(', ', h('span', { class: 'waitmark' }, `${span(a.waiting)} of it with a job waiting`));
      this.account.append('.');
    }
    this.fillTable();
  }

  fillTable() {
    if (this.tableBox.open && this.history) this.table.replaceChildren(tableOf(this.history, this.app.now.shared_memory));
  }

  update(now) {
    this.sentence.textContent = sentence(now).text;
    this.notices.replaceChildren(...notices(now), ...this.unused(now));
    const gpus = now.gpus || [];
    this.card = Math.min(this.card, Math.max(0, gpus.length - 1));
    const g = gpus[this.card];
    this.cardSection.hidden = this.procSection.hidden = !g;
    this.node.classList.toggle('nocard', !g);
    this.hidePicture();
    this.cardTitle.textContent = g ? (gpus.length > 1 ? `Card ${g.index}: ${g.name}` : `The card: ${g.name}`) : 'The card';
    const picks = gpus.length > 1 ? gpus.map((c, i) => h('button', { 'aria-pressed': String(i === this.card), onclick: () => { this.card = i; this.update(this.app.now); } },
      h('b', {}, `Card ${c.index}`), h('span', {}, `${known(c.util) ? pct(c.util) : '?'}${known(c.temp) ? `, ${num(c.temp)} °C` : ''}`))) : [];
    const focused = [...this.cardPick.children].indexOf(document.activeElement);
    this.cardPick.replaceChildren(...picks);
    if (focused >= 0) this.cardPick.children[focused]?.focus();
    this.readings.replaceChildren(...(g ? [cardReadings(g, now)] : []));
    this.procs.replaceChildren(...(g ? [processes(g, now)] : []));
    swap(this.wait, waiting(now, () => this.update(this.app.now)));
    this.machine.replaceChildren(machine(now));
    const cores = (now.host.core_percent || []).filter(known);
    this.cores.replaceChildren(...(cores.length ? [coreBars(now.host.core_percent)] : []));
    this.picture.live({ gpus, ramUsed: now.host.mem_used_gb });
    const step = this.history?.step || 2;
    if (Date.now() - (this.loaded || 0) >= Math.min(30000, Math.max(1900, step * 1000))) this.loadHistory(false);
  }

  async loadDone(more) {
    try {
      const data = await get(`api/jobs?limit=${more ? 50 : 15}${more && this.next ? `&before=${encodeURIComponent(this.next)}` : ''}`);
      for (const j of data.jobs) this.ends.set(j.id, { exit_code: j.exit_code, found: j.found });
      this.draw();
      const rows = data.jobs.map(finishedRow);
      if (more) this.done.append(...rows); else { keepFocus(this.done, rows); }
      this.next = data.next;
      this.older.hidden = !data.next;
      const total = Object.values(data.counts || {}).reduce((a, b) => a + b, 0);
      this.doneWrap.hidden = !this.done.children.length;
      this.doneNote.hidden = !!this.done.children.length;
      this.doneNote.textContent = total ? 'No finished job yet.' : 'No jobs yet. Try: noona run --gpu-share 100 --gpu-gb 8 -- python train.py';
    } catch (error) {
      console.warn(error.message);
    }
  }

  changed() { this.loadDone(); this.loadHistory(true); }
}

function keepFocus(box, rows) {
  const href = box.contains(document.activeElement) ? document.activeElement.getAttribute('href') : null;
  box.replaceChildren(...rows);
  if (href) box.querySelector(`[href="${CSS.escape(href)}"]`)?.focus();
}
// Replace only when the words changed, so a link being read or focused stays where it is.
function swap(box, node) {
  if (box.textContent !== (node?.textContent || '')) box.replaceChildren(...(node ? [node] : []));
}

function merge(old, fresh, seconds) {
  const from = fresh.t.length ? fresh.t[0] : Infinity;
  const keep = old.t.map(t => t < from && t + old.step > fresh.now - seconds);
  const join = (a = [], b = []) => [...a.filter((_, i) => keep[i]), ...b];
  const jobs = new Map((old.jobs || []).map(j => [j.id, j]));
  for (const j of fresh.jobs || []) jobs.set(j.id, j);
  return { ...fresh, t: join(old.t, fresh.t), cpu: join(old.cpu, fresh.cpu), ram_gb: join(old.ram_gb, fresh.ram_gb),
    gpus: (fresh.gpus || []).map((g, n) => Object.fromEntries(Object.keys(g).map(k => [k, join(old.gpus?.[n]?.[k], g[k])]))),
    jobs: [...jobs.values()].filter(j => (j.ended ?? fresh.now) > fresh.now - seconds) };
}

const clean = text => text.replace(/\x1b\][^\x07]*\x07|\x1b\[[0-9;?]*[ -\/]*[@-~]/g, '').replace(/[^\n]*\r(?!\n)/g, '').replace(/\r\n/g, '\n');

export class JobView {
  constructor(app, id) {
    this.app = app;
    this.id = id;
    this.head = h('div', {});
    this.picture = new TimePicture({ compact: true });
    this.pictureBox = h('section', {}, h('h2', {}, 'The card while it ran'), this.picture.node);
    this.pictureBox.hidden = true;
    this.cardWords = h('div', {});
    this.found = h('div', {});
    this.log = h('pre', { class: 'log', tabindex: 0, 'aria-label': 'Output of the job' });
    this.logNote = h('p', { class: 'muted' });
    this.title = h('div', {});
    this.node = h('div', {}, h('p', { class: 'back' }, h('a', { href: '#/' }, '← Now')), this.title, h('div', { class: 'jobtop' }, this.head, this.cardWords), this.pictureBox, this.found,
      h('section', {}, h('h2', {}, 'Output'), this.logNote, this.log));
    this.text = '';
    this.load();
  }

  async load() {
    let job;
    try {
      job = await get(`api/job/${encodeURIComponent(this.id)}`);
    } catch (error) {
      if (error.status === 404 || error.status === 400) this.title.replaceChildren(h('h1', {}, 'There is no such job.'));
      return;
    }
    this.job = job;
    this.show(job);
    this.loadLog();
    this.loadPicture(job);
  }

  show(job) {
    const end = job.ended ?? this.app.now?.time;
    const facts = [
      ['Project', job.project], ['Owner', job.owner], ['Session', job.session], ['Folder', job.cwd],
      ['Submitted', when(job.submitted)], ['Waited', job.started ? span(job.started - job.submitted) : job.state === 'queued' ? span(end - job.submitted) + ' so far' : ''],
      [job.ended ? 'Ran for' : 'Running for', job.started ? span(end - job.started) : ''],
      ['Exit code', known(job.exit_code) ? String(job.exit_code) : ''],
      ['Asked for', [job.gb ? `${gb(job.gb)} GB of RAM` : '', job.cpus ? `${num(job.cpus, 0)} processors` : '', job.gpu_share ? `${num(job.gpu_share)} % of the card` : ''].filter(Boolean).join(', ')],
      ['Alone on', job.isolation === 'host' ? 'the whole machine' : job.isolation === 'gpu' ? 'the card' : ''],
      ['Measurement', job.measurement_valid === false ? `disturbed: ${(job.interference || []).join('; ')}` : job.measurement_valid ? 'undisturbed' : ''],
    ].filter(([, v]) => v);
    const asked = job.gpu_gb, peak = job.gpu_peak_gb, top = Math.max(asked || 0, peak || 0);
    this.title.replaceChildren(
      h('h1', { class: 'jobname' }, h('i', { class: `key ${hue(job.project)}` }), job.name),
      h('p', { class: 'account' }, h('strong', {}, (failed(job) ? '✕ ' : '') + stateWord(job)), why(job)),
      this.failLine = h('p', { class: 'failline', hidden: true }));
    this.sayError();
    this.head.replaceChildren(...[
      h('pre', { class: 'command' }, Array.isArray(job.command) ? job.command.join(' ') : job.command || ''),
      h('dl', {}, facts.flatMap(([k, v]) => [h('dt', {}, k), h('dd', {}, v)])),
      top ? h('div', { class: 'asked bars' }, [['Card memory asked for', asked, 'soft'], [(job.ended ? 'Most it used' : 'Most it has used') + (peak > asked + 0.05 ? ', over what it asked' : ''), peak, 'strong']].filter(x => known(x[1]) && x[1] > 0).map(([label, v, cls]) =>
        h('div', { class: 'row' }, h('span', { class: 'label' }, label), h('span', { class: 'value' }, `${gb(v)} GB`), h('span', { class: `meter ${cls}` }, h('i', { css: { width: `${100 * v / top}%` } }))))) : null,
      job.left_running ? h('p', { class: 'notice' }, `It left something running: ${typeof job.left_running === 'string' ? job.left_running : JSON.stringify(job.left_running)}`) : null].filter(Boolean));

    const c = job.card;
    this.cardWords.replaceChildren();
    if (c && c.covered > 0) {
      const lines = [];
      if (c.covered < 0.95) lines.push(`Only ${Math.round(c.covered * 100)} % of this run was recorded; the numbers are about that part.`);
      if (known(c.util)) lines.push(`The card was ${Math.round(c.util)} % busy on average.${c.util < 40 && c.util >= 1 ? ' The rest of the time nothing ran on it.' : ''}`);
      if (known(c.power_w)) lines.push(`It drew ${num(c.power_w)} W on average${known(c.energy_wh) ? `, ${num(c.energy_wh, c.energy_wh < 10 ? 1 : 0)} Wh in all` : ''}.`);
      if (known(c.temp_max)) lines.push(`It got as warm as ${num(c.temp_max)} °C.`);
      const held = c.held || {}, slowed = ['power', 'thermal', 'hardware', 'app_clocks', 'sync', 'other'].filter(k => held[k] >= 0.01);
      const names = { power: 'the power limit', thermal: 'heat', hardware: 'the hardware', app_clocks: 'a set clock', sync: 'sync boost', other: 'an unnamed reason' };
      for (const k of slowed) lines.push(`The clock was held back by ${names[k]} for ${Math.round(held[k] * 100)} % of this run.`);
      if (!slowed.length) lines.push('Nothing held the clock back.');
      if (c.others) lines.push(`${c.others} other GPU ${c.others > 1 ? 'jobs' : 'job'} ran at some time meanwhile, so these numbers are the card's, not this job's alone.`);
      if (job.ended && asked && peak && asked > 1.5 * peak + 1) lines.push(`It asked for ${gb(asked)} GB of the card; the most seen was ${gb(peak)}. A smaller --gpu-gb would leave room for others, but it is read every 2 s: a shorter peak is not in it.`);
      this.cardWords.append(h('section', {}, h('h2', {}, 'What the card did'), this.idleWords = h('p', { hidden: true }), lines.map(t => h('p', {}, t))));
    }

    const findings = job.findings || [];
    this.found.replaceChildren(...findings.map(f => h('section', {}, h('h2', {}, TITLES[f.feature] || f.feature), featureBlock(f))));
  }

  async loadPicture(job) {
    const now = this.app.now;
    if (!job.started || !now?.gpus?.length || !usesCard(job)) return;
    const end = job.ended ?? now.time, pad = Math.max(8, (end - job.started) * 0.08);
    const t0 = job.started - pad, t1 = Math.min(now.time, end + pad);
    if (now.time - t0 > 90000) return;
    try {
      const data = await get(`api/history?seconds=${Math.ceil(now.time - t0)}&points=${Math.min(600, Math.round(600 * (now.time - t0) / (t1 - t0)))}`);
      const inside = data.t.some((t, i) => t >= job.started - data.step && t <= end && data.gpus.some(g => known(g.util[i])));
      this.pictureBox.hidden = !inside;
      for (const j of data.jobs || []) if (j.id === job.id) Object.assign(j, { exit_code: job.exit_code, found: job.found });
      const held = heldIdle(data, now.gpus[0].mem_total_gb);
      if (this.idleWords && held?.job.id === job.id) {
        this.idleWords.hidden = false;
        this.idleWords.replaceChildren(h('strong', {}, `For ${span(held.to - held.from)} in a row it held ${gb(held.gb)} GB and did not use the card${held.waited ? ', while other jobs waited' : ''}.`));
      }
      if (inside) this.picture.set(data, { own: job.id, window: [t0, t1], gpus: now.gpus, shared: now.shared_memory, ramTotal: now.host.mem_total_gb, ramUsed: now.host.mem_used_gb, past: !!job.ended });
    } catch (error) {
      console.warn(error.message);
    }
  }

  // The last line of the output that names an error.
  sayError() {
    const line = this.job && failed(this.job) && this.text.split('\n').findLast(x => /^\s*[\w.]*(Error|Exception|Interrupt)\b/.test(x));
    if (line) { this.failLine.hidden = false; this.failLine.textContent = short(line.trim(), 220); }
  }

  async loadLog() {
    if (this.reading) return;
    this.reading = true;
    try {
      const data = await get(`api/log/${encodeURIComponent(this.id)}?${known(this.end) ? `from=${this.end}` : 'tail=65536'}`);
      const bottom = this.log.scrollHeight - this.log.scrollTop - this.log.clientHeight < 8 || !known(this.end);
      if (known(this.end) && data.size < this.end) this.text = '';
      if (!known(this.end) && data.from > 0) this.cut = data.from;
      this.more = known(this.end) && data.to > this.end && data.to < data.size;  // one answer holds only so much
      this.end = data.to;
      if (data.text) {
        this.text = (this.text + data.text).slice(-200000);
        this.log.textContent = clean(this.text);
        if (bottom) this.log.scrollTop = this.log.scrollHeight;
        this.sayError();
      }
      this.log.hidden = !this.text;
      this.logNote.textContent = !this.text ? 'No output.' : this.cut ? 'The end of the output.' : '';
    } catch (error) {
      this.log.hidden = !this.text;
      if (error.status === 404) this.logNote.textContent = 'No output is kept for this job.';
    } finally {
      this.reading = false;
    }
    if (this.more && !this.gone && !document.hidden) setTimeout(() => { if (!this.gone) this.loadLog(); }, 100);
  }

  draw() {}
  update() {
    const now = this.app.now;
    if (now) this.picture.live({ gpus: now.gpus || [], ramUsed: now.host.mem_used_gb });
    if (this.job?.ended && this.more) this.loadLog();
    if (this.job && !this.job.ended) {
      this.loadLog();
      if (Date.now() - (this.looked || 0) > 10000) { this.looked = Date.now(); this.load(); }
    }
  }
  changed() { this.load(); }
}

export class FoundView {
  constructor() {
    this.filters = h('div', { class: 'filters', role: 'group', 'aria-label': 'Show one question' });
    this.list = h('div', {});
    this.node = h('div', {}, h('h1', {}, 'What Noona found'), this.filters, this.list);
    this.cache = new Map();
    this.only = null;
    this.seen = new IntersectionObserver(entries => entries.forEach(e => { if (e.isIntersecting) { this.seen.unobserve(e.target); this.fill(e.target); } }), { rootMargin: '400px' });
    this.changed();
  }

  async changed() {
    let data;
    try { data = await get('api/findings'); } catch (error) { console.warn(error.message); return; }
    const key = JSON.stringify(data.findings.map(f => [f.job, f.feature, f.exit_code, f.ended, f.headline]));
    if (key === this.key) return;
    this.key = key;
    this.cache.clear();  // a report that was read while its job ran is out of date
    if (!data.findings.length) {
      this.filters.replaceChildren();
      this.list.replaceChildren(h('p', {}, 'Nothing yet. A finding appears when a job asks a question, for example:'),
        h('pre', {}, 'noona duel --gpu-share 100 --gpu-gb 8 -- python a.py -- python b.py\nnoona run --gpu-share 50 --gpu-gb 8 --eyetest -- python train.py'));
      return;
    }
    this.seen.disconnect();
    this.items = data.findings.map(f => {
      const full = h('div', {}), picture = h('div', { class: 'picture-side' });
      const node = h('article', {}, h('div', { class: 'what' },
        h('p', { class: 'muted' }, TITLES[f.feature] || f.feature),
        h('h2', {}, headline(f.headline) || f.feature),
        h('p', { class: 'muted' }, jobLink(f.job, short(f.name, 60)), f.ended ? `  ·  ${when(f.ended)}` : ''), full), picture);
      node.dataset.job = f.job;
      node.dataset.feature = f.feature;
      this.seen.observe(node);
      return node;
    });
    this.list.replaceChildren(...this.items);
    const counts = new Map();
    for (const f of data.findings) counts.set(f.feature, (counts.get(f.feature) || 0) + 1);
    if (!counts.has(this.only)) this.only = null;
    this.filters.replaceChildren(...[[null, 'All', data.findings.length], ...[...counts].map(([k, n]) => [k, TITLES[k] || k, n])].map(([k, label, n]) => {
      const button = h('button', { onclick: () => this.pick(k) }, label, ' ', h('span', { class: 'muted' }, String(n)));
      button.dataset.feature = k || '';
      return button;
    }));
    this.pick(this.only);
  }

  pick(feature) {
    this.only = feature;
    for (const b of this.filters.children) b.setAttribute('aria-pressed', String(b.dataset.feature === (feature || '')));
    for (const node of this.items) node.hidden = !!feature && node.dataset.feature !== feature;
  }

  async fill(node) {
    const { job, feature } = node.dataset;
    try {
      if (!this.cache.has(job)) this.cache.set(job, get(`api/job/${encodeURIComponent(job)}`));
      const data = await this.cache.get(job);
      const finding = (data.findings || []).find(f => f.feature === feature);
      if (!finding) return;
      const { picture, full } = featureParts(finding);
      // With no picture the report's own words are the answer and go where the picture would.
      node.querySelector('.picture-side').replaceChildren(...[picture || full].filter(Boolean));
      if (picture && full) node.querySelector('.what').lastChild.replaceChildren(full);
    } catch (error) {
      this.cache.delete(job);
      console.warn(error.message);
    }
  }

  draw() {}
  update() {}
}
