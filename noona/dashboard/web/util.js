// Small helpers. Everything that comes from the server reaches the page as a text node, so a job name can never be markup.

function build(node, attrs, kids) {
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'css') for (const [p, v] of Object.entries(value)) node.style.setProperty(p, v);
    else node.setAttribute(key, value === true ? '' : value);
  }
  for (const kid of kids.flat(3)) if (kid !== null && kid !== undefined && kid !== false) node.append(kid);
  return node;
}

export const h = (tag, attrs, ...kids) => build(document.createElement(tag), attrs, kids);
export const s = (tag, attrs, ...kids) => build(document.createElementNS('http://www.w3.org/2000/svg', tag), attrs, kids);

export const known = v => v !== null && v !== undefined && !Number.isNaN(v);
export const num = (v, digits = 0) => known(v) ? v.toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits }) : 'not reported';
export const gb = v => num(v, v >= 100 ? 0 : 1);
export const pct = v => known(v) ? `${Math.round(v)} %` : 'not reported';
export const share = v => `${Math.round(v * 100)} %`;

export function span(seconds) {
  if (!known(seconds)) return '';
  const t = Math.max(0, Math.round(seconds));
  if (t < 60) return `${t} s`;
  if (t < 3600) return `${Math.floor(t / 60)} min${t < 600 && t % 60 ? ` ${t % 60} s` : ''}`;
  if (t < 86400) return `${Math.floor(t / 3600)} h${Math.floor(t % 3600 / 60) ? ` ${Math.floor(t % 3600 / 60)} min` : ''}`;
  return `${Math.floor(t / 86400)} d ${Math.floor(t % 86400 / 3600)} h`;
}

const two = n => String(n).padStart(2, '0');
export function clock(t, seconds = false) {
  const d = new Date(t * 1000);
  return `${two(d.getHours())}:${two(d.getMinutes())}${seconds ? ':' + two(d.getSeconds()) : ''}`;
}
export function when(t) {
  if (!known(t)) return '';
  const d = new Date(t * 1000), today = new Date().toDateString() === d.toDateString();
  return today ? clock(t) : `${d.getDate()} ${'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ')[d.getMonth()]} ${clock(t)}`;
}

// One colour per project, the same on every page and in every browser: its place in the server's list of projects.
const HUES = ['p0', 'p2', 'p3', 'p1'];   // brick last: it can read as trouble
let projects = [];
export function setProjects(list) { if (Array.isArray(list)) projects = [...list]; }
export function hue(name) {
  let at = projects.indexOf(name || '');
  if (at < 0) at = projects.push(name || '') - 1;   // an older server sends no list: the order the page met them in
  return HUES[at % HUES.length];
}

export const short = (text, n) => { const t = [...String(text ?? '')]; return t.length > n ? t.slice(0, n - 1).join('') + '…' : t.join(''); };

// A project is often the folder a job was submitted from; its last part is what people call it.
export const project = name => String(name || '').replace(/\/+$/, '').split('/').pop();

// Reports open in capitals and go on for a paragraph. A heading wants the first sentence, spoken normally.
export function headline(text) {
  const first = String(text || '').replace(/^\s*(ok|!!|\$)\s+/, '').split(/(?<=[^A-Z0-9])\. (?=[A-Z])/)[0].replace(/\.$/, '');
  return first.replace(/^[A-Z][A-Z' ]+(?=[:,]| [a-z0-9])/, caps => caps[0] + caps.slice(1).toLowerCase()).replace(/\b(a|b) is\b/, m => m[0].toUpperCase() + m.slice(1))
    .replace(/\b(OF|ANSWERS|STRENGTH|PROMPTS|ANSWERED)\b/g, m => m.toLowerCase());
}

export const RUNNING = ['starting', 'running', 'stopping'];
// A feature ends with 3 when the answer is the other one and 4 when it could not test. The job did its work all the same.
const answered = job => job.state === 'failed' && job.found?.length && (job.exit_code === 3 || job.exit_code === 4);
export const failed = job => ['failed', 'timeout', 'lost'].includes(job.state) && !answered(job);
export function stateWord(job) {
  if (job.stale) return 'was running when the queue stopped answering';
  if (answered(job)) return job.exit_code === 3 ? 'done' : 'no result';
  return { queued: 'waiting', starting: 'starting', running: 'running', stopping: 'stopping', succeeded: 'done', failed: 'failed',
    cancelled: 'cancelled', timeout: 'out of time', lost: 'lost' }[job.state] || job.state;
}
export const usesCard = job => job.gpu_share > 0 || job.gpu_gb > 0 || job.isolation === 'gpu' || job.isolation === 'host';
export const jobLink = (id, ...kids) => h('a', { href: `#/job/${encodeURIComponent(id)}` }, ...kids);

export async function get(path) {
  const reply = await fetch(path, { credentials: 'same-origin', signal: AbortSignal.timeout(10000) });
  if (!reply.ok) throw Object.assign(new Error(`${path}: ${reply.status}`), { status: reply.status });
  return reply.json();
}
