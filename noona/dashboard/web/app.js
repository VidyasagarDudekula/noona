// Asks every 2 s, and only while the page is visible.
import { h, get, clock, setProjects } from './util.js';
import { NowView, JobView, FoundView, sentence } from './views.js';

const main = document.getElementById('main'), banner = document.getElementById('banner');
const app = { now: null, view: null };
let timer = null, waitFor = 2000, lastGood = null, signature = null, asking = false;

function route() {
  const [, kind, id] = location.hash.split('/');
  const name = kind === 'job' && id ? 'job' : kind === 'found' ? 'found' : 'now';
  if (!app.now) return;
  if (app.view) app.view.gone = true;
  app.view = name === 'job' ? new JobView(app, decodeURIComponent(id)) : name === 'found' ? new FoundView() : new NowView(app);
  main.replaceChildren(app.view.node);
  app.view.update(app.now);
  app.view.draw();
  document.querySelectorAll('nav a').forEach(a => a.toggleAttribute('aria-current', a.dataset.view === name));
  window.scrollTo(0, 0);
}

function show(now) {
  const first = !app.now;
  app.now = now;
  setProjects(now.projects);
  const host = now.host || {}, card = now.gpus?.[0];
  document.getElementById('where').textContent = [host.name, now.gpus?.length > 1 ? `${now.gpus.length} cards` : card?.name, host.container ? 'container' : null].filter(Boolean).join(' · ');
  document.title = `${sentence(now).title} · Noona`;
  document.getElementById('footer').textContent = `Noona ${now.version || ''}  ·  ${location.host}  ·  Read only. noona dashboard off takes this page down.`;
  const next = `${(now.jobs || []).map(j => j.id + j.state).join()} ${now.finished}`;
  if (first) route();
  else {
    app.view.update(now);
    if (signature !== null && next !== signature) app.view.changed();
  }
  signature = next;
}

async function tick() {
  clearTimeout(timer);
  if (document.hidden || asking) return;
  asking = true;
  try {
    const now = await get('api/now');
    const back = waitFor > 2000 || banner.hidden === false;
    waitFor = 2000;
    lastGood = Date.now() / 1000;
    banner.hidden = true;
    document.body.classList.remove('gone');
    show(now);
    if (back && app.view) app.view.changed();
  } catch (error) {
    waitFor = Math.min(15000, waitFor * 2);
    banner.hidden = false;
    banner.textContent = error.status === 403 ? 'This link no longer opens the dashboard. Run noona dashboard on the server to get the right one.'
      : lastGood ? `No answer since ${clock(lastGood, true)}. What you see is from then. Trying again.`
        : 'No answer from the dashboard. Trying again. If it was taken down, noona dashboard puts it up again.';
    document.body.classList.add('gone');
    if (!app.now) main.replaceChildren();
  } finally {
    asking = false;
    if (!document.hidden) timer = setTimeout(tick, waitFor);
  }
}

window.addEventListener('hashchange', route);
document.addEventListener('visibilitychange', () => { if (document.hidden) clearTimeout(timer); else tick(); });
tick();
