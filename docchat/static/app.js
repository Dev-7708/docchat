// DocChat interface. No framework: a few small functions around one state object.
// All text from documents and answers is added as text nodes, never as HTML.
'use strict';

const $ = id => document.getElementById(id);
const state = { docs: [], mode: 'free', scope: null, history: [], turns: 0, openSource: null };
const SAMPLE = 'leave_policy.pdf';
const SAMPLE_QUESTIONS = [
  'What is the notice period if I resign?',
  'How many days a week can I work from home?',
  'When do I need a medical certificate for sick leave?',
];

// ---------- Small helpers ----------
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', `#i-${name}`);
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  svg.append(use);
  return svg;
}

async function api(url, options) {
  let res;
  try { res = await fetch(url, options); }
  catch { throw new Error('Could not reach the DocChat server. Is it still running?'); }
  if (res.ok) return res;
  const data = await res.json().catch(() => ({}));
  throw new Error(typeof data.detail === 'string' ? data.detail : 'Something went wrong. Please try again.');
}

function toast(message, kind = 'ok') {
  const node = el('div', `toast ${kind}`);
  if (kind === 'error') node.setAttribute('role', 'alert');
  node.append(icon(kind === 'error' ? 'alert' : 'check'), el('span', '', message));
  $('toasts').append(node);
  setTimeout(() => { node.classList.add('leaving'); setTimeout(() => node.remove(), 300); }, kind === 'error' ? 6000 : 3500);
}

const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const squash = text => text.replace(/\s+/g, ' ').trim();

// ---------- Theme ----------
function currentTheme() {
  return document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
}

function paintThemeButton() {
  const next = currentTheme() === 'dark' ? 'light' : 'dark';
  $('theme').setAttribute('aria-label', `Switch to ${next} theme`);
  $('theme').replaceChildren(icon(next === 'dark' ? 'moon' : 'sun'));
}

$('theme').addEventListener('click', () => {
  const next = currentTheme() === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem('docchat-theme', next); } catch {}
  paintThemeButton();
});

// ---------- Documents ----------
async function refresh() {
  const [docs, status] = await Promise.all([api('/documents'), api('/status')].map(p => p.then(r => r.json())));
  state.docs = docs;
  state.mode = status.mode;
  if (state.scope && !docs.some(d => d.file === state.scope)) state.scope = null;

  $('mode').hidden = false;
  $('mode-label').textContent = status.mode === 'free' ? 'Free mode' : 'Claude answers';
  for (const item of document.querySelectorAll('.modes > div')) item.classList.toggle('active', item.dataset.mode === status.mode);

  const hasSample = docs.some(d => d.file === SAMPLE);
  $('try-sample').hidden = !status.sample || hasSample;
  $('welcome-actions').hidden = docs.length > 0;
  $('welcome-text').textContent = docs.length
    ? `${plural(docs.length, 'document')} ready. Ask a question below, or add more on the left.`
    : 'DocChat finds the passages that answer your question and shows you exactly where each one came from.';
  $('suggest').hidden = !hasSample;
  renderDocs();
  renderScope();
}

function renderDocs(pending = []) {
  $('doc-count').textContent = state.docs.length || '';
  $('scope-hint').hidden = state.docs.length < 2;
  const rows = state.docs.map(doc => {
    const row = el('li', 'doc');
    const selected = state.scope === doc.file;
    row.dataset.selected = selected;
    const pick = el('button', 'doc-pick');
    pick.type = 'button';
    pick.setAttribute('aria-pressed', selected);
    pick.setAttribute('aria-label', selected ? `Stop searching only ${doc.file}` : `Search only ${doc.file}`);
    pick.addEventListener('click', () => { state.scope = selected ? null : doc.file; renderDocs(); renderScope(); });
    const text = el('span', 'doc-text');
    const name = el('span', 'doc-name', doc.file);
    name.title = doc.file;
    const kind = doc.file.includes('.') ? doc.file.split('.').pop().toUpperCase() : 'FILE';
    text.append(name, el('span', 'doc-meta', `${kind} · ${plural(doc.chunks, 'passage')}`));
    const remove = el('button', 'icon-btn');
    remove.type = 'button';
    remove.setAttribute('aria-label', `Remove ${doc.file}`);
    remove.append(icon('trash'));
    remove.addEventListener('click', () => confirmRemove(doc));
    const glyph = icon('file');
    glyph.classList.add('doc-icon');
    row.append(pick, glyph, text, remove);
    return row;
  });
  for (const name of pending) {
    const row = el('li', 'doc pending');
    const text = el('span', 'doc-text');
    text.append(el('span', 'doc-name', name), el('span', 'doc-meta', 'Reading and indexing…'));
    row.append(el('span', 'spinner'), text);
    rows.push(row);
  }
  if (!rows.length) rows.push(el('li', 'docs-empty', 'No documents yet. Add one to start asking questions.'));
  $('docs').replaceChildren(...rows);
}

function renderScope() {
  $('scope-chip').hidden = !state.scope;
  $('scope-name').textContent = state.scope ? `Only ${state.scope}` : '';
  $('scope-chip').setAttribute('aria-label', state.scope ? `Searching only ${state.scope}. Search all documents instead` : '');
}
$('scope-chip').addEventListener('click', () => { state.scope = null; renderDocs(); renderScope(); $('q').focus(); });

async function upload(files) {
  const queue = files.map(f => f.name);
  for (const file of files) {
    renderDocs(queue);
    const form = new FormData();
    form.append('file', file);
    try {
      const data = await (await api('/documents', { method: 'POST', body: form })).json();
      toast(`${data.file} is ready (${plural(data.chunks_added, 'passage')}).`);
    } catch (error) { toast(`${file.name}: ${error.message}`, 'error'); }
    queue.shift();
    await refresh().catch(() => {});
  }
  renderDocs();
  $('file').value = '';
}

function confirmRemove(doc) {
  $('confirm-title').textContent = `Remove ${doc.file}?`;
  $('confirm-text').textContent = `Its ${plural(doc.chunks, 'passage')} will be deleted from the index. The original file on your computer is not touched.`;
  $('confirm').returnValue = 'cancel';
  $('confirm').onclose = async () => {
    if ($('confirm').returnValue !== 'ok') return;
    try {
      await api(`/documents/${encodeURIComponent(doc.file)}`, { method: 'DELETE' });
      toast(`${doc.file} was removed.`);
      await refresh();
    } catch (error) { toast(error.message, 'error'); }
  };
  $('confirm').showModal();
}

$('file').addEventListener('change', () => upload([...$('file').files]));
$('try-sample').addEventListener('click', async () => {
  $('try-sample').disabled = true;
  renderDocs([SAMPLE]);
  try {
    await api('/documents/sample', { method: 'POST' });
    toast('The sample handbook is ready.');
  } catch (error) { toast(error.message, 'error'); }
  $('try-sample').disabled = false;
  await refresh().catch(() => {});
});

let dragDepth = 0;
$('library').addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; $('library').classList.add('dragging'); });
$('library').addEventListener('dragover', e => e.preventDefault());
$('library').addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('library').classList.remove('dragging'); } });
$('library').addEventListener('drop', e => {
  e.preventDefault();
  dragDepth = 0;
  $('library').classList.remove('dragging');
  upload([...e.dataTransfer.files]);
});

// Narrow screens: the documents panel is a drawer.
function setDrawer(open) {
  $('library').classList.toggle('open', open);
  $('scrim').hidden = !open;
  if (open) $('close-docs').focus();
}
$('open-docs').addEventListener('click', () => setDrawer(true));
$('close-docs').addEventListener('click', () => { setDrawer(false); $('open-docs').focus(); });
$('scrim').addEventListener('click', () => setDrawer(false));

// ---------- Source reader ----------
// In free mode the answer is made of exact quotes, so the reader can highlight them in the passage.
function quotesBySource(answer) {
  const found = {};
  for (const match of answer.matchAll(/\u201c([^\u201d]+)\u201d\s*\[(\d+)\]/g)) (found[match[2]] ||= []).push(squash(match[1]));
  return found;
}

function openReader(source, quotes, trigger) {
  closeReader(false);
  state.openSource = trigger;
  trigger.setAttribute('aria-expanded', 'true');
  $('reader-kicker').textContent = `Source ${source.n}`;
  $('reader-title').textContent = source.label;

  const text = squash(source.text), parts = [];
  let cursor = 0;
  const hits = quotes.map(q => [text.indexOf(q), q.length]).filter(([at]) => at >= 0).sort((a, b) => a[0] - b[0]);
  for (const [at, length] of hits) {
    if (at < cursor) continue;
    parts.push(text.slice(cursor, at), el('mark', '', text.slice(at, at + length)));
    cursor = at + length;
  }
  parts.push(text.slice(cursor));
  $('reader-text').replaceChildren(...parts);
  $('reader-note').textContent = hits.length
    ? 'The highlighted words are quoted in the answer.'
    : 'This passage was given to the model as evidence for the answer.';
  $('reader').hidden = false;
  $('close-reader').focus();
  $('reader-text').querySelector('mark')?.scrollIntoView({ block: 'center' });
}

function closeReader(returnFocus = true) {
  $('reader').hidden = true;
  if (state.openSource) {
    state.openSource.setAttribute('aria-expanded', 'false');
    if (returnFocus && state.openSource.isConnected) state.openSource.focus();
    state.openSource = null;
  }
}
$('close-reader').addEventListener('click', () => closeReader());
document.addEventListener('keydown', e => {
  if (e.key !== 'Escape' || document.querySelector('dialog[open]')) return;
  if (!$('reader').hidden) closeReader();
  else if ($('library').classList.contains('open')) setDrawer(false);
});

// ---------- Conversation ----------
function renderAnswer(node, text, sources, quotes) {
  const byNumber = new Map(sources.map(s => [s.n, s]));
  node.replaceChildren(...text.split(/(\[\d+\])/).map(part => {
    const n = Number((part.match(/^\[(\d+)\]$/) || [])[1]);
    const source = byNumber.get(n);
    if (!source) return part;
    const button = el('button', 'cite', String(n));
    button.type = 'button';
    button.setAttribute('aria-label', `Open source ${n}: ${source.label}`);
    button.setAttribute('aria-expanded', 'false');
    button.addEventListener('click', () => openReader(source, quotes[n] || [], button));
    return button;
  }));
}

function renderSources(sources, quotes) {
  const row = el('div', 'sources');
  row.setAttribute('aria-label', 'Sources');
  row.append(...sources.map(source => {
    const button = el('button', 'source');
    button.type = 'button';
    button.setAttribute('aria-expanded', 'false');
    button.setAttribute('aria-label', `Open source ${source.n}: ${source.label}`);
    button.append(el('b', '', String(source.n)), el('span', '', source.label));
    button.addEventListener('click', () => openReader(source, quotes[source.n] || [], button));
    return button;
  }));
  return row;
}

function scrollToEnd() { $('thread').scrollTop = $('thread').scrollHeight; }

async function ask(question) {
  const turn = el('article', 'turn');
  const answer = el('div', 'answer');
  const skeleton = el('div', 'skeleton');
  skeleton.setAttribute('aria-label', 'Searching your documents');
  skeleton.append(el('i'), el('i'), el('i'));
  turn.append(el('h2', 'asked', question));
  if (state.scope) turn.append(el('p', 'scope-note', `Searched only ${state.scope}`));
  turn.append(skeleton);
  $('welcome').hidden = true;
  $('turns').append(turn);
  $('send').disabled = true;
  scrollToEnd();

  let sources = [], started = false;
  const begin = () => { if (!started) { started = true; skeleton.replaceWith(answer); } };
  try {
    const res = await api('/ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, history: state.history.slice(-5), file: state.scope }),
    });
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines.filter(l => l.trim())) {
        const event = JSON.parse(line);
        if (event.type === 'error') throw new Error(event.detail);
        if (event.type === 'sources') sources = event.sources;
        if (event.type === 'text') { begin(); answer.append(event.text); }
        if (event.type === 'done') {
          begin();
          const quotes = event.mode === 'free' ? quotesBySource(event.answer) : {};
          renderAnswer(answer, event.answer, sources, quotes);
          if (event.mode === 'free' && sources.length) answer.before(el('p', 'eyebrow kicker', 'Quoted from your documents'));
          if (event.invalid_citations.length) turn.append(el('p', 'warning', `This answer cites sources that were not provided: ${event.invalid_citations.join(', ')}. Treat it with care.`));
          if (sources.length) turn.append(renderSources(sources, quotes));
          state.history.push({ question, answer: event.answer });
        }
        scrollToEnd();
      }
    }
  } catch (error) {
    begin();
    answer.className = 'answer failed';
    answer.setAttribute('role', 'alert');
    answer.replaceChildren(icon('alert'), el('span', '', error.message));
  }
  $('send').disabled = false;
  scrollToEnd();
}

function autosize() {
  $('q').style.height = 'auto';
  $('q').style.height = `${Math.min($('q').scrollHeight, 160)}px`;
}

$('ask').addEventListener('submit', event => {
  event.preventDefault();
  const question = $('q').value.trim();
  if (!question || $('send').disabled) return;
  if (!state.docs.length) { toast('Add a document first, then ask your question.', 'error'); return; }
  $('q').value = '';
  autosize();
  ask(question).then(() => $('q').focus());
});
$('q').addEventListener('input', autosize);
$('q').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); $('ask').requestSubmit(); }
});

$('suggestions').append(...SAMPLE_QUESTIONS.map(question => {
  const button = el('button', 'suggestion', question);
  button.type = 'button';
  button.addEventListener('click', () => { if (!$('send').disabled) ask(question); });
  return button;
}));

$('new-chat').addEventListener('click', () => {
  state.history = [];
  closeReader(false);
  for (const turn of document.querySelectorAll('.turn')) turn.remove();
  $('welcome').hidden = false;
  $('q').focus();
});
$('mode').addEventListener('click', () => $('about').showModal());

paintThemeButton();
refresh().catch(error => toast(error.message, 'error'));
