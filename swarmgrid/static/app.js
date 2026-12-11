import {
  $,
  $$,
  api,
  btn,
  esc,
  icon,
  media,
  fmt,
  when,
  notify,
  post,
  modal,
  status,
  percent,
  localInput,
} from './ui.js'
import { mountPlayer } from './player.js'
import { newImport, resumeImport } from './upload.js'

const app = $('#app'),
  source = $('#source')
const state = {
  tab: 'review',
  filter: 'pending',
  focus: null,
  recording: null,
  records: [],
  events: [],
  data: null,
  health: {},
}
let player = null
const drafts = new Map()
const recFor = (id) => state.records.find((r) => r.id === id)
const eventsFor = (id) => state.events.filter((e) => e.recording === id)
const tag = (decision) => `<span class="tag ${decision}">${esc(status[decision])}</span>`
const choices = { conflict: 'warning', ordinary: 'check', uncertain: 'question' }
const titles = { review: 'Review', recordings: 'Recordings', insights: 'Insights' }
const modes = { synthetic: 'Synthetic replay', replay: 'Imported video', capture: 'Camera capture' }
const exportLink = () =>
  `<a class="secondary" href="/api/export.csv?source=${source.value}">${icon('download')} Export CSV</a>`
const poster = (r, t) =>
  `<div class="thumb">${Object.values(r.cameras)[0]?.available ? `<video muted playsinline preload="metadata" src="${media(r)}#t=${t}"></video>` : icon('camera')}</div>`
const countFilter = (f) =>
  state.events.filter((e) => f === 'all' || (f === 'pending') === (e.decision === 'pending'))
const hasSource = (src) => state.data.recordings.some((r) => r.source === src)
function selectSource() {
  state.records = state.data.recordings.filter((r) => r.source === source.value)
  const current = new Set(state.records.filter((r) => !r.superseded).map((r) => r.id))
  state.events = state.data.events
    .filter((e) => current.has(e.recording))
    .sort((a, b) => b.priority - a.priority)
  if (!state.events.length || !countFilter('pending').length) state.filter = 'all'
}
async function load() {
  const [data, health] = await Promise.all([api('catalog'), api('health')])
  state.data = data
  state.health = health
}
function openTab(tab, id = null) {
  state.tab = tab
  state.recording = tab === 'recordings' ? id : null
  if (tab === 'review' && id) {
    state.focus = id
    if (!countFilter(state.filter).some((e) => e.id === id)) state.filter = 'all'
  }
  render()
}
function render() {
  player?.destroy()
  player = null
  document.title = titles[state.tab] + ' · SwarmGrid'
  $$('[data-tab]').forEach((el) =>
    el.setAttribute('aria-current', el.dataset.tab === state.tab ? 'page' : 'false'),
  )
  if (state.tab === 'review') review()
  if (state.tab === 'recordings') recordings()
  if (state.tab === 'insights') insights()
  app.scrollTop = 0
}
function empty(title, copy, action, callback) {
  const el = document.createElement('div')
  el.className = 'empty'
  el.innerHTML =
    icon('layers') + `<h2>${title}</h2><p>${copy}</p><button class="secondary">${action}</button>`
  $('button', el).onclick = callback
  return el
}
function review() {
  const list = countFilter(state.filter)
  const item = list.find((e) => e.id === state.focus) || list[0]
  state.focus = item?.id
  const pending = countFilter('pending').length
  app.innerHTML = `<div class="workspace">
    <aside class="queue">
    <div class="queue-intro">
        <div class="row"><h2>Review queue</h2><span class="count">${state.events.length}</span><span class="grow"></span>${btn('sync', 'Refresh recordings', 'refresh')}</div>
        <div class="filters">${[
          ['pending', 'Pending'],
          ['done', 'Reviewed'],
          ['all', 'All'],
        ]
          .map(
            ([k, v]) =>
              `<button data-filter="${k}" aria-pressed="${k === state.filter}">${v}</button>`,
          )
          .join('')}</div>
      </div>
      <div class="queue-items">${list
        .map((e) => {
          const r = recFor(e.recording)
          return `<button class="entry" aria-current="${e === item}" data-id="${e.id}">${poster(r, e.peak)}<div class="entry-name"><strong>${esc(r.zone)}</strong>
          <div class="sub">${fmt(e.peak)} · ${Object.keys(r.cameras).length} cam${Object.keys(r.cameras).length === 1 ? '' : 's'}</div></div>
          <span class="dot ${e.decision}" title="${status[e.decision]}"></span></button>`
        })
        .join('')}</div>
      <div class="completion">
        <div class="row"><span>Reviewed</span><b>${state.events.length - pending} / ${state.events.length}</b></div>
        <progress value="${state.events.length - pending}" max="${state.events.length || 1}"></progress>
      </div>
    </aside>
    <article class="workspace-content"></article>
  </div>`
  $('#refresh').onclick = refresh
  $$('[data-filter]').forEach(
    (b) =>
      (b.onclick = () => {
        state.filter = b.dataset.filter
        render()
      }),
  )
  $$('.entry').forEach((b) => (b.onclick = () => openTab('review', b.dataset.id)))
  const selected = $('.entry[aria-current=true]')
  if (selected) {
    const box = $('.queue-items')
    box.scrollTop = selected.offsetTop - box.clientHeight / 2
    box.scrollLeft = selected.offsetLeft - box.clientWidth / 3
  }
  const area = $('.workspace-content')
  if (!item) {
    if (state.events.length)
      area.append(
        empty(
          state.filter === 'pending' ? 'Queue complete' : 'No reviews yet',
          state.filter === 'pending'
            ? 'Every candidate has a decision.'
            : 'Completed reviews will appear here.',
          'See all events',
          () => {
            state.filter = 'all'
            render()
          },
        ),
      )
    else if (state.records.length)
      area.append(
        empty(
          'No crossing candidates',
          'Inspect the recordings to check for missed encounters.',
          'Open recordings',
          () => openTab('recordings'),
        ),
      )
    else
      area.append(
        empty(
          'No recordings in this source',
          'Import a synchronized video or choose the synthetic demo.',
          'Import video',
          launchImport,
        ),
      )
    return
  }
  const rec = recFor(item.recording),
    i = list.indexOf(item)
  const cameras = Object.keys(rec.cameras)
  area.innerHTML = `<div class="review-top">
    <div><div class="eyebrow">${esc(rec.site)} <span>/</span> ${modes[rec.source]}</div>
      <div class="row title"><h1>${esc(rec.zone)}</h1>${tag(item.decision)}</div></div>
    <div class="row sequence"><span class="muted">${i + 1} of ${list.length}</span>
      ${btn('left', 'Previous event', 'prev')}${btn('right', 'Next event', 'next')}</div>
    </div>
    <div class="inspection">
      <div id="viewer"></div>
      <aside class="decision">
        <div class="reason">
          <div class="row"><h3>Crossing event</h3>${btn('history', 'Review history', 'history')}</div>
          <p>${esc(item.reason)}</p>
          <dl><dt>Event window</dt><dd>${fmt(item.start)} – ${fmt(item.end)}</dd>
          <dt>Flagged by</dt><dd>${Object.keys(item.views).length} of ${cameras.length} cameras</dd>
          ${rec.started ? `<dt>Recorded</dt><dd>${when(rec.started)}</dd>` : ''}</dl>
        </div>
        <form id="review-form">
          <h3>Review decision</h3>
          <div class="decisions">${Object.keys(choices)
            .map(
              (k, i) => `
            <label class="decision-choice ${k}"><input type="radio" name="decision" value="${k}" ${item.decision === k ? 'checked' : ''}>
              ${icon(choices[k])}<span>${status[k]}</span><kbd>${i + 1}</kbd></label>`,
            )
            .join('')}</div>
          <label class="field">Notes <span class="muted">Optional</span>
            <textarea name="note" rows="3" placeholder="Add context for this review…" maxlength="1200">${esc(item.note)}</textarea>
          </label>
          <button class="bright save" type="submit" ${item.decision === 'pending' ? 'disabled' : ''}>${item.decision === 'pending' && pending > 1 ? 'Save & next' : 'Save review'} ${icon('arrow')}</button>
          ${item.decision === 'pending' ? '' : '<button class="reopen" type="button">Return to queue</button>'}
        </form>
        <div class="observation">${icon('eye')}Observation only · Local storage</div>
      </aside>
    </div>`
  $('#prev').disabled = i === 0
  $('#next').disabled = i === list.length - 1
  $('#prev').onclick = () => openTab('review', list[i - 1].id)
  $('#next').onclick = () => openTab('review', list[i + 1].id)
  attachPlayer(rec, item)
  $('#history').onclick = async () => {
    player?.pause()
    const history = await api('events/' + item.id + '/history')
    modal(
      'Review history',
      history.length
        ? history
            .map(
              (h) =>
                `<section class="history">${tag(h.decision)} <small>${when(h.updated)}</small><p>${esc(h.note) || 'No note'}</p></section>`,
            )
            .join('')
        : '<p>No decisions saved for this event yet.</p>',
    )
  }
  const form = $('#review-form')
  const draft = drafts.get(item.id)
  if (draft?.revision === item.revision) {
    form.elements.note.value = draft.note
    form.elements.decision.value = draft.decision
    form.dataset.dirty = 'yes'
    $('.save').disabled = !draft.decision
  }
  form.oninput = () => {
    form.dataset.dirty = 'yes'
    drafts.set(item.id, {
      revision: item.revision,
      note: form.elements.note.value,
      decision: form.elements.decision.value,
    })
    $('.save').disabled = !form.elements.decision.value
  }
  form.onsubmit = (e) => {
    e.preventDefault()
    submit(form.elements.decision.value)
  }
  if ($('.reopen')) $('.reopen').onclick = () => submit('pending')
  async function submit(decision) {
    const save = $('.save')
    save.disabled = true
    const old = item.decision
    const next = list
      .slice(i + 1)
      .concat(list.slice(0, i))
      .find((e) => e.decision === 'pending')
    try {
      await post('events/' + item.id + '/review', {
        decision,
        note: form.elements.note.value,
        revision: item.revision,
      })
      drafts.delete(item.id)
      await load()
      if (!form.isConnected) return
      selectSource()
      if (decision === 'pending') {
        state.filter = 'pending'
        state.focus = item.id
      } else if (old === 'pending') {
        state.focus = next?.id ?? item.id
        if (!next) state.filter = 'done'
      }
      render()
      notify(
        decision === 'pending'
          ? 'Returned to queue'
          : next || old !== 'pending'
            ? 'Review saved'
            : 'All candidates reviewed',
      )
    } catch (e) {
      save.disabled = false
      notify(e.message)
    }
  }
}
function attachPlayer(rec, item) {
  player = mountPlayer($('#viewer'), rec, item)
  $('#evidence').onclick = () => {
    player.pause()
    modal(
      'Detection evidence',
      `<p><b>${esc(rec.model)}</b> · ${rec.hz} samples/s</p>
      <p>${rec.source === 'synthetic' ? 'Recorded local detections on NVIDIA simulated footage. Reference adds white dashed simulator boxes for comparison.' : 'Locally processed video. No cloud inference.'}</p>
      <p>Blue tracks show people, amber tracks show forklifts. Dashed colored boxes are unconfirmed. The crossing uses the bottom midpoint of a confirmed detection. The highlighted window is a candidate for human review.</p>
      <p>The queue prioritizes longer shared occupancy, then shorter gaps between visits. Box percentages are detection scores. They do not estimate collision risk.</p>
      <div class="evidence-list">${Object.entries(rec.cameras)
        .map(
          ([
            k,
            c,
          ]) => `<div><b>${esc(k)}</b><span>${c.available ? percent(c.coverage) + ' samples available' : 'Unavailable'}</span>
      <small>${item?.views[k] ? 'Flagged at ' + fmt(item.views[k].peak) : 'No independent flag'} · ${c.predict_ms.p50} ms median prediction</small></div>`,
        )
        .join('')}</div>
      <p class="muted">Model SHA-256</p><code>${esc(rec.model_hash)}</code>
      <p><a href="/api/recordings/${rec.id}?raw=1" download="evidence-${rec.id}.json">${icon('download')} Save detection and tracking data</a></p>`,
    )
  }
}

function recordings() {
  const rec = recFor(state.recording)
  if (rec) {
    app.innerHTML = `<div class="page"><button id="return" class="plain">${icon('left')} Recordings</button>
      <div class="page-top"><div><h1>${esc(rec.zone)}</h1><p>${esc(rec.site)} · ${when(rec.started)}</p></div></div>
      <div class="inspection"><div id="viewer"></div><aside class="decision"><div class="reason"><h3>Recording details</h3>
      <dl><dt>Estimated passes</dt><dd>${rec.passes}</dd><dt>Coverage</dt><dd>${percent(rec.coverage)}</dd>
      <dt>Candidates</dt><dd>${rec.candidates}</dd></dl>
      ${rec.missing_cameras.length ? '<p>Missing cameras · ' + rec.missing_cameras.map(esc).join(', ') + '</p>' : ''}
      </div><div class="related">${
        rec.superseded
          ? '<p>This earlier analysis was replaced in the queue and totals.</p>'
          : eventsFor(rec.id)
              .map(
                (e, i) =>
                  `<button data-review="${e.id}">Event ${i + 1} · ${fmt(e.peak)} ${icon('right')}</button>`,
              )
              .join('') || '<p>No candidates flagged.</p>'
      }</div></aside></div></div>`
    $('#return').onclick = () => openTab('recordings')
    $$('[data-review]').forEach((b) => (b.onclick = () => openTab('review', b.dataset.review)))
    attachPlayer(rec, null)
    return
  }
  const capture = state.health.capture
  app.innerHTML = `<div class="page">
    <div class="page-top"><div><h1>Recordings</h1><p>Each recording groups synchronized angles from one crossing.</p></div>
    <button class="secondary" id="refresh">${icon('sync')} Refresh</button></div>
    <div class="device"><span>${icon('camera')} Camera capture · ${esc(capture.state)}</span>
      <span>Local detector · ${state.health.detector ? 'Installed' : 'Setup needed'}</span></div>
    ${source.value === 'capture' && capture.segments != null ? `<p>Segments · ${esc(capture.ingested)} imported · ${esc(capture.pending)} queued · ${esc(capture.failed)} failed · ${esc(capture.evicted)} evicted${capture.last_import_s != null ? ' · Last import ' + esc(capture.last_import_s) + ' s' : ''}</p>` : ''}
    ${
      source.value === 'capture'
        ? Object.entries(capture.cameras)
            .map(
              ([name, c]) =>
                `<p>${esc(name)} · ${esc(capture.state === 'stale' ? 'stale' : c.state)} · ${c.frames} frames · ${c.dropped} dropped · ${c.missing} missing</p>`,
            )
            .join('')
        : ''
    }
    <div class="recordings">${state.records
      .map(
        (r) => `<button data-recording="${r.id}" class="record-card">
        ${poster(r, eventsFor(r.id)[0]?.peak ?? 0.5)}
        <div class="rec-body"><div class="row"><h3>${esc(r.zone)}</h3><span class="mono">${fmt(r.duration)}</span></div>
        <p>${esc(r.site)} · ${when(r.started)}${r.superseded ? ' · Previous analysis' : ''}</p>
        <div class="row"><span>${icon('camera')} ${Object.keys(r.cameras).length} angles</span>
        <span>${Object.values(r.cameras).some((v) => !v.available) ? 'Media unavailable' : r.candidates + ' candidate' + (r.candidates === 1 ? '' : 's')}</span></div></div>
      </button>`,
      )
      .join('')}</div></div>`
  $('#refresh').onclick = refresh
  $$('[data-recording]').forEach(
    (b) => (b.onclick = () => openTab('recordings', b.dataset.recording)),
  )
  if (!state.records.length)
    $('.page').append(
      empty(
        'No recordings',
        'Choose another source or import a video for review.',
        'Import video',
        launchImport,
      ),
    )
}

function insights() {
  const data = state.data.reports[source.value],
    total = data.totals
  const cols = [
    ['Estimated truck passes', total.passes],
    ['Crossing candidates', total.total],
    ['Confirmed conflicts', total.conflict],
    ['Awaiting review', total.pending],
  ]
  const rate = (r) => (r.rate === null ? '—' : r.rate.toFixed(1))
  app.innerHTML = `<div class="page"><div class="page-top"><div><h1>Crossing insights</h1>
    <p>${source.value === 'synthetic' ? 'Synthetic scenes only. Counts do not measure site performance.' : 'Observations from ' + esc(modes[source.value].toLowerCase()) + '.'}</p></div>${exportLink()}</div>
    <div class="stats">${cols.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join('')}</div>
    <div class="box"><div class="row"><h2>Review by crossing</h2><span class="muted">${total.seconds} s recorded</span></div>
    <div class="table-scroll"><table><thead><tr><th>Crossing</th><th>Passes</th><th>Pending</th><th>Ordinary</th><th>Uncertain</th><th>Conflicts</th><th>Coverage</th><th>Per 1,000</th></tr></thead>
      <tbody>${data.zones
        .map(
          (z) => `<tr><td>${esc(z.zone)}<small>${esc(z.site)}</small></td>
       <td>${z.passes}</td><td>${z.pending}</td><td>${z.ordinary}</td><td>${z.uncertain}</td><td>${z.conflict}</td>
       <td>${percent(z.coverage)}</td><td>${rate(z)}</td></tr>`,
        )
        .join('')}</tbody></table></div>
      <p class="footnote">Coverage measures available camera samples. Conflict rates require at least 30 estimated passes, 90% coverage, complete decisions and non-demo footage. Tracking gaps can split a single pass.</p></div>
      ${
        source.value === 'synthetic'
          ? ''
          : `<div class="box"><div class="row"><h2>Site changes</h2><button class="secondary" id="mark" ${state.records.length ? '' : 'disabled'}>${icon('marker')} Mark change</button></div>
      <p>Compare the seven days before and after a change. Check traffic and coverage before interpreting counts.</p>
      ${data.comparisons
        .map(
          (
            m,
          ) => `<div class="change"><b>${esc(m.zone)} · ${esc(m.description)}</b><small>${when(m.when_iso)}</small>
        ${['before', 'after'].map((k) => `<p>${k === 'before' ? 'Before' : 'After'} · ${m[k].conflict} conflicts / ${m[k].passes} passes · ${percent(m[k].coverage)} coverage · ${rate(m[k])} per 1,000</p>`).join('')}</div>`,
        )
        .join('')}</div>`
      }</div>`
  if ($('#mark'))
    $('#mark').onclick = () => {
      const d = modal(
        'Mark a site change',
        `<form class="stack"><label class="field">Crossing<select name="key">${data.zones.map((z) => `<option value="${state.records.find((r) => r.zone === z.zone && r.site === z.site).id}">${esc(z.site)} / ${esc(z.zone)}</option>`).join('')}</select></label>
    <label class="field">Local time<input name="at" type="datetime-local" value="${localInput()}" required></label>
    <label class="field">Change<input name="description" required maxlength="80" placeholder="e.g. New walkway markings"></label><button class="bright">Save change</button></form>`,
      )
      $('form', d).onsubmit = async (e) => {
        e.preventDefault()
        const f = e.target.elements
        await post('changes', {
          recording: f.key.value,
          when: new Date(f.at.value).toISOString(),
          description: f.description.value,
        })
        d.close()
        await refresh()
      }
    }
}

async function refresh() {
  await load()
  selectSource()
  render()
}
async function imported(key) {
  source.value = 'replay'
  await load()
  state.filter = 'pending'
  selectSource()
  const e = eventsFor(key)[0]
  if (e) openTab('review', e.id)
  else openTab('recordings', key)
}
function launchImport() {
  player?.pause()
  newImport(imported, state.health.detector)
}
$$('[data-icon]').forEach((el) => (el.outerHTML = icon(el.dataset.icon)))
$$('[data-tab]').forEach((b) => (b.onclick = () => openTab(b.dataset.tab)))
source.onchange = () => {
  state.filter = 'pending'
  state.recording = null
  selectSource()
  render()
}
$('#import').onclick = launchImport
document.addEventListener('keydown', (e) => {
  if (
    e.ctrlKey ||
    e.altKey ||
    e.metaKey ||
    $('#modal').open ||
    e.target.matches('textarea,input,select,[contenteditable]')
  )
    return
  if (e.code === 'Space' && player && !e.target.matches('button,a')) {
    e.preventDefault()
    player.toggle()
  }
  if (state.tab === 'review' && player && ['1', '2', '3'].includes(e.key))
    $$('.decision-choice input')[+e.key - 1].click()
})
window.addEventListener('unhandledrejection', (e) =>
  notify(e.reason?.message || 'Could not complete the operation.'),
)
try {
  await load()
  source.value = hasSource('capture') ? 'capture' : hasSource('replay') ? 'replay' : 'synthetic'
  selectSource()
  render()
  resumeImport(imported)
} catch (e) {
  app.replaceChildren(
    empty('Workspace unavailable', esc(e.message), 'Retry', () => location.reload()),
  )
}
