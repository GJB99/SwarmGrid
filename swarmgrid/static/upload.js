import { $, $$, api, btn, esc, localInput, modal, notify, icon } from './ui.js'

const jobKey = 'sg-import'
let tracking = null

function progressView() {
  return modal(
    'Analyzing locally',
    '<p id="phase">Preparing video…</p><progress id="job" max="100"></progress><p class="muted">You can close this window while the local server processes the recording.</p>',
  )
}
async function watch(id, done) {
  if (tracking === id) return
  tracking = id
  try {
    while (true) {
      const status = await api('imports/' + id)
      if (status.state === 'failed') throw new Error(status.message)
      if (status.state === 'complete') {
        if ($('#job')) $('#modal').close()
        sessionStorage.removeItem(jobKey)
        if ($('#review-form')?.dataset.dirty || $('#modal').open) {
          notify('Import complete. Refresh Recordings to view it.')
        } else {
          await done(status.recording)
          notify('Recording analyzed and saved.')
        }
        return
      }
      if ($('#job')) {
        $('#phase').textContent = status.message + ' · ' + status.percent + '%'
        $('#job').value = status.percent
      }
      await new Promise((resolve) => setTimeout(resolve, 800))
    }
  } catch (e) {
    sessionStorage.removeItem(jobKey)
    if ($('#job')) {
      $('#phase').textContent = e.message
      $('#job').remove()
      $('#modal h2').textContent = 'Import unavailable'
    } else notify(e.message)
  } finally {
    tracking = null
  }
}

export function resumeImport(done) {
  const id = sessionStorage.getItem(jobKey)
  if (id) {
    notify('Checking local import…')
    watch(id, done)
  }
}
export function newImport(done, ready) {
  if (tracking) {
    progressView()
    return
  }
  if (!ready) {
    modal(
      'Detector unavailable',
      '<p>Install the vision dependencies and the two-class warehouse weights before importing video. The local setup instructions are in the project README.</p>',
    )
    return
  }
  const d = modal(
    'Import footage',
    `
    <form id="upload" class="stack">
      <p>Use up to six views of one fixed crossing. Align their start times and lengths before import. Processing stays on this computer.</p>
      <div class="pair">
        <label class="field">Site<input type="text" name="site" required maxlength="80" placeholder="Warehouse 1"></label>
        <label class="field">Crossing<input type="text" name="zone" required maxlength="80" placeholder="Aisle 3"></label>
      </div>
      <label class="field">Recording start · local time<input type="datetime-local" step="1" name="start" value="${localInput()}" required></label>
      <label class="field">Video files · 1 GB combined maximum<input id="files" type="file" multiple required accept="video/*"></label>
      <div id="views"></div>
      <p id="invalid" role="alert" hidden></p>
      <button class="bright save" type="submit">${icon('plus')} Analyze footage</button>
    </form>`,
    true,
  )
  let views = []
  const invalid = $('#invalid')
  function error(s) {
    invalid.textContent = s
    invalid.hidden = !s
  }
  function clear() {
    views.forEach((v) => URL.revokeObjectURL(v.url))
    views = []
  }
  const close = d.onclose
  d.onclose = () => {
    clear()
    close()
  }
  $('#files').onchange = (e) => {
    error('')
    clear()
    const list = Array.from(e.target.files)
    const holder = $('#views')
    holder.replaceChildren()
    if (list.length > 6 || list.reduce((s, x) => s + x.size, 0) > 1024 ** 3 - 65536)
      return error('Use at most six videos under 1 GB combined.')
    if (list.length)
      holder.innerHTML =
        '<p>Outline the shared crossing on each image. Click corners in order to draw a new polygon, or keep the default area.</p>'
    list.forEach((file, i) => {
      const view = { file, url: URL.createObjectURL(file), zone: null }
      views.push(view)
      const card = document.createElement('div')
      card.className = 'zone-edit'
      card.innerHTML = `<div class="row"><input required aria-label="Camera ${i + 1} name" value="Camera ${i + 1}" maxlength="80"><button class="secondary" type="button">Reset area</button></div>
        <small>${esc(file.name)}</small><div class="draw"><video muted playsinline src="${view.url}"></video>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Crossing outline"></svg></div><small class="hint"></small>`
      holder.append(card)
      const video = $('video', card),
        svg = $('svg', card),
        hint = $('.hint', card)
      view.name = $('input', card)
      video.onloadedmetadata = () => {
        video.currentTime = Math.min(1, video.duration / 3)
      }
      video.onerror = () => {
        hint.textContent =
          'Preview unavailable for this codec. Use the default area or convert to H.264.'
      }
      function paint() {
        const p = view.zone ?? [
          [0.15, 0.32],
          [0.85, 0.32],
          [0.95, 0.9],
          [0.05, 0.9],
        ]
        svg.innerHTML =
          `<polygon points="${p.map((x) => x.join(',')).join(' ')}"/>` +
          p.map(([x, y]) => `<circle cx="${x}" cy="${y}" r=".95"/>`).join('')
        hint.textContent =
          p.length < 3
            ? 'Choose at least three corners.'
            : view.zone
              ? p.length + ' corners'
              : 'Default area'
      }
      svg.onclick = (ev) => {
        const r = svg.getBoundingClientRect()
        view.zone ??= []
        view.zone.push([(ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height])
        paint()
      }
      $('button', card).onclick = () => {
        view.zone = null
        paint()
      }
      paint()
    })
  }
  $('#upload').onsubmit = async (e) => {
    e.preventDefault()
    if (!views.length) return error('Select the video files first.')
    if (views.some((v) => v.zone && v.zone.length < 3))
      return error('Choose at least three corners for each zone.')
    const elements = e.target.elements
    const files = new FormData()
    for (const v of views) files.append('video', v.file)
    files.append(
      'settings',
      JSON.stringify({
        start: new Date(elements.start.value).toISOString(),
        site: elements.site.value,
        zone: elements.zone.value,
        views: views.map((v) => ({ name: v.name.value, region: v.zone ? { zone: v.zone } : {} })),
      }),
    )
    const submit = $('button[type=submit]', d)
    submit.disabled = true
    submit.textContent = 'Copying to local storage…'
    try {
      const { id } = await api('imports', {
        method: 'POST',
        body: files,
        headers: { 'X-SwarmGrid': 'import' },
      })
      sessionStorage.setItem(jobKey, id)
      if (submit.isConnected) {
        clear()
        $('.dialog-content', d).innerHTML =
          '<p id="phase">Preparing video…</p><progress id="job" max="100"></progress><p class="muted">You can close this window during import.</p>'
        $('h2', d).textContent = 'Analyzing locally'
      }
      watch(id, done)
    } catch (err) {
      error(err.message)
      submit.disabled = false
      submit.textContent = 'Analyze footage'
    }
  }
}
