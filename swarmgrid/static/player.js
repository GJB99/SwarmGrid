import { $, $$, api, btn, esc, icon, media, fmt, percent, notify } from './ui.js'

const colors = { person: '#76e4ff', forklift: '#ffba51' }
const option = (name, label, checked = true) =>
  `<label><input type="checkbox" ${checked ? 'checked' : ''} data-layer="${name}">${label}</label>`
function overlay(canvas, video, t, frames, camera, options, reference) {
  const idx = Math.min(
    frames.length - 1,
    Math.max(0, Math.floor(t / (frames[1]?.t || 0.1) + 0.0001)),
  )
  let i = idx
  while (i > 0 && frames[i].t > t) i--
  while (i < frames.length - 1 && frames[i + 1].t <= t) i++
  const frame = frames[i]
  const w = video.clientWidth,
    h = video.clientHeight
  const scale = Math.min(w / video.videoWidth, h / video.videoHeight)
  if (!w || !h || !isFinite(scale)) return
  const W = video.videoWidth * scale,
    H = video.videoHeight * scale
  const dpr = Math.min(2, devicePixelRatio)
  canvas.width = w * dpr
  canvas.height = h * dpr
  const c = canvas.getContext('2d')
  c.scale(dpr, dpr)
  c.translate((w - W) / 2, (h - H) / 2)
  function shape(pts, color) {
    c.beginPath()
    pts.forEach(([x, y]) => c.lineTo(x * W, y * H))
    c.closePath()
    c.setLineDash([5, 5])
    c.lineWidth = 1.25
    c.fillStyle = color + '12'
    c.strokeStyle = color + 'c9'
    c.stroke()
    c.fill()
    c.setLineDash([])
  }
  if (options.zone) {
    shape(camera.region.zone, '#c7ff75')
    camera.region.exclusions.forEach((poly) => shape(poly, '#ff6464'))
  }
  if (!frame?.available || t - frame.t > 0.45 || t > camera.duration + 0.1) return
  if (options.truth && reference?.[i]) {
    c.lineWidth = 1.8
    c.strokeStyle = '#ffffff'
    c.setLineDash([3, 4])
    for (const {
      box: [x, y, r, b],
    } of reference[i].detections)
      c.strokeRect(x * W, y * H, (r - x) * W, (b - y) * H)
    c.setLineDash([])
  }
  for (const track of frame.tracks) {
    if (!track.measured) continue
    const color = colors[track.kind]
    const [x, y, r, b] = track.box
    if (options.paths) {
      c.strokeStyle = color
      c.lineWidth = 2.25
      c.beginPath()
      for (let j = i; j >= 0 && frames[j].t >= t - 1.6; j--) {
        const prev = frames[j].tracks.find((p) => p.id === track.id && p.measured)
        if (!prev || (j < i && frames[j + 1].t - frames[j].t > 0.45)) break
        c.lineTo(((prev.box[0] + prev.box[2]) * W) / 2, prev.box[3] * H)
      }
      c.stroke()
      c.beginPath()
      c.arc(((x + r) * W) / 2, b * H, 3, 0, 2 * Math.PI)
      c.fillStyle = color
      c.fill()
    }
    if (!options.tracks) continue
    c.strokeStyle = color
    c.lineWidth = 1.75
    if (!track.confirmed) c.setLineDash([4, 4])
    c.strokeRect(x * W, y * H, (r - x) * W, (b - y) * H)
    c.setLineDash([])
    const name = track.kind === 'person' ? 'PERSON' : 'FORKLIFT'
    const text = name + '  ' + track.id + (W > 500 ? ' · ' + percent(track.score) : '')
    c.font = 'bold ' + (W < 440 ? 9 : 11) + 'px monospace'
    const tw = c.measureText(text).width + 12
    const lx = Math.min(W - tw, Math.max(0, x * W - 1))
    const ly = Math.max(y * H - 20, 0)
    c.fillStyle = color
    c.fillRect(lx, ly, tw, 20)
    c.fillStyle = '#101419'
    c.fillText(text, lx + 6, ly + 14)
  }
}

export function mountPlayer(host, rec, event) {
  const cameras = Object.entries(rec.cameras)
  const options = { tracks: true, paths: true, zone: true, truth: false }
  const first = cameras.findIndex(
    ([name, c]) => c.available && (!event || event.views[name]?.peak === event.peak),
  )
  let active =
    first < 0
      ? Math.max(
          0,
          cameras.findIndex(([, c]) => c.available),
        )
      : first
  let t = event?.peak ?? 0,
    rate = 1,
    details = null,
    loopId = 0,
    currentFrame = -1
  const span = rec.duration
  host.innerHTML = `
    <section class="player">
      <div class="stage">
        ${cameras.map(([name, c], i) => `<video class="master" ${active === i ? '' : 'hidden'} muted playsinline preload="auto" ${c.available ? 'src="' + media(rec, i) + '"' : ''}></video>`).join('')}
        <canvas aria-hidden="true"></canvas>
        <div class="unavailable" hidden></div>
      </div>
      <div class="controls">
        <div class="seek">
          ${event ? `<span title="Candidate interval" class="interval" style="left:${(100 * event.start) / span}%;width:${Math.max(0.5, (100 * (event.end - event.start)) / span)}%"></span>` : ''}
          <span class="played"></span>
          <input id="scrub" type="range" aria-label="Playback position in seconds" min="0" max="${span}" step=".01" value="${t}">
        </div>
        <div class="control-row">
          ${btn('play', 'Play or pause (Space)', 'play')}${btn('jump', 'Previous sample', 'back')}${btn('skip', 'Next sample', 'forward')}
          <span class="time"><strong id="now">${fmt(t)}</strong> / ${fmt(span)}</span>
          <span class="grow"></span>
          ${event ? '<button id="peak" title="Jump to closest observed sample">Event</button>' : ''}
          <button id="rate" title="Playback speed">1×</button>
          ${btn('expand', 'Toggle fullscreen', 'full')}
        </div>
      </div>
    </section>
    <div class="layer-row">
      ${option('tracks', 'Tracks')}${option('paths', 'Paths')}${option('zone', 'Zone')}${rec.source === 'synthetic' ? option('truth', 'Reference', false) : ''}
      <span class="grow"></span><button id="evidence">${icon('info')} Evidence</button>
    </div>
    <div class="angle-head"><h3>Camera angles</h3><span class="muted">${icon('sync')} Synchronized</span></div>
    <div class="angles">${cameras
      .map(
        (
          [name, c],
          i,
        ) => `<button class="angle" data-camera="${i}" aria-pressed="${i === active}" ${c.available ? '' : 'disabled'}>
      <div class="preview">${c.available ? `<video muted playsinline preload="metadata" src="${media(rec, i)}#t=${t}"></video>` : 'Unavailable'}</div>
      <span>${esc(name)}</span>${i === active ? '' : ''}</button>`,
      )
      .join('')}</div>
    <p class="footnote" id="observation"></p>`
  const player = $('.player', host),
    videos = $$('.master', host),
    buttons = $$('.angle', host)
  const $p = (selector) => $(selector, host)
  const stage = $p('.stage'),
    canvas = $p('canvas'),
    scrub = $p('#scrub'),
    mask = $p('.unavailable')
  const video = () => videos[active]
  let previousSync = 0
  function draw(force = false) {
    const v = video()
    const [name, camera] = cameras[active]
    const frames = details?.views[name].frames
    const frameNum = Math.floor(t * rec.hz + 0.0001)
    if (!force && currentFrame === frameNum) return
    currentFrame = frameNum
    $p('#now').textContent = fmt(t)
    scrub.value = t
    scrub.setAttribute('aria-valuetext', fmt(t))
    $p('.played').style.width = (t / span) * 100 + '%'
    let message = ''
    if (!camera.available || v.error) message = 'Recording unavailable'
    else if (t > camera.duration + 0.03) message = 'No footage at this time'
    else if (frames && frames.findLast((f) => f.t <= t + 1e-5)?.available === false)
      message = 'Camera gap · no observation'
    mask.hidden = !message
    mask.textContent = message
    if (!message && frames)
      overlay(canvas, v, t, frames, camera, options, details.references?.[name])
    else canvas.width = 0
    if (force || Math.abs(t - previousSync) > 0.4) {
      previousSync = t
      buttons.forEach((b) => {
        const preview = $('video', b)
        if (preview?.readyState >= 1 && Math.abs(preview.currentTime - t) > 0.04)
          preview.currentTime = t
      })
    }
  }
  function tick() {
    if (!host.isConnected) return
    const v = video()
    if (!v.paused && !v.seeking) {
      t = v.currentTime
      draw()
    }
    if (!v.paused) loopId = requestAnimationFrame(tick)
  }
  function seek(at) {
    t = Math.max(0, Math.min(span, at))
    if (video().readyState > 0) video().currentTime = t
    draw(true)
  }
  function toggle() {
    const v = video()
    if (!v.paused) {
      v.pause()
      return
    }
    if (!cameras[active][1].available || v.error)
      return notify('The selected recording is unavailable.')
    if (v.ended || t >= v.duration - 0.025) seek(0)
    v.play().catch(() => notify('Could not play this video. Check H.264 playback support.'))
  }
  videos.forEach((v, i) => {
    v.onloadedmetadata = () => {
      if (active === i) seek(t)
    }
    v.onseeked =
      v.onloadeddata =
      v.onerror =
        () => {
          if (active === i) draw(true)
        }
    v.onplay = () => {
      if (i !== active) {
        v.pause()
        return
      }
      $p('#play').innerHTML = icon('pause')
      cancelAnimationFrame(loopId)
      tick()
    }
    v.onpause = () => {
      if (i !== active) return
      $p('#play').innerHTML = icon('play')
      t = v.currentTime
      draw(true)
    }
  })
  function angle(index) {
    const playing = !video().paused
    video().pause()
    active = index
    videos.forEach((v, i) => (v.hidden = i !== index))
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(i === index)))
    video().playbackRate = rate
    const [name, camera] = cameras[active]
    const found = event?.views[name]
    $p('#observation').textContent = !camera.available
      ? 'This camera recording is unavailable.'
      : found
        ? found.shared_s > 0
          ? `${name} observed ${found.shared_s.toFixed(1)} s of shared occupancy.`
          : found.reason
        : event
          ? 'This angle did not independently flag the crossing.'
          : 'This recording is available for manual inspection.'
    seek(t)
    if (playing) toggle()
  }
  $p('#play').onclick = stage.onclick = toggle
  $p('#back').onclick = () => {
    video().pause()
    seek(t - 1 / rec.hz)
  }
  $p('#forward').onclick = () => {
    video().pause()
    seek(t + 1 / rec.hz)
  }
  if (event)
    $p('#peak').onclick = () => {
      video().pause()
      seek(event.peak)
    }
  $p('#rate').onclick = (e) => {
    rate = rate === 1 ? 2 : rate === 2 ? 0.25 : rate * 2
    video().playbackRate = rate
    e.currentTarget.textContent = rate + '×'
  }
  $p('#full').onclick = () =>
    document.fullscreenElement ? document.exitFullscreen() : player.requestFullscreen?.()
  scrub.oninput = () => seek(scrub.valueAsNumber)
  buttons.forEach((b, i) => (b.onclick = () => angle(i)))
  $$('[data-layer]', host).forEach(
    (el) =>
      (el.onchange = () => {
        options[el.dataset.layer] = el.checked
        draw(true)
      }),
  )
  angle(active)
  const resize = new ResizeObserver(() => draw(true))
  resize.observe(stage)
  api('recordings/' + rec.id)
    .then((data) => {
      if (host.isConnected) {
        details = data
        draw(true)
      }
    })
    .catch((e) => notify(e.message))
  return {
    toggle,
    seek,
    pause: () => video().pause(),
    destroy() {
      cancelAnimationFrame(loopId)
      resize.disconnect()
      $$('video', host).forEach((v) => {
        v.onpause = v.onloadeddata = v.onerror = v.onseeked = v.onloadedmetadata = null
        v.pause()
        v.removeAttribute('src')
        v.load()
      })
    },
  }
}
