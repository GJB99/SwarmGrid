const paths = {
  plus: 'M12 5v14 M5 12h14',
  layers: 'M3 7l9-5 9 5-9 5z M3 12l9 5 9-5 M3 17l9 5 9-5',
  film: 'M3 4h18v16H3z M7 4v16 M17 4v16 M3 9h4 M3 15h4 M17 9h4 M17 15h4',
  chart: 'M4 4v16h17 M9 15v-4 M14 15V5 M19 15V8',
  left: 'M15 6l-6 6 6 6',
  right: 'M9 6l6 6-6 6',
  play: 'M6 4l13 8-13 8z',
  pause: 'M7 5v14 M17 5v14',
  jump: 'M4 5v14 M20 5l-12 7 12 7z',
  skip: 'M20 5v14 M4 5l12 7-12 7z',
  expand: 'M8 4H4v4 M16 4h4v4 M4 16v4h4 M20 16v4h-4',
  eye: 'M2 12Q12 -4 22 12Q12 28 2 12Z M15 12a3 3 0 1 1-6 0a3 3 0 1 1 6 0',
  box: 'M8 4H4v4 M16 4h4v4 M4 16v4h4 M20 16v4h-4 M9 9h6v6H9z',
  clock: 'M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0 M12 7v5l3 2',
  camera: 'M3 6h12v12H3z M15 10l6-3v10l-6-3z',
  close: 'M6 6l12 12 M6 18L18 6',
  check: 'M4 12l5 5L20 6',
  arrow: 'M4 12h16 M14 6l6 6-6 6',
  history: 'M4 11a8.5 8.5 0 1 1 2 7 M4 5v6h6 M12 8v5l3 1',
  warning: 'M12 3l10 18H2z M12 9v5 M12 17v.4',
  question: 'M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0 M9 9a3 3 0 1 1 5 2l-2 2v1 M12 17v.2',
  download: 'M12 3v12 M7 10l5 5 5-5 M4 16v4h16v-4',
  pin: 'M5 10a7 7 0 0 1 14 0q0 5-7 12Q5 15 5 10z M14 10a2 2 0 1 1-4 0a2 2 0 1 1 4 0',
  search: 'M17 10a7 7 0 1 1-14 0a7 7 0 1 1 14 0 M15 15l6 6',
  folder: 'M3 6V4h7l2 3h9v13H3z',
  info: 'M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0 M12 11v6 M12 7v.3',
  sync: 'M20 10A8 8 0 0 0 5 8 M20 4v6h-6 M4 14a8 8 0 0 0 15 2 M4 20v-6h6',
  marker: 'M5 21V4l7-1 7 2v10l-7-2-7 1',
  trash: 'M4 6h16 M10 3h4 M6 6l1 15h10l1-15 M10 10v7 M14 10v7',
}
export const $ = (selector, el = document) => el.querySelector(selector)
export const $$ = (selector, el = document) => [...el.querySelectorAll(selector)]
export const esc = (value) =>
  String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;')
export const icon = (key) =>
  `<svg viewBox="0 0 24 24" aria-hidden="true" class="ico" stroke="currentColor" fill="${key === 'play' ? 'currentColor' : 'none'}" stroke-width="${key === 'pause' ? 4 : 1.8}" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[key]}"/></svg>`
export const btn = (key, title, id = '') =>
  `<button type="button" class="icon" id="${id}" title="${title}" aria-label="${title}">${icon(key)}</button>`
export const fmt = (t) =>
  `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}.${Math.floor((t + 0.00001) * 10) % 10}`
export const when = (t) =>
  t
    ? new Date(t).toLocaleString(undefined, {
        month: 'short',
        day: 'numeric',
        hour: 'numeric',
        minute: '2-digit',
      })
    : 'Synthetic replay'
export const status = {
  conflict: 'Conflict',
  ordinary: 'Ordinary crossing',
  uncertain: 'Insufficient evidence',
  pending: 'Pending',
}
export const percent = (f) => Math.round(100 * f) + '%'
export const media = (rec, i = 0) =>
  `/api/media/${rec.id}/${Object.values(rec.cameras)[i].media_index}`
export async function api(url, opts = {}) {
  const res = await fetch('/api/' + url, opts)
  const data = await res.json().catch(() => ({ error: 'Could not read the server response.' }))
  if (!res.ok) throw new Error(data.error || 'Request failed.')
  return data
}
export const post = (url, data) =>
  api(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
let notification
export function notify(msg) {
  clearTimeout(notification)
  const n = $('#notice')
  n.hidden = false
  n.textContent = msg
  notification = setTimeout(() => (n.hidden = true), 4000)
}
export function modal(title, body, large = false) {
  const d = $('#modal')
  d.className = large ? 'large' : ''
  d.innerHTML = `<header><h2>${esc(title)}</h2>${btn('close', 'Close', 'close-modal')}</header><div class="dialog-content">${body}</div>`
  $('#close-modal').onclick = () => d.close()
  d.onclose = () => d.replaceChildren()
  d.showModal()
  return d
}
export function localInput(date = new Date()) {
  return new Date(date - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16)
}
