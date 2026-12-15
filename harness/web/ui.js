// Buttons use text labels only. Render all user and provider content as text.
export const byId = id => document.getElementById(id)

export function element(tag, cls = '', text) {
  const node = document.createElement(tag)
  if (cls) node.className = cls
  if (text !== undefined) node.textContent = text
  return node
}

export function button(label, handler, style = 'quiet') {
  const node = element('button', style)
  node.type = 'button'
  node.append(element('span', '', label))
  node.addEventListener('click', handler)
  return node
}

export function row(label, detail) {
  const info = element('div', 'row-info')
  info.append(element('strong', '', label))
  if (detail) info.append(element('p', 'caption', detail))
  return info
}

export function stats(items) {
  const dl = element('dl', 'stats')
  for (const [name, value] of items) {
    dl.append(element('dt', '', name), element('dd', 'measure', value))
  }
  return dl
}

export function panel(title, ...content) {
  byId('panel-title').textContent = title
  byId('panel-body').replaceChildren(...content)
  if (!byId('panel').open) byId('panel').showModal()
}

export function confirmAction(title, note, text, accept) {
  const dialog = byId('confirm')
  byId('confirm-title').textContent = title
  byId('confirm-note').textContent = note
  byId('confirm-text').hidden = !text
  byId('confirm-text').textContent = text
  byId('accept').textContent = accept
  dialog.returnValue = ''
  dialog.showModal()
  return new Promise(resolve => {
    dialog.addEventListener('close', () => {
      byId('confirm-text').textContent = ''
      resolve(dialog.returnValue === 'accept')
    }, { once: true })
  })
}

export function bytes(value) {
  if (value == null) return '未测量'
  if (!value) return '0 B'
  const unit = Math.min(3, Math.floor(Math.log(value) / Math.log(1024)))
  return (value / 1024 ** unit).toFixed(unit === 0 ? 0 : 1) + ' ' + ['B', 'KiB', 'MiB', 'GiB'][unit]
}

export function duration(ms) {
  return ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : ms + ' ms'
}

export function notify(error) {
  byId('notice-text').textContent = error.message || error
  byId('notice').hidden = false
}

export function initializeControls() {
  for (const node of document.querySelectorAll('[data-close]')) {
    node.addEventListener('click', () => node.closest('dialog').close())
  }
  const panelBody = byId('panel-body')
  byId('panel').addEventListener('close', () => {
    if (!panelBody.closest('dialog')?.open) panelBody.replaceChildren()
  })
  byId('dismiss').onclick = () => { byId('notice').hidden = true }
  byId('reject').onclick = () => byId('confirm').close()
  byId('accept').onclick = () => byId('confirm').close('accept')
}
