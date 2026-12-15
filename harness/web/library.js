import { byId, button, confirmAction, element, notify, row } from './ui.js'

const operations = { initial: '创建主体', learn: '写入', forget: '遗忘', undo: '撤销', compact: '压缩' }

export function createLibrary(api, manifest, chat) {
  let offset = 0
  let term = ''
  let current = null
  let revision = 0
  let pending = false
  const records = byId('records')
  const revisions = byId('revisions')
  const search = byId('search')

  async function forget(item, version) {
    const text = item.field + '　' + item.value
    if (!await confirmAction('忘记这条记忆？', '会从当前权重移除匹配的内容。相同记录会一起移除，上一版本仍可撤销。', text, '忘记')) return
    try {
      await api.run({ op: 'turn', text: item.forget, version, confirm: true })
      await load()
    } catch (error) { notify(error) }
  }

  function showHistory(data) {
    revisions.replaceChildren()
    if (!data.history.length) {
      revisions.append(element('p', 'empty caption', data.version ? '没有可核对的本地变更记录。' : '写入后可在这里查看变更。'))
    }
    for (const entry of data.history) {
      const line = element('div', 'row')
      const labels = Array.from(new Set(entry.fields.filter(item => !['学习主体', '服务经历', '写入回执'].includes(item))))
      const when = new Date(entry.time).toLocaleString('zh-CN', { dateStyle: 'short', timeStyle: 'short' })
      line.append(row([operations[entry.operation] || '更新', ...labels].join('　'), when + '　' + entry.source))
      revisions.append(line)
    }
    byId('file-info').textContent = data.format ? data.format + '　' + data.version.slice(0, 12) : ''
    byId('undo').hidden = manifest().readOnly || !['learn', 'forget', 'compact'].includes(data.history[0]?.operation)
  }

  function render(data) {
    current = data
    records.replaceChildren()
    byId('count').textContent = term ? '匹配 ' + data.matched + ' 条' : data.total + ' 条'
    if (!data.items.length) {
      const empty = element('div', 'empty')
      if (term) {
        empty.append(row('没有匹配的记忆', '换个关键词，或查看全部内容。'),
          button('清空筛选', clear, 'outline'))
      } else if (manifest().readOnly) empty.append(row('当前文件没有可显示的个人记忆', '只读模式下可以直接提问。'))
      else empty.append(row('还没有个人记忆', '试着说“我的昵称是小禾”。'),
        button('去工作台', () => { location.hash = 'home'; requestAnimationFrame(chat.focus) }, 'outline'))
      records.append(empty)
    }
    for (const item of data.items) {
      const line = element('div', 'row')
      const label = [item.who, item.field, item.positive ? '' : '否定', item.qualifier].filter(Boolean).join('　')
      line.append(row(item.value, label))
      if (item.forget) line.append(button('忘记', () => forget(item, data.version)))
      records.append(line)
    }
    byId('pages').hidden = data.matched <= data.limit
    byId('page-number').textContent = Math.floor(data.offset / data.limit) + 1 + ' / ' + Math.ceil(data.matched / data.limit)
    byId('previous').disabled = !data.offset
    byId('next').disabled = data.offset + data.limit >= data.matched
    showHistory(data)
  }

  async function load() {
    if (byId('library').hidden) return
    const requested = ++revision
    current = null
    byId('pages').hidden = byId('undo').hidden = true
    byId('count').textContent = byId('file-info').textContent = ''
    records.replaceChildren(element('div', 'placeholder', '正在读取记忆…'))
    revisions.replaceChildren()
    // A search can arrive while the engine starts or another lookup is in flight.
    // Keep just the latest request and never label old records with a new search.
    pending = api.busy
    if (pending) return
    try {
      const data = await api.run({ op: 'library', search: term, offset })
      if (requested !== revision) return
      if (offset && offset >= data.matched) {
        offset = Math.max(0, (Math.ceil(data.matched / data.limit) - 1) * data.limit)
        return load()
      }
      render(data)
    } catch (error) {
      if (requested !== revision) return
      records.replaceChildren(element('p', 'error', error.message), button('重试', load))
    }
  }
  function clear() {
    term = search.value = ''
    offset = 0
    load()
  }
  byId('search-form').onsubmit = event => {
    event.preventDefault()
    term = search.value.trim()
    offset = 0
    load()
  }
  search.addEventListener('search', () => { if (!search.value && term) clear() })
  byId('previous').onclick = () => { if (current) { offset = Math.max(0, offset - current.limit); load() } }
  byId('next').onclick = () => { if (current) { offset += current.limit; load() } }
  byId('refresh').onclick = load
  byId('undo').onclick = () => { if (current) chat.runTool('undo', current.version) }
  return {
    load,
    resume() { if (pending) queueMicrotask(load) },
    hide() {
      revision++
      pending = false
      current = null
      records.replaceChildren()
      revisions.replaceChildren()
    },
  }
}
