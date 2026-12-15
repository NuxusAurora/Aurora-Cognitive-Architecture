import { byId, button, duration, element, notify, row } from './ui.js'

const actions = { learned: '记住', ignored: '不写入', forgotten: '遗忘', undone: '撤销', unknown: '拒答' }

function stepView(item, done) {
  const expected = done ? item.expected : (item.event === 'query' ? item.value ?? 'unknown' : item.event)
  const prompt = (item.positive === false ? '否定　' : '') + (actions[expected] ?? expected)
  const description = (done ? item.message + '　' : '') + '预期　' + prompt
  const line = element('li')
  line.append(element('span', done ? item.ok ? 'ok' : 'miss' : 'caption', done ? item.ok ? '通过' : '未通过' : '待测'),
    row(item.text, description), element('span', 'measure', done ? duration(item.ms) : ''))
  return line
}

function renderCase(item, done, opened) {
  const detail = element('details', 'case-detail')
  const title = element('summary')
  const total = item.steps.length
  const summary = done ? '通过 ' + item.steps.filter(s => s.ok).length + ' 步' : total + ' 步'
  title.append(row(item.name), element('span', 'measure', summary),
    element('span', 'show-steps', '展开'), element('span', 'hide-steps', '收起'))
  const list = element('ol', 'case-steps')
  item.steps.forEach(s => list.append(stepView(s, done)))
  detail.append(title)
  if (item.detail) detail.append(element('p', 'caption case-note', item.detail))
  detail.append(list)
  detail.open = opened || done && !item.ok
  return detail
}

export function createChecks(api, manifest) {
  const cases = manifest().scenarios
  const tabs = [{ key: 'all', name: '全部用例' }, ...cases, { key: 'custom', name: '自定义' }]
  const form = byId('custom')
  let selected = 'all'
  let checking = false
  let last = null
  let lastSelection = null

  function display() {
    const active = selected === lastSelection && last
    const show = selected === 'all' ? cases : cases.filter(item => item.key === selected)
    const items = active ? last.cases : show
    form.hidden = selected !== 'custom'
    byId('run-label').textContent = selected === 'all' ? '运行全部' : '运行用例'
    byId('run-check').hidden = checking
    byId('cancel-check').hidden = byId('case-progress').hidden = !checking
    byId('export').hidden = !active || checking
    byId('report').replaceChildren()
    byId('steps').replaceChildren()
    if (active) {
      const summary = element('div', 'result')
      summary.append(element('strong', '', last.passed + ' / ' + last.total),
        element('span', last.ok ? 'ok' : 'miss', last.ok ? '全部通过' : '有步骤未通过'),
        element('span', 'measure', duration(last.ms)))
      byId('report').append(summary)
    }
    for (const [index, item] of items.entries()) {
      byId('steps').append(renderCase(item, !!active, items.length === 1 || index === 0))
    }
    for (const tab of byId('case-list').children) {
      tab.setAttribute('aria-pressed', String(tab.dataset.key === selected))
      tab.disabled = checking
    }
    for (const control of form.elements) control.disabled = checking
  }

  for (const tab of tabs) {
    const tabButton = button(tab.name,
      () => { location.hash = 'checks/' + tab.key }, 'case-button')
    tabButton.dataset.key = tab.key
    byId('case-list').append(tabButton)
  }

  function select(key) {
    if (checking) return
    selected = tabs.some(t => t.key === key) ? key : 'all'
    byId('check-error').textContent = ''
    display()
  }

  function progress(data) {
    if (!checking || !data) return
    if (data.phase === 'evaluation') {
      byId('step-label').textContent = data.name
      byId('step-count').textContent = data.index + ' / ' + data.total
      byId('progress').max = data.total
      byId('progress').value = data.index - 1
    } else {
      byId('step-label').textContent = data.phase === 'loading' ? '正在加载记忆引擎…' : '正在准备临时记忆…'
      byId('step-count').textContent = ''
      byId('progress').removeAttribute('value')
    }
  }

  async function run() {
    if (checking || api.busy) return
    let choice = selected
    if (choice === 'custom') {
      if (!form.reportValidity()) return
      choice = { lessons: byId('lessons').value.split(/\r?\n/).map(s => s.trim()).filter(Boolean),
        question: byId('question').value.trim(), expected: byId('expected').value.trim(), negative: byId('negative').checked }
    }
    checking = true
    last = null
    byId('cancel-check').disabled = false
    byId('cancel-check').textContent = '停止评测'
    byId('check-error').textContent = ''
    progress({ phase: 'evaluate' })
    display()
    try {
      const report = await api.run({ op: 'evaluate', case: choice })
      if (report.cancelled) byId('check-error').textContent = '评测已停止，临时记忆已清理。'
      else {
        const { resources, ...result } = report
        last = result
        lastSelection = selected
      }
    } catch (error) {
      byId('check-error').textContent = error.message
    } finally {
      checking = false
      const [, key] = location.hash.split('/')
      if (location.hash.startsWith('#checks') && (key || 'all') !== selected) select(key)
      else display()
    }
  }
  byId('run-check').onclick = run
  form.onsubmit = event => { event.preventDefault(); run() }
  form.oninput = () => {
    if (lastSelection === 'custom' && last) { last = null; display() }
  }
  byId('cancel-check').onclick = async () => {
    byId('cancel-check').disabled = true
    byId('cancel-check').textContent = '正在停止'
    try { await api.cancel() } catch (error) { if (checking) notify(error) }
  }
  byId('export').onclick = () => {
    if (!last) return
    const url = URL.createObjectURL(new Blob([JSON.stringify(last, null, 2)], { type: 'application/json' }))
    const save = element('a')
    save.download = 'ACA-' + lastSelection + '-' + last.time.slice(0, 10) + '.json'
    save.href = url
    save.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  return { select, progress }
}
