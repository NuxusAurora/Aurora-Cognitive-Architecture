import { byId, button, confirmAction, duration, element, notify, panel, row, stats } from './ui.js'
import { copyText, traceAnswer } from './trace.js'

const metricLabels = { steps: '训练步数', checked: '校验字段', pages: '权重页数', reused: '复用页数',
  replayed: '重放字段', cues: '线索数', old_bytes: '原文件字节', new_bytes: '新文件字节' }

function answerBlock(api, data, name, ms) {
  const block = element('div')
  const heading = element('div', 'response-name')
  heading.append(element('strong', '', name))
  if (ms != null) heading.append(element('span', 'measure', duration(ms)))
  if (data.event === 'model') heading.append(element('span', 'caption', '未写入记忆'))
  const actions = element('div', 'message-actions')
  if (data.event === 'query' && data.version && data.question) {
    actions.append(button('回忆依据', () => traceAnswer(api, data), 'quiet recall'))
  }
  if (data.basis) {
    actions.append(button('选择依据', () => {
      panel('选择依据', element('p', 'answer', data.basis),
        element('p', 'caption panel-note', '回答时的权重　' + data.version.slice(0, 12)))
    }))
  }
  if (Object.keys(data.metrics || {}).length || data.signature) {
    actions.append(button(data.signature ? '模型信息' : '更新详情', () => {
      const numbers = Object.entries(data.metrics || {}).map(([key, value]) => [metricLabels[key] || key, value])
      if (data.version) numbers.push(['权重摘要', data.version.slice(0, 12)])
      if (data.signature) numbers.push(['底座签名', data.signature])
      panel(data.signature ? '模型信息' : '更新详情', stats(numbers))
    }))
  }
  actions.append(button('复制', event => copyText(event.currentTarget, data.message)))
  block.append(heading, element('p', 'answer', data.message), actions)
  return block
}

export function createChat(api, manifest) {
  const input = byId('prompt')
  const thread = byId('thread')
  const toggle = byId('readonly')
  const form = byId('compose')
  let provider = null
  let queryOnly = manifest().readOnly
  let lastUndo = null

  function suggest() {
    const list = byId('suggestions')
    list.replaceChildren()
    list.hidden = !!thread.children.length
    if (list.hidden) return
    function example(label, text) {
      return button(label, () => {
        if (api.busy) return
        input.value = text
        input.focus()
        resizeInput()
      })
    }
    if (provider) {
      list.append(example('问个常识', '意大利的首都是哪座城市？'),
        example('试试计算', '6 × 7 等于多少？只回答数字。'))
    } else {
      list.append(queryOnly ? example('查看偏好', '我喜欢什么？') :
        example('记下昵称', '我的昵称是小禾。'))
      list.append(example('回忆昵称', '我的昵称是什么？'),
        button('试跑关联回忆', () => { location.hash = 'checks/association' }))
    }
  }

  function resizeInput() {
    input.rows = thread.children.length ? 1 : 2
    const style = getComputedStyle(input)
    const content = input.scrollHeight - parseFloat(style.paddingTop)
    input.rows = Math.min(5, Math.max(input.rows, Math.round(content / parseFloat(style.lineHeight))))
  }

  function mode(next = null) {
    provider = next
    byId('mode-label').textContent = next?.name || 'ACA 记忆'
    byId('choose').title = next ? next.name + '　' + next.detail : '选择模型'
    byId('option').hidden = !next && manifest().readOnly
    byId('option-label').textContent = next ? '对照记忆' : '只查询'
    toggle.checked = next ? false : queryOnly
    input.maxLength = next ? 4000 : 2000
    input.placeholder = next ? '输入这次要问模型的问题…' : queryOnly ? '只查询已有记忆…' : '告诉我一件事，或问问以前的记忆…'
    const boundary = byId('boundary')
    boundary.hidden = !next && !manifest().readOnly
    boundary.classList.toggle('remote', !!next?.remote)
    boundary.textContent = next ? (next.remote ? '仅发送这一次输入，发送前会请你确认。' : '仅在本机生成一次，不写入记忆。') :
      '以只读方式打开，不会更改权重。'
    byId('home-title').textContent = thread.children.length ? '本次对话' :
      next ? '想问模型什么？' : queryOnly ? '想起什么了吗？' : '想让我记住什么？'
    suggest()
    resizeInput()
  }

  function choose(next) {
    byId('models').close()
    location.hash = 'home'
    mode(next)
    requestAnimationFrame(() => input.focus())
  }

  function showModels() {
    const list = byId('model-list')
    list.replaceChildren()
    for (const [index, item] of [null, ...manifest().providers].entries()) {
      const active = provider?.key === item?.key
      const line = element('div', 'choice')
      const info = row(item?.name || 'ACA 记忆', !item ? manifest().readOnly ? '只读取权重' : '在本机学习与回忆' :
        item.available ? item.detail : '本机不可用')
      info.id = 'model-' + index
      const pick = button(active ? '当前' : '选择', () => choose(item))
      pick.setAttribute('aria-pressed', String(active))
      pick.setAttribute('aria-describedby', info.id)
      pick.disabled = !!item && !item.available
      line.append(info, pick)
      list.append(line)
    }
    byId('choose').setAttribute('aria-expanded', 'true')
    byId('models').showModal()
    list.querySelector('[aria-pressed=true]')?.focus()
  }

  function showTurn(text, data) {
    const turn = element('article', 'turn')
    turn.append(element('p', 'question', text))
    const answer = answerBlock(api, data, data.provider || 'ACA 记忆', data.duration)
    if (data.suggestion) {
      const probe = button('试着回忆', async () => {
        if (api.busy) return
        try {
          const reply = await api.run({ op: 'turn', text: data.suggestion, ask: true })
          showTurn(data.suggestion, reply)
        } catch (error) { notify(error) }
      })
      probe.title = data.suggestion
      probe.classList.add('recall')
      answer.querySelector('.message-actions').prepend(probe)
    }
    if (data.memory) {
      const pair = element('div', 'pair')
      pair.append(answerBlock(api, data.memory, 'ACA 记忆'), answer)
      turn.append(pair)
    } else turn.append(answer)
    if (data.changed) {
      lastUndo?.remove()
      if (data.event !== 'undone') {
        lastUndo = button('撤销', () => runTool('undo', data.version))
        answer.querySelector('.message-actions').append(lastUndo)
      }
    }
    if (data.kind === 'unknown' && !data.memory && !manifest().readOnly) {
      const help = button('怎么记住', () => byId('guide').click())
      answer.querySelector('.message-actions').append(help)
    }
    // The transcript is ephemeral. Bound both DOM growth and retained evidence.
    thread.append(turn)
    while (thread.children.length > 32) thread.firstElementChild.remove()
    thread.hidden = false
    byId('home').classList.add('engaged')
    byId('clear').hidden = false
    mode()
    requestAnimationFrame(() => {
      thread.scrollTop = Math.min(thread.scrollHeight, thread.scrollTop + turn.getBoundingClientRect().top -
        thread.getBoundingClientRect().top - 12)
    })
  }

  async function runTool(key, version = null) {
    const tool = manifest().tools.find(item => item.key === key)
    if (!tool || api.busy) return
    if (tool.changes && !await confirmAction(tool.name, tool.detail, '', '确认' + tool.name)) return
    location.hash = 'home'
    try {
      const data = await api.run({ op: 'tool', key, version, confirm: tool.changes })
      showTurn(tool.name, data)
      input.focus()
    } catch (error) { notify(error) }
  }

  async function submit(event) {
    event.preventDefault()
    if (api.busy) return
    const text = input.value.trim()
    if (!text) { input.focus(); return }
    const target = provider
    if (target && toggle.checked && text.length > 2000) {
      notify('对照问题最多 2000 字。')
      return
    }
    const command = text.split(/\s+/, 1)[0]
    const confirmed = !target && !queryOnly && manifest().confirmCommands.includes(command)
    if (confirmed && !await confirmAction('更改当前记忆？', '操作将修改当前权重。遗忘后，上一步副本可能仍保留原内容。', text, '确认操作')) return
    if (target?.remote && !await confirmAction('发送给 ' + target.name + '？',
      target.detail + '。仅发送下方文字，可能消耗账户额度。回复不会写入记忆。', text, '发送这次')) return
    try {
      const data = await api.run(target ? { op: 'model', text, provider: target.key, confirm: true, compare: toggle.checked } :
        { op: 'turn', text, ask: queryOnly, confirm: confirmed })
      if (data.cancelled) {
        notify(target.remote ? '已停止等待。发出的请求仍可能在服务端运行并计费。' : '已停止本地生成。')
        return
      }
      if (input.value.trim() === text) input.value = ''
      showTurn(text, data)
    } catch (error) {
      notify(error)
    } finally {
      if (!byId('home').hidden) input.focus()
    }
  }

  form.onsubmit = submit
  input.addEventListener('input', resizeInput)
  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault()
      form.requestSubmit()
    }
  })
  toggle.onchange = () => {
    if (!provider) {
      queryOnly = toggle.checked
      mode()
    } else if (toggle.checked && input.value.length > 2000) {
      toggle.checked = false
      notify('对照问题最多 2000 字。')
    }
  }
  byId('choose').onclick = showModels
  byId('choose').onkeydown = event => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      showModels()
    }
  }
  byId('models').onclose = () => byId('choose').setAttribute('aria-expanded', 'false')
  byId('models').onclick = event => {
    const menu = event.currentTarget
    if (event.target !== menu) return
    const box = menu.getBoundingClientRect()
    if (event.clientX < box.left || event.clientX > box.right ||
      event.clientY < box.top || event.clientY > box.bottom) menu.close()
  }
  byId('model-list').onkeydown = event => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return
    event.preventDefault()
    const choices = [...event.currentTarget.querySelectorAll('button:enabled')]
    const index = choices.indexOf(document.activeElement)
    const delta = event.key === 'ArrowDown' ? 1 : -1
    const to = event.key === 'Home' ? 0 : event.key === 'End' ? choices.length - 1 :
      (index + delta + choices.length) % choices.length
    choices[to].focus()
  }
  byId('manage').onclick = () => { byId('models').close(); location.hash = 'extensions' }
  byId('clear').onclick = async () => {
    if (!await confirmAction('开始新对话？', '将清空页面对话和临时选择，已保存的记忆会保留。', '', '新对话')) return
    try {
      await api.run({ op: 'reset' })
      thread.replaceChildren()
      thread.hidden = byId('clear').hidden = true
      lastUndo = null
      byId('home').classList.remove('engaged')
      input.value = ''
      mode()
      input.focus()
    } catch (error) { notify(error) }
  }
  mode()
  return { choose, runTool, resetProvider: () => mode(), focus: () => input.focus() }
}
