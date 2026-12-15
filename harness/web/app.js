import { byId, button, bytes, confirmAction, element, initializeControls, notify, panel, stats } from './ui.js'
import { createApi } from './api.js'
import { createChat } from './chat.js'
import { createChecks } from './checks.js'
import { createExtensions } from './extensions.js'
import { createLibrary } from './library.js'
import { createSignal } from './signal.js'

const pages = ['home', 'library', 'checks', 'extensions']
const phases = {
  loading: '正在加载记忆引擎…', turn: '正在处理记忆…', tool: '正在使用本地工具…',
  compare: '正在只读查询记忆…', model: '正在等待模型回复…', languageLoading: '正在加载本地语言模型…',
  generating: '正在生成回答…', trace: '正在核对依据…', reset: '正在清空对话…',
}

initializeControls()
const signal = createSignal()
let config, chat, library, checks, extensions
let current = 'home'
let lastStatus = null
let active = null
const manifest = () => config
const api = createApi(onStatus, onOperation)

function onStatus(status) {
  lastStatus = status
  const res = status?.resources
  const known = res && res.serverRss != null && res.workerRss != null
  byId('usage').textContent = !res ? '已断开' : known ? bytes(res.serverRss + res.workerRss) : '运行状态'
  byId('resources').title = res ? '服务与计算进程的驻留内存之和' : '无法连接本机服务'
  if (byId('runtime-details') && status) updateResources(status)
  if (active && status?.progress) {
    byId('working').textContent = phases[status.progress.phase] || ''
    if (active === 'evaluate') checks.progress(status.progress)
  }
}

function onOperation(op, providerKey) {
  active = op
  const provider = op === 'model' && config.providers.find(item => item.key === providerKey)
  const stop = byId('cancel-model')
  stop.hidden = !provider?.cancellable
  byId('send').hidden = !stop.hidden
  stop.disabled = false
  stop.title = provider?.remote ? '停止等待' : '停止本地生成'
  stop.setAttribute('aria-label', stop.title)
  if (op) byId('notice').hidden = true
  byId('working').textContent = phases[op] || ''
  byId('compose').setAttribute('aria-busy', String(!!op))
  for (const key of ['send', 'choose', 'readonly', 'clear', 'refresh', 'run-check', 'connect']) {
    byId(key).disabled = !!op
  }
  signal.activity(!!op)
  if (!op && current === 'library') library.resume()
}

byId('cancel-model').onclick = async () => {
  const stop = byId('cancel-model')
  stop.disabled = true
  try {
    await api.cancel()
  } catch (error) {
    if (active === 'model') { stop.disabled = false; notify(error) }
  }
}

function route() {
  const [target, option] = location.hash.slice(1).split('/')
  if (target === 'main') return
  const next = pages.includes(target) ? target : 'home'
  if (current === 'library' && next !== current) library.hide()
  current = next
  for (const page of pages) {
    byId(page).hidden = page !== next
    const nav = document.querySelector('nav a[href="#' + page + '"]')
    if (next === page) nav.setAttribute('aria-current', 'page')
    else nav.removeAttribute('aria-current')
  }
  if (next === 'library') library.load()
  if (next === 'checks') checks.select(option)
  if (next === 'extensions') extensions.render(option === 'tools')
  byId('motion').hidden = next !== 'home' || byId('signal').hidden
  document.title = document.querySelector('nav [aria-current]').textContent + ' | Aurora'
  window.scrollTo(0, 0)
}

function updateResources(status) {
  const res = status.resources
  const details = [
    ['记忆空间', config.space],
    ['工作台进程', bytes(res.serverRss)],
    ['记忆进程', res.memoryRss === 0 ? '未驻留' : bytes(res.memoryRss)],
    ['本地语言模型', res.languageRss === 0 ? '未驻留' : bytes(res.languageRss)],
  ]
  if (res.gpu) details.push(['模型显存占用', bytes(res.gpu.allocated)], ['框架预留显存', bytes(res.gpu.reserved)])
  details.push(['权重文件', bytes(status.weightBytes)])
  byId('runtime-details').replaceChildren(stats(details))
  const choice = byId('retention')
  if (choice && !choice.disabled) {
    if (!Array.from(choice.options).some(item => Number(item.value) === res.idleSeconds)) {
      choice.add(new Option(res.idleSeconds + ' 秒', res.idleSeconds))
    }
    choice.value = String(res.idleSeconds)
  }
  byId('release').disabled = !res.loaded || status.busy
  byId('release').textContent = res.loaded ? '释放模型' : '模型未驻留'
}

async function settings() {
  const detail = element('div')
  detail.id = 'runtime-details'
  const note = element('p', 'caption panel-note',
    '各进程单独计时。释放记忆进程会结束待确认的操作，已保存的记忆会保留。设置仅对本次服务生效。')
  const label = element('label', 'retention', '空闲后释放')
  const choice = element('select')
  choice.id = choice.name = 'retention'
  for (const [seconds, text] of [[30, '30 秒'], [180, '3 分钟'], [900, '15 分钟']]) {
    choice.add(new Option(text, seconds))
  }
  label.append(choice)
  choice.onchange = async () => {
    choice.disabled = true
    try {
      const result = await api.run({ op: 'retention', seconds: Number(choice.value) })
      if (detail.isConnected && lastStatus) updateResources({ ...lastStatus, resources: result.resources, busy: false })
    } catch (error) {
      note.textContent = error.message
      if (lastStatus) choice.value = String(lastStatus.resources.idleSeconds)
    } finally {
      choice.disabled = false
    }
  }
  const controls = element('div', 'dialog-actions')
  const release = button('释放模型', async () => {
    release.disabled = true
    release.textContent = '正在释放'
    try {
      await api.run({ op: 'release' })
      await api.refresh()
    } catch (error) { note.textContent = error.message; release.disabled = false }
  }, 'primary')
  release.id = 'release'
  const quit = button('退出工作台', async () => {
    if (!await confirmAction('退出本机服务？', '所有窗口将断开。临时连接会清除，已保存的权重保留。', '', '退出')) return
    try {
      await api.quit()
      byId('panel').close()
      window.removeEventListener('hashchange', route)
      signal.dispose()
      const end = element('main', 'page container')
      end.append(element('h1', '', '工作台已退出，可以关闭此页。'))
      document.body.replaceChildren(end)
    } catch (error) { note.textContent = error.message }
  }, 'outline')
  controls.append(quit, release)
  panel('运行设置', detail, label, note, controls)
  if (lastStatus) updateResources(lastStatus)
  else detail.textContent = '正在读取运行状态…'
  await api.refresh()
}

function guide() {
  const body = element('div', 'guide')
  const tips = [
    ['先试一句', '输入“我的昵称是小禾。”，点“试着回忆”，再用“回忆依据”核对来源。'],
    ['记忆如何更新', '陈述会在本机学习，问题只查询。更正时可直接说“我的昵称是小河。”。只想提问时打开“只查询”。'],
    ['整理记忆', '在记忆库搜索、忘记或撤销最近一次更新。历史和上一步副本可能仍保留，遗忘不等于彻底擦除。'],
    ['独立评测', '评测使用虚构样例或你给的材料，不改动这个空间。自定义用例按一个精确答案计分。'],
    ['响应范围', 'ACA 识别有限的中文表达。切换模型只影响这次发送，模型看不到你的记忆和之前的对话。'],
    ['操作提示', 'Enter 发送，Shift + Enter 换行。页面最多显示最近 32 轮，刷新后清空对话。动画表示工作状态。'],
  ]
  if (config.personal) tips.splice(1, 0, ['个人学习', '试试“我们只测了登录，重启还没测。”和“先核对什么？”。用 /依据 查看选择来源。'])
  if (config.readOnly) tips.splice(0, 3, ['只读记忆', '当前只读打开已有文件，可以查询个人字段、浏览记忆库或使用隔离评测。'])
  for (const [title, text] of tips) body.append(element('h3', '', title), element('p', '', text))
  panel('使用帮助', body)
}

async function start() {
  try {
    config = await api.start()
    chat = createChat(api, manifest)
    library = createLibrary(api, manifest, chat)
    checks = createChecks(api, manifest)
    extensions = createExtensions(api, manifest, next => { config = next }, chat)
    byId('send').disabled = false
    byId('space-status').textContent = config.readOnly ? '权重只读' : config.personal ? '个人学习空间' : '本地记忆空间'
    byId('space').onclick = () => { location.hash = 'library' }
    byId('settings').onclick = settings
    byId('guide').onclick = guide
    window.addEventListener('hashchange', route)
    route()
  } catch (error) {
    notify(error)
  }
}

start()
