import { byId, button, confirmAction, element, notify, row } from './ui.js'

export function createExtensions(api, manifest, replaceManifest, chat) {
  const dialog = byId('connection')
  const form = byId('connect-form')
  const list = byId('addon-list')
  const note = byId('addon-note')
  let tools = false

  function entry(name, detail, ...actions) {
    const line = element('div', 'row')
    const control = element('div', 'actions')
    control.append(...actions)
    line.append(row(name, detail), control)
    list.append(line)
  }

  async function disconnect(item) {
    if (!await confirmAction('移除临时连接？', '当前服务中的模型地址与密钥将被清除。', item.name, '移除')) return
    try {
      const result = await api.run({ op: 'disconnect', key: item.key })
      replaceManifest(result.manifest)
      chat.resetProvider()
      render(false)
    } catch (error) { notify(error) }
  }

  function render(showTools = tools) {
    tools = showTools
    const config = manifest()
    byId('provider-tab').setAttribute('aria-pressed', String(!tools))
    byId('tools-tab').setAttribute('aria-pressed', String(tools))
    byId('connect').hidden = tools || config.offline
    list.replaceChildren()
    if (tools) {
      if (!config.tools.length) list.append(element('p', 'empty', '只读文件不提供学习工具。'))
      for (const tool of config.tools) {
        const action = button(tool.action, () => chat.runTool(tool.key),
          tool.changes ? 'outline change' : 'outline launch')
        action.setAttribute('aria-label', tool.action + ' ' + tool.name)
        entry(tool.name, tool.detail, action)
      }
      note.textContent = config.tools.length ? '工具只在本机运行。更改权重前会提示确认。' : ''
      return
    }
    entry('ACA 记忆', config.readOnly ? '只读查看权重' : '在本机学习与回忆',
      button('使用', () => chat.choose(), 'outline launch'))
    for (const item of config.providers) {
      const actions = []
      if (config.temporary === item.key) actions.push(button('移除', () => disconnect(item), 'quiet danger'))
      if (item.available) actions.push(button('使用', () => chat.choose(item), 'outline launch'))
      else actions.push(element('span', 'caption', '未找到'))
      entry(item.name, item.detail, ...actions)
    }
    note.textContent = config.issue || (config.offline ? '离线模式已禁用所有外部连接。' :
      '模型只接收你选定的单次输入。支持 Chat Completions 和 Responses 接口。')
  }

  function add() {
    byId('connect-error').textContent = ''
    byId('credential-note').textContent = manifest().temporary ?
      '将替换当前临时连接。其他窗口也会看到新的模型名和主机。' :
      '仅本次服务运行期间保留。添加后不会自动发出请求。'
    byId('add-connection').textContent = manifest().temporary ? '替换连接' : '添加连接'
    dialog.showModal()
  }
  byId('connect').onclick = add
  byId('provider-tab').onclick = () => { location.hash = 'extensions' }
  byId('tools-tab').onclick = () => { location.hash = 'extensions/tools' }
  dialog.addEventListener('close', () => form.reset())
  form.onsubmit = async event => {
    event.preventDefault()
    const connection = Object.fromEntries(new FormData(form))
    byId('add-connection').disabled = true
    try {
      const result = await api.run({ op: 'connect', connection })
      replaceManifest(result.manifest)
      chat.resetProvider()
      render(false)
      dialog.close()
    } catch (error) {
      byId('connect-error').textContent = error.message
    } finally {
      form.elements.key.value = ''
      byId('add-connection').disabled = false
    }
  }
  return { render }
}
