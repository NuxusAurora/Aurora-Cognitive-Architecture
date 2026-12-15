import { byId, element, panel, stats, notify } from './ui.js'

const rules = {
  direct_field: '直接读取个人字段', shared_evidence: '交叉核对共同经历',
  typed_cue: '按线索匹配经历', preference_qualifier: '按偏好限定词匹配',
  unsupported_question: '未识别出可查询的个人字段', observed_profile: '核对对象的观察记录',
  context_hierarchy: '根据共同特征推测层级', context_prototype: '根据共同特征归纳分组',
  distinct_days_and_share: '按不同日期统计活动', habit_reports_and_distinct_days: '核对习惯与活动日期',
  event_order_or_topic: '按时间或主题回忆经历',
}
const stops = {
  answered: '已找到依据', before_network: '未进入记忆网络', no_cue_channel: '没有可用线索',
  learned_empty: '字段为空', no_matching_value: '未找到匹配内容', unreliable_field: '读数未达到要求',
  no_supported_category_match: '没有符合限定词的记忆', no_verified_link_or_insufficient_evidence: '共同依据不足',
}

function plot(values) {
  const ns = 'http://www.w3.org/2000/svg'
  const create = (tag, props) => {
    const node = document.createElementNS(ns, tag)
    Object.entries(props).forEach(([key, val]) => node.setAttribute(key, val))
    return node
  }
  const chart = create('svg', { class: 'plot', role: 'img', viewBox: '0 0 ' + values.length * 3 + ' 104',
    preserveAspectRatio: 'none', 'aria-label': values.length + ' 个单元对符号分差的贡献，向上为正，向下为负' })
  const max = Math.max(...values.map(Math.abs), Number.EPSILON)
  values.forEach((v, i) => {
    const h = 50 * Math.abs(v) / max
    const bar = create('rect', { x: i * 3, y: v < 0 ? 52 : 52 - h, width: 2, height: h, class: v < 0 ? 'negative' : 'positive' })
    const title = create('title', {})
    title.textContent = '单元 ' + i + '　' + v.toFixed(5)
    bar.append(title)
    chart.append(bar)
  })
  chart.append(create('line', { x1: 0, x2: values.length * 3, y1: 52, y2: 52 }))
  return chart
}

function traceContent(trace) {
  const node = element('div', 'trace-content')
  node.append(element('h3', '', rules[trace.rule] || trace.rule))
  node.append(element('p', '', trace.criterion || stops[trace.stop] || '按当前权重核对。'))
  trace.facts.forEach(item => {
    const fact = element('div', 'fact')
    fact.append(element('strong', '', (item.positive ? '' : '否定　') + item.value))
    const rev = item.revision
    fact.append(element('p', 'caption', rev ? '来源　' + rev.source + '　' + new Date(rev.time_ns / 1e6).toLocaleString('zh-CN') :
      '仅从权重读回，缺少可核对的来源。'))
    if (item.verified_previous_values?.length) {
      fact.append(element('p', 'caption', '更正前　' + item.verified_previous_values.map(v => v[0]).join('、')))
    }
    node.append(fact)
  })
  if (trace.facts.length) node.append(element('p', 'caption', '内容来自权重解码，可能与原句措辞不同。'))
  if (trace.focus) {
    const f = trace.focus
    const values = f.contributions
    const strongest = values.reduce((k, v, i) => Math.abs(v) > Math.abs(values[k]) ? i : k, 0)
    node.append(element('h3', '', '单元贡献'),
      element('p', '', '观察“' + f.key[1] + '”的第 ' + (f.page + 1) + ' 页，位置 ' + f.position + '。' +
        '橙色支持首选符号，蓝色支持次选。'), plot(values),
      stats([['符号候选', f.first + ' / ' + f.second], ['首选与次选分差', f.margin.toFixed(5)],
        ['最大绝对贡献', '#' + strongest + '　' + values[strongest].toFixed(5)], ['复算误差', f.error.toExponential(2)]]),
      element('p', 'caption panel-note', '这里只解释一个符号的读出。分差无法衡量整句的可信度，也不能说明某个单元独自记住了这个概念。'))
  }
  node.append(element('p', 'caption panel-note', '权重　' + trace.format + '　' + trace.version.slice(0, 12)))
  return node
}

export async function traceAnswer(api, data) {
  panel('回忆依据', element('div', 'placeholder', '正在核对当前版本…'))
  const placeholder = byId('panel-body').firstElementChild
  try {
    const trace = await api.run({ op: 'trace', text: data.question, version: data.version })
    if (placeholder.isConnected) panel('回忆依据', traceContent(trace))
  } catch (error) {
    if (placeholder.isConnected) panel('回忆依据', element('p', 'error', error.message))
  }
}

export async function copyText(node, text) {
  try {
    await navigator.clipboard.writeText(text)
    const label = node.lastElementChild
    label.textContent = '已复制'
    setTimeout(() => { label.textContent = '复制' }, 1800)
  } catch {
    notify('浏览器未允许复制，请选中文字后复制。')
  }
}
