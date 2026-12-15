const token = document.querySelector('meta[name="aca-token"]').content
const client = crypto.randomUUID()

async function request(path, body = {}, job = '') {
  let reply, result
  try {
    reply = await fetch('/api/' + path, {
      method: 'POST', mode: 'same-origin', cache: 'no-store',
      headers: { 'Content-Type': 'application/json', 'X-ACA-Token': token, 'X-ACA-Client': client, 'X-ACA-Job': job },
      body: JSON.stringify(body),
    })
    result = await reply.json()
  } catch {
    throw new Error('无法连接工作台。请检查本机服务，重新提交前先核对记忆。')
  }
  if (!reply.ok) throw new Error(result.error || '操作失败，请重试。')
  return result
}

export function createApi(onStatus, onOperation) {
  let current = null
  let refreshing = false
  let generation = 0
  let timer
  let closed = false
  const refresh = async () => {
    if (refreshing || closed || document.hidden) return
    refreshing = true
    const stamp = generation
    try {
      const status = await request('status')
      if (stamp === generation && !closed) onStatus(status)
    } catch {
      if (!closed) onStatus(null)
    } finally {
      refreshing = false
    }
  }
  function schedule() {
    clearInterval(timer)
    if (closed || document.hidden) return
    timer = setInterval(refresh, current ? 450 : 12000)
  }
  const visibility = () => { schedule(); refresh() }
  document.addEventListener('visibilitychange', visibility)
  return {
    get busy() { return !!current },
    async start() {
      const manifest = await request('manifest')
      await refresh()
      schedule()
      return manifest
    },
    async run(data) {
      if (current) throw new Error('请等待上一步完成。')
      const job = crypto.randomUUID()
      current = job
      generation++
      onOperation(data.op, data.provider)
      schedule()
      try {
        const reply = await request('run', data, job)
        return { ...reply.data, duration: reply.duration, resources: reply.resources }
      } finally {
        current = null
        generation++
        onOperation(null)
        schedule()
        refresh()
      }
    },
    async cancel() {
      if (current) await request('cancel', { job: current })
    },
    async quit() {
      await request('quit', { confirm: true })
      closed = true
      document.removeEventListener('visibilitychange', visibility)
      schedule()
    },
    refresh,
  }
}
