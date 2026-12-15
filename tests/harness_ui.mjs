// Optional browser acceptance. Node 20+, Playwright, Chrome and the normal ACA Python dependencies.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { mkdtemp, mkdir, readFile, readdir, realpath, rm } from 'node:fs/promises'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { createInterface } from 'node:readline'

const { chromium } = await import(process.env.ACA_PLAYWRIGHT || 'playwright')
const temp = await mkdtemp(join(tmpdir(), 'aca-ui-'))
const output = process.env.ACA_TEST_OUTPUT
if (output) await mkdir(output, { recursive: true })
const sent = []
let hold = false
const peer = createServer(async (req, res) => {
  let raw = ''
  for await (const part of req) raw += part
  sent.push({ path: req.url, body: JSON.parse(raw) })
  if (hold) return
  res.writeHead(200, { 'Content-Type': 'application/json' })
  res.end(JSON.stringify({ choices: [{ message: { content: '模型的文字 <b>不会执行</b>。' } }] }))
})
peer.listen(0, '127.0.0.1')
await once(peer, 'listening')
const env = { ...process.env, PYTHONUTF8: '1' }
for (const name of Object.keys(env)) if (name.startsWith('ACA_HARNESS_')) delete env[name]
const child = spawn(env.ACA_PYTHON || 'python', ['-B', '-m', 'harness', '--no-open', '--state', temp],
  { windowsHide: true, env, stdio: ['ignore', 'pipe', 'inherit'] })
let browser, page, base
const errors = []
const snap = async name => {
  if (output) await page.screenshot({ path: join(output, name + '.png'), fullPage: true, animations: 'disabled' })
}
const cli = createInterface({ input: child.stdout })
const at = selector => page.locator(selector)
const click = selector => at(selector).first().click()
const ready = () => at('#send:enabled').waitFor({ state: 'attached' })
const go = async hash => { await click('nav a[href="#' + hash + '"]'); await at('#' + hash).waitFor() }
const send = async (text, timeout = 15000) => {
  const last = await at('.turn').count()
  await at('#prompt').fill(text)
  await at('#prompt').press('Enter')
  await at('.turn').nth(last).waitFor({ timeout })
  await ready()
  return at('.turn').last().innerText()
}
const noOverflow = async label => {
  const result = await page.evaluate(() => Array.from(document.querySelectorAll(
    'nav a, button:not(.visually-hidden), .row, .workspace, .page, .compose-tools, .answer, dialog[open], input, select'
  )).filter(el => {
    const r = el.getBoundingClientRect()
    return r.width && (r.right > innerWidth + 1 || r.left < -1 ||
      (el.tagName !== 'INPUT' && el.scrollWidth - el.clientWidth > 3))
  }).map(el => [el.id || el.className, el.clientWidth, el.scrollWidth]))
  assert.deepEqual(result, [], label + ' ' + JSON.stringify(result))
}

try {
  const [line] = await once(cli, 'line', { signal: AbortSignal.timeout(20000) })
  base = line.match(/http:\/\/127\.0\.0\.1:\d+/)[0]
  browser = await chromium.launch({ executablePath: env.CHROME_PATH || undefined, headless: true })
  page = await browser.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce', locale: 'zh-CN' })
  await page.addInitScript(() => {
    const bad = new Set()
    window.buttonIssues = bad
    let pending = false
    new MutationObserver(() => {
      if (pending) return
      pending = true
      requestAnimationFrame(() => {
        pending = false
        for (const node of document.querySelectorAll('button, nav a, summary')) {
          if (!node.getClientRects().length) continue
          const label = node.innerText.trim()
          const extra = ['::before', '::after'].some(part =>
            !['none', 'normal', '""'].includes(getComputedStyle(node, part).content))
          const plain = node.matches('summary') ? /^[\p{L}\p{N}\s]+$/u : /^[\p{L}\s]+$/u
          if (node.querySelector('svg, img, canvas, [data-icon]') || extra || !plain.test(label)) {
            bad.add(node.id || label)
          }
        }
      })
    }).observe(document, { subtree: true, childList: true, characterData: true, attributes: true })
  })
  page.setDefaultTimeout(15000)
  page.on('pageerror', e => errors.push(e.stack || e.message))
  page.on('request', r => { if (!r.url().startsWith(base)) errors.push('outbound ' + r.url().split('?')[0]) })
  await page.goto(base)
  await ready()
  await noOverflow('桌面首屏')
  await snap('start')
  assert.deepEqual(await readdir(temp), [])
  assert.equal(await at('#send').innerText(), '发送')
  assert.ok((await at('#send').boundingBox()).width >= 92)
  await at('#choose').press('ArrowDown')
  await at('#models').waitFor()
  assert.equal(await at('#choose').getAttribute('aria-expanded'), 'true')
  assert.equal(await at('#model-list :focus').innerText(), '当前')
  await page.keyboard.press('End')
  await page.keyboard.press('Home')
  assert.equal(await at('#model-list :focus').innerText(), '当前')
  await snap('menu')
  await page.keyboard.press('Escape')
  assert.equal(await page.evaluate(() => document.activeElement.id), 'choose')
  assert.equal(await at('#motion').getAttribute('aria-pressed'), 'false')
  const signal = () => at('#wave').evaluate(el => el.toDataURL().slice(-2048))
  const fixed = await signal()
  await page.waitForTimeout(150)
  assert.equal(await signal(), fixed)
  await click('#motion')
  await page.waitForTimeout(400)
  const changed = await signal()
  assert.notEqual(changed, fixed)
  await click('#motion')
  await click('#guide')
  await page.keyboard.press('Escape')
  assert.equal(await page.evaluate(() => document.activeElement.id), 'guide')
  await click('#suggestions button')
  await at('#prompt').press('Enter')
  await at('.turn').waitFor()
  assert.match(await send('不对，是小河。'), /已记住/)
  await at('.turn').last().getByText('试着回忆').click()
  await at('.turn').nth(2).waitFor()
  await ready()
  assert.match(await at('.turn').last().innerText(), /小河/)
  await snap('turns')
  await at('.turn').last().getByText('回忆依据').click()
  await at('.plot').waitFor()
  assert.equal(await at('.plot rect').count(), 192)
  assert.match(await at('#panel-body').innerText(), /小禾/)
  await snap('trace')
  await page.keyboard.press('Escape')
  await click('#readonly')
  await send('我喜欢百合。')
  await click('#readonly')
  assert.match(await send('我喜欢什么？'), /还没有/)
  assert.match(await send('我和小林在西湖跑步。'), /记住/)
  assert.match(await send('我和阿宁在西湖散步。'), /记住/)
  assert.match(await send('小林和阿宁有什么共同点？'), /西湖/)
  await go('library')
  await at('#records .row').first().waitFor()
  await noOverflow('记忆库')
  assert.equal(await at('#records .row').count(), 3)
  await snap('library')
  // Hold one search open while submitting a new filter. Only the latter may render.
  let releaseLookup
  const held = new Promise(resolve => { releaseLookup = resolve })
  await page.route('**/api/run', async route => {
    const response = await route.fetch()
    await held
    await route.fulfill({ response })
  }, { times: 1 })
  try {
    await at('#search').fill('西湖')
    await at('#search').press('Enter')
    await at('#records .placeholder').waitFor()
    await at('#search').fill('昵称')
    await at('#search').press('Enter')
  } finally { releaseLookup() }
  await at('#count').getByText('匹配 1 条').waitFor()
  assert.match(await at('#records').innerText(), /小河/)
  await click('#records button')
  await click('#reject')
  assert.equal(await at('#records .row').count(), 1)
  await click('#records button')
  await click('#accept')
  await at('#records .empty').waitFor()
  await click('#undo')
  await click('#accept')
  await at('#home').waitFor()
  await ready()
  assert.match(await send('我的昵称是什么？'), /小河/)
  const weights = join(temp, 'memory.safetensors')
  const before = await readFile(weights)
  await go('checks')
  await snap('cases')
  await click('#run-check')
  await at('#cancel-check').waitFor()
  await click('#cancel-check')
  await at('#check-error').getByText(/已停止/).waitFor()
  await click('#run-check')
  await at('#report .ok').waitFor()
  assert.match(await at('#report').innerText(), /20 \/ 20/)
  await noOverflow('全部评测')
  await snap('checks')
  const download = page.waitForEvent('download')
  await click('#export')
  const report = JSON.parse(await readFile(await (await download).path(), 'utf8'))
  assert.equal(report.passed, report.total)
  await click('[data-key=custom]')
  await at('#lessons').fill('我喜欢围棋。')
  await at('#question').fill('我喜欢什么？')
  await at('#expected').fill('苹果')
  await click('#run-check')
  await at('#report .miss').waitFor()
  await snap('custom')
  await at('#expected').fill('围棋')
  await click('#run-check')
  await at('#report .ok').waitFor()
  assert.deepEqual(await readFile(weights), before)
  await go('extensions')
  await snap('extensions')
  await click('#connect')
  await at('[name=base]').fill('http://127.0.0.1:' + peer.address().port + '/v1')
  await at('[name=model]').fill('example-model')
  await at('[name=key]').fill('test-placeholder')
  await snap('connect')
  await click('#add-connection')
  await at('#connection').waitFor({ state: 'hidden' })
  assert.equal(await at('[name=key]').inputValue(), '')
  assert.equal(sent.length, 0)
  await at('.row').filter({ hasText: 'example-model' }).getByText('使用').click()
  await at('#prompt').fill('我的昵称是什么？')
  await click('#readonly')
  await click('#send')
  await click('#reject')
  assert.equal(sent.length, 0)
  await click('#send')
  await click('#accept')
  await at('.pair').waitFor()
  assert.match(await at('.pair').innerText(), /小河/)
  assert.match(await at('.pair').innerText(), /<b>不会执行<\/b>/)
  assert.equal(await at('.pair b').count(), 0)
  assert.deepEqual(sent, [{ path: '/v1/chat/completions',
    body: { model: 'example-model', messages: [{ role: 'user', content: '我的昵称是什么？' }] } }])
  assert.deepEqual(await readFile(weights), before)
  assert.equal(await at('#mode-label').innerText(), 'ACA 记忆')
  await snap('comparison')
  hold = true
  await click('#choose')
  await at('#model-list .choice').filter({ hasText: 'example-model' }).getByRole('button').click()
  await at('#prompt').fill('让这次请求暂停')
  await click('#send')
  const waiting = once(peer, 'request')
  await click('#accept')
  await waiting
  await click('#cancel-model')
  await at('#notice').getByText(/已停止等待/).waitFor()
  assert.equal(await at('#prompt').inputValue(), '让这次请求暂停')
  assert.deepEqual(await readFile(weights), before)
  hold = false
  await click('#dismiss')
  await click('#choose')
  await at('#model-list .choice').filter({ hasText: 'ACA 记忆' }).getByRole('button').click()
  if (env.ACA_TEST_LOCAL_GENERATION === '1') {
    await click('#choose')
    await at('#model-list .choice').filter({ hasText: '本地语言模型' }).getByRole('button').click()
    await click('#readonly')
    const reply = await send('6×7等于几？只回答数字。', 150000)
    assert.match(reply, /42/)
    await at('.turn').last().getByText('模型信息').click()
    await at('#panel-body').getByText('底座签名').waitFor()
    await snap('signature')
    await page.keyboard.press('Escape')
    assert.deepEqual(await readFile(weights), before)
    assert.equal(sent.length, 2)
  }
  await click('#settings')
  await at('#retention').selectOption('30')
  await at('#retention:enabled').waitFor()
  assert.equal(await at('#retention').inputValue(), '30')
  await snap('settings')
  await click('#release')
  await at('#release').getByText(/未驻留/).waitFor()
  await page.keyboard.press('Escape')
  assert.match(await send('我的昵称是什么？'), /小河/)
  const oldest = await at('.turn').first().elementHandle()
  for (let i = 0; i < 34; i++) {
    await at('#prompt').fill('我的昵称是什么？')
    await at('#prompt').press('Enter')
    await page.waitForFunction(() => document.querySelector('#prompt').value === '')
  }
  assert.equal(await at('.turn').count(), 32)
  assert.equal(await oldest.evaluate(node => node.isConnected), false)
  await oldest.dispose()
  assert.match(await at('.turn').last().innerText(), /小河/)
  assert.deepEqual(await readFile(weights), before)
  await click('#clear')
  await click('#accept')
  await at('#thread').waitFor({ state: 'hidden' })
  assert.equal(await at('.turn').count(), 0)
  for (const [width, height] of [[1024, 576], [1280, 720], [1366, 768], [1536, 864], [1920, 1080]]) {
    await page.setViewportSize({ width, height })
    for (const screen of ['home', 'checks', 'extensions', 'library']) {
      await go(screen)
      if (screen === 'library') await at('#records .row').first().waitFor()
      await noOverflow(screen + ' ' + width)
      if (screen === 'home') {
        assert.ok(await page.evaluate(() => document.body.scrollHeight <= innerHeight + 1), '首屏高度 ' + height)
        await click('#choose')
        await noOverflow('模型菜单 ' + width)
        const box = await at('#models').boundingBox()
        assert.ok(box.y >= 0 && box.y + box.height <= height, '模型菜单高度 ' + height)
        await page.keyboard.press('Escape')
      }
      if (width === 1280) await snap('laptop-' + screen)
    }
  }
  await go('home')
  await page.setViewportSize({ width: 1280, height: 720 })
  await send('小林和阿宁有什么共同点？')
  await noOverflow('笔记本回答')
  await snap('laptop-chat')
  await at('.turn').last().getByText('回忆依据').click()
  await at('.plot').waitFor()
  await noOverflow('笔记本回忆依据')
  await snap('laptop-trace')
  await page.keyboard.press('Escape')
  await go('extensions')
  await click('#tools-tab')
  await at('#addon-list').getByText('主动求证').waitFor()
  await noOverflow('笔记本扩展')
  await snap('laptop-tools')
  await at('#addon-list').getByRole('button', { name: '压缩 压缩权重' }).click()
  await at('#confirm-title').getByText('压缩权重').waitFor()
  await click('#reject')
  assert.deepEqual(await readFile(weights), before)
  await at('#addon-list').getByRole('button', { name: '开始求证 主动求证' }).click()
  await at('#home').waitFor()
  await ready()
  assert.match(await at('.turn').last().innerText(), /求证/)
  await click('#settings')
  await at('#panel-body').getByText('退出工作台').click()
  await click('#accept')
  await at('h1').getByText(/工作台已退出/).waitFor()
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.evaluate(() => { location.hash = 'home' })
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
  assert.deepEqual(await page.evaluate(() => [...window.buttonIssues]), [], '全部按钮保持纯文字')
  assert.deepEqual(errors, [])
  console.log('Browser passed: learn, correct, recall, trace, read only, search, forget, undo, stop, export, isolation, model, release, desktop controls.')
} catch (e) {
  if (page) { await snap('failure'); console.error(await page.locator('body').innerText(), errors) }
  throw e
} finally {
  cli.close()
  peer.close()
  if (browser) await browser.close()
  if (base) {
    try {
      const html = await (await fetch(base)).text()
      const token = html.match(/name="aca-token" content="([^"]+)"/)[1]
      await fetch(base + '/api/quit', { method: 'POST', headers: {
        'Content-Type': 'application/json', 'X-ACA-Token': token, 'X-ACA-Client': 'browser-test',
      }, body: JSON.stringify({ confirm: true }) })
    } catch {}
  }
  if (child.exitCode == null) {
    try { await once(child, 'exit', { signal: AbortSignal.timeout(5000) }) }
    catch {
      child.kill()
      if (child.exitCode == null && child.signalCode == null) {
        await once(child, 'exit', { signal: AbortSignal.timeout(5000) })
      }
    }
  }
  const target = await realpath(temp)
  assert.equal(dirname(target), await realpath(tmpdir()))
  assert.equal(basename(target), basename(temp))
  assert.match(basename(target), /^aca-ui-[a-zA-Z0-9]+$/)
  await rm(target, { recursive: true, force: true, maxRetries: 3 })
}
