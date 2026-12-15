import { byId } from './ui.js'

// This is an activity indicator. Measured unit contributions use a separate plot in trace.js.
export function createSignal() {
  const canvas = byId('wave')
  const context = canvas.getContext('2d', { alpha: true })
  const toggle = byId('motion')
  if (!context) {
    toggle.hidden = true
    canvas.parentElement.hidden = true
    return { activity() {}, dispose() {} }
  }
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const theme = getComputedStyle(document.documentElement)
  const palette = ['a', 'b', 'c', 'd', 'e'].map(key => theme.getPropertyValue('--color-signal-' + key).trim())
  let paused = reduced.matches
  let busy = false
  let visible = true
  let frame = 0
  let timer = 0
  let last = 0
  let t = 0.5
  let energy = 0
  let compact = false
  let width = 0
  let height = 0
  let points = new Float32Array(0)
  const { sin, cos, exp, PI } = Math
  const tau = 2 * PI

  function render() {
    const w = width
    const h = height
    if (!w || !h) return
    context.clearRect(0, 0, w, h)
    const tight = compact || w < 480
    const cols = compact ? 50 : Math.ceil(w / (tight ? 3.2 : 4.35))
    const rows = compact ? 10 : tight ? 34 : 55
    const size = compact ? 1.15 : tight ? 1.0 : 1.32
    const shift = sin(t * 0.72) * 0.038
    // Keep each frame's shape intact even at its tallest crest. The same five
    // floats per dot are reused until the canvas changes size.
    const length = cols * rows * 5
    if (points.length !== length) points = new Float32Array(length)
    let end = 0
    let peak = 0
    for (let j = 0; j < rows; j++) {
      const v = j / (rows - 1)
      const d = v * 2 - 1
      const depth = 0.5 + 0.5 * cos(4.35 * v - 1.9 + 0.5 * sin(t))
      const fade = 0.42 + 0.58 * depth
      const phase = tau * v
      const offset = (v - 0.5) * 0.14
      const diameter = size * (0.62 + 0.55 * depth)
      const crest = sin(phase + t * 0.5)
      const left = -0.81 * cos(d * 1.3 + t * 0.26)
      const right = 0.46 * cos(2.2 * d + t * 0.27)
      for (let i = 1; i < cols - 1; i++) {
        const u = i / (cols - 1)
        const x = 2 * u - 1
        const envelope = Math.max(0, 1 - x * x)
        const q = x + offset + shift
        const a = exp(-11 * (q + 0.27) ** 2)
        const b = exp(-14 * (q - 0.29) ** 2)
        const spine = a * left + b * right
        const fold = 0.51 * sin(q * 5.3 + phase * 0.72 + 1.25 + t * 0.41)
        const wave = 0.18 * cos(q * 8 - t * 0.68 + phase * 0.42)
        const pulse = energy > 0.001 ? energy * 0.21 * sin(q * 13 - t * 2 + phase * 0.6) : 0
        const px = u * w + envelope * w * 0.022 * sin(phase * 0.65 + x * 4.6 + t * 0.4)
        const dy = envelope * (spine + fold + wave + pulse) + 0.12 * crest * (1 - envelope) + 0.05 * cos(x * 8 - t)
        peak = Math.max(peak, Math.abs(dy))
        const light = 0.5 + 0.5 * cos(phase * 0.74 + q * 4.7 + t * 0.41 + 0.4)
        points[end++] = px
        points[end++] = dy
        points[end++] = diameter * (0.8 + 0.47 * light)
        points[end++] = Math.min(1, (0.32 + 0.65 * light) * fade * envelope * 1.25)
        points[end++] = Math.min(4, Math.floor((0.26 * depth + 0.74 * light) * 4.8))
      }
    }
    const scale = h * Math.min((compact ? 0.37 : 0.42) * (1 + 0.12 * energy), 0.45 / peak)
    let previous = -1
    for (let i = 0; i < end; i += 5) {
      const r = points[i + 2]
      const color = points[i + 4]
      if (color !== previous) context.fillStyle = palette[color]
      previous = color
      context.globalAlpha = points[i + 3]
      context.fillRect(points[i] - r / 2, h * 0.51 + scale * points[i + 1] - r / 2, r, r)
    }
  }

  function tick(now) {
    const delta = last ? Math.min(0.1, (now - last) / 1000) : 0
    last = now
    t += delta * (busy ? 2.4 : 0.44)
    energy += ((busy ? 1 : 0) - energy) * Math.min(1, delta * 6)
    render()
    timer = setTimeout(() => { frame = requestAnimationFrame(tick) }, busy ? 22 : 40)
  }

  function update() {
    clearTimeout(timer)
    cancelAnimationFrame(frame)
    last = 0
    if (!visible || document.hidden || !width || !height) return
    render()
    if (!paused && (!compact || busy)) frame = requestAnimationFrame(tick)
  }

  function resize() {
    const box = canvas.getBoundingClientRect()
    width = box.width
    height = box.height
    if (!width || !height) points = new Float32Array(0)
    compact = width < 128
    const pixelRatio = Math.min(2, devicePixelRatio || 1)
    canvas.width = Math.round(width * pixelRatio)
    canvas.height = Math.round(height * pixelRatio)
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0)
    update()
  }

  function setMotion(stop) {
    paused = stop
    const label = paused ? '播放动画' : '暂停动画'
    byId('motion-label').textContent = label
    toggle.setAttribute('aria-label', label)
    toggle.setAttribute('aria-pressed', String(!paused))
    update()
  }

  toggle.onclick = () => setMotion(!paused)
  const preference = () => setMotion(reduced.matches)
  reduced.addEventListener('change', preference)
  document.addEventListener('visibilitychange', update)
  const dimensions = new ResizeObserver(resize)
  const viewport = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update() })
  dimensions.observe(canvas)
  viewport.observe(canvas)
  setMotion(paused)
  resize()
  function activity(active) {
    if (active === busy) return
    busy = active
    if (compact && !active) energy = 0
    update()
  }
  function dispose() {
    paused = true
    visible = false
    dimensions.disconnect()
    viewport.disconnect()
    document.removeEventListener('visibilitychange', update)
    reduced.removeEventListener('change', preference)
    clearTimeout(timer)
    cancelAnimationFrame(frame)
    canvas.width = canvas.height = 0
    points = new Float32Array(0)
  }
  return { activity, dispose }
}
