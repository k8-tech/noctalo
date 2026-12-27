import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Button, ToggleButton, ToggleButtonGroup } from '@heroui/react'
import Canvas, { colorOf } from './Canvas.jsx'
import Menu from './Menu.jsx'
import { useTheme } from './theme.js'
import NAMES from './points.json'

const copy = (P) => P.map((p) => [...p])
const changed = (a, b) => a[2] !== b[2] || (a[2] > 0 && Math.hypot(a[0] - b[0], a[1] - b[1]) > 0.5)
const stateOf = (frame) => ({
  points: copy((frame.checked ?? frame.draft).points), done: !!frame.checked?.done, skip: !!frame.checked?.skip,
})

export default function App() {
  const [batches, setBatches] = useState([])
  const [bi, setBi] = useState(0)
  const [fi, setFi] = useState(0)
  const [sel, setSel] = useState(0)
  const [showDraft, setShowDraft] = useState(false)
  const [showLabels, setShowLabels] = useState(true)
  const [status, setStatus] = useState('')
  const [menu, setMenu] = useState(false)
  const [theme, setTheme] = useTheme()
  const history = useRef([])
  const queue = useRef(Promise.resolve())

  useEffect(() => {
    fetch('/api/batches').then((r) => r.json()).then(setBatches).catch(() => setStatus('Сервер не отвечает'))
  }, [])

  const batch = batches[bi]
  const frame = batch?.frames[fi]
  const cur = useMemo(() => (frame ? stateOf(frame) : null), [frame])

  // every change is written to disk at once; writes go one after another so an older one never lands last
  const save = useCallback((patch) => {
    const b = batch.name, name = frame.draft.image
    const next = { ...stateOf(frame), ...patch }
    const data = { image: name, width: frame.draft.width, height: frame.draft.height, ...next }
    setBatches((all) => all.map((x, i) => (i !== bi ? x : { ...x, frames: x.frames.map((f, j) => (j !== fi ? f : { ...f, checked: data })) })))
    queue.current = queue.current.then(() => fetch(`/api/checked/${b}/${name}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }))
      .then((r) => { if (!r.ok) throw new Error(); setStatus('Сохранено') })
      .catch(() => setStatus('Не сохранилось! Проверьте, запущен ли сервер'))
  }, [batch, frame, bi, fi])

  const remember = () => { history.current.push(copy(cur.points)); if (history.current.length > 100) history.current.shift() }
  const setPoint = (i, x, y, v) => { const P = copy(cur.points); P[i] = [x, y, v ?? P[i][2]]; save({ points: P, done: false }) }
  const setVis = (v) => {
    remember()
    const P = copy(cur.points), p = P[sel]
    if (v && !p[2]) { const d = frame.draft.points[sel]; P[sel] = d[2] ? [d[0], d[1], v] : [frame.draft.width / 2, frame.draft.height / 2, v] }
    else P[sel] = v ? [p[0], p[1], v] : [0, 0, 0]
    save({ points: P, done: false })
  }
  const go = (j) => { const n = batch.frames.length; history.current = []; setFi((j + n) % n); setStatus('') }
  const finish = (skip) => { save({ done: true, skip }); if (fi < batch.frames.length - 1) go(fi + 1) }
  const undo = () => { const P = history.current.pop(); if (P) save({ points: P, done: false }) }
  const reset = () => { remember(); const P = copy(cur.points); P[sel] = [...frame.draft.points[sel]]; save({ points: P, done: false }) }
  const swap = () => {
    remember()
    const P = copy(cur.points)
    for (const [l, r] of [[1,2],[3,4],[12,13],[14,15],[16,17],[18,19],[20,21],[22,23],[24,25]]) [P[l], P[r]] = [P[r], P[l]]
    save({ points: P, done: false })
  }

  useEffect(() => {
    const key = (e) => {
      if (!cur) return
      const k = e.code
      if (k === 'KeyM' && !e.metaKey && !e.ctrlKey) { e.preventDefault(); e.stopPropagation(); return setMenu((v) => !v) }
      if (menu) return  // the menu has its own keyboard handling
      if ((e.metaKey || e.ctrlKey) && k === 'KeyZ') { e.preventDefault(); return undo() }
      if (e.metaKey || e.ctrlKey || e.altKey) return
      const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }
      if (arrows[k] && cur.points[sel][2]) {
        e.preventDefault(); e.stopPropagation(); const step = e.shiftKey ? 5 : 0.5; remember()
        const [x, y] = cur.points[sel]; return setPoint(sel, x + arrows[k][0] * step, y + arrows[k][1] * step)
      }
      const act = {
        Tab: () => setSel((s) => (s + (e.shiftKey ? 25 : 1)) % 26), KeyA: () => go(fi - 1), KeyD: () => go(fi + 1),
        Digit1: () => setVis(2), Digit2: () => setVis(1), Digit3: () => setVis(0), KeyR: reset, Enter: () => finish(false),
      }[k]
      if (act) { e.preventDefault(); e.stopPropagation(); act() }
    }
    window.addEventListener('keydown', key, true)
    return () => window.removeEventListener('keydown', key, true)
  })

  if (!cur) return <div className="p-8">{status || (batches.length ? 'Нет кадров' : 'Загрузка…')}</div>
  const doneCount = batch.frames.filter((f) => f.checked?.done).length
  const fixed = cur.points.map((p, i) => Boolean(changed(p, frame.draft.points[i])))
  const [, , vis] = cur.points[sel]

  return (
    <div className="flex h-full flex-col gap-2 bg-background p-3 text-foreground">
      <header className="flex items-center gap-3">
        <span className="font-semibold">NOCTALO</span>
        <span className="text-sm tabular-nums text-muted">кадр {fi + 1} из {batch.frames.length} · проверено {doneCount}</span>
        <span className={`text-sm ${status.startsWith('Не') ? 'text-danger' : 'text-muted'}`}>{status === 'Сохранено' ? '' : status}</span>
        <Button className="ml-auto" size="sm" variant="ghost" isIconOnly aria-label="Меню" onPress={() => setMenu(true)}>
          <svg width="18" height="18" viewBox="0 0 18 18" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M3 5h12M3 9h12M3 13h12" /></svg>
        </Button>
      </header>

      <main className="relative min-h-0 flex-1">
        <Canvas src={`/api/image/${batch.name}/${frame.draft.image}`} width={frame.draft.width} height={frame.draft.height}
          points={cur.points} draft={frame.draft.points} names={NAMES} sel={sel} showDraft={showDraft} showLabels={showLabels}
          onSelect={setSel} onStart={remember} onMove={setPoint} />
        <div className="absolute left-3 top-3 flex flex-wrap items-center gap-2 rounded-2xl bg-surface/90 py-1 pl-3 pr-1 shadow-surface">
          <span className="inline-block size-2.5 rounded-full" style={{ background: colorOf(NAMES[sel].name) }} />
          <span className="text-sm">{sel} · {NAMES[sel].name}</span>
          <ToggleButtonGroup size="sm" selectionMode="single" disallowEmptySelection selectedKeys={[String(vis)]}
            onSelectionChange={(keys) => setVis(Number([...keys][0]))}>
            <ToggleButton id="2">Видна</ToggleButton>
            <ToggleButton id="1">Скрыта</ToggleButton>
            <ToggleButton id="0">Нет</ToggleButton>
          </ToggleButtonGroup>
        </div>
      </main>

      <footer className="flex items-center justify-center gap-2">
        <Button variant="ghost" isIconOnly aria-label="Прошлый кадр" onPress={() => go(fi - 1)}>←</Button>
        <Button className="min-w-40" onPress={() => finish(false)}>{cur.done ? 'Проверено ✓' : 'Готово'}</Button>
        <Button variant="ghost" isIconOnly aria-label="Следующий кадр" onPress={() => go(fi + 1)}>→</Button>
      </footer>

      <Menu isOpen={menu} onOpenChange={setMenu} batches={batches} batch={batch} fi={fi} sel={sel} points={cur.points} fixed={fixed}
        onBatch={(name) => { setBi(batches.findIndex((b) => b.name === name)); setFi(0); history.current = [] }}
        onFrame={go} onSelect={setSel} onSwap={swap} onUndo={undo} onReset={reset} onSkip={() => { finish(true); setMenu(false) }}
        theme={theme} setTheme={setTheme} showDraft={showDraft} setShowDraft={setShowDraft} showLabels={showLabels} setShowLabels={setShowLabels} />
    </div>
  )
}
