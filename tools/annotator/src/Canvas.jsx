import { useEffect, useRef, useState } from 'react'

export const colorOf = (name) => (name.startsWith('Л.') || name.startsWith('Левый') || name.startsWith('Левое') ? '#1d7fe0'
  : name.startsWith('П.') || name.startsWith('Правый') || name.startsWith('Правое') ? '#e0502c' : '#0f9b87')
const LINES = [[0,1],[0,2],[1,3],[2,4],[3,5],[4,5],[5,6],[6,7],[7,8],[8,9],[9,10],[10,11],[7,12],[7,13],[12,14],[13,15],[14,16],[15,17],
  [9,18],[9,19],[18,20],[19,21],[20,22],[21,23],[22,24],[23,25]]

// Zoomable image with draggable points. All coordinates are image pixels.
export default function Canvas({ src, width, height, points, draft, names, sel, showDraft, showLabels, onSelect, onStart, onMove }) {
  const box = useRef(null)
  const [view, setView] = useState({ k: 1, x: 0, y: 0 })
  const drag = useRef(null)

  // fit(true): the horse (box of the draft points with a margin) fills the view; fit(false): the whole frame
  const fit = (horse) => {
    const el = box.current; if (!el) return
    const P = draft.filter((p) => p[2])
    let [x0, y0, x1, y1] = [0, 0, width, height]
    if (horse && P.length > 1) {
      const xs = P.map((p) => p[0]), ys = P.map((p) => p[1]), m = 0.15 * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys))
      ;[x0, y0, x1, y1] = [Math.min(...xs) - m, Math.min(...ys) - m, Math.max(...xs) + m, Math.max(...ys) + m]
    }
    const k = Math.min(el.clientWidth / (x1 - x0), el.clientHeight / (y1 - y0))
    setView({ k, x: el.clientWidth / 2 - ((x0 + x1) / 2) * k, y: el.clientHeight / 2 - ((y0 + y1) / 2) * k })
  }
  const whole = useRef(false)
  useEffect(() => {
    whole.current = false
    const o = new ResizeObserver(() => fit(true)); o.observe(box.current); return () => o.disconnect()
  }, [src, width, height])

  useEffect(() => {
    const el = box.current
    const wheel = (e) => {
      e.preventDefault()
      const r = el.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top
      setView((v) => {
        const k = Math.min(20, Math.max(0.2, v.k * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015))))
        return { k, x: mx - ((mx - v.x) * k) / v.k, y: my - ((my - v.y) * k) / v.k }
      })
    }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => el.removeEventListener('wheel', wheel)
  }, [])

  const toImage = (e) => {
    const r = box.current.getBoundingClientRect()
    const clamp = (v, m) => Math.round(Math.min(m, Math.max(0, v)) * 10) / 10
    return [clamp((e.clientX - r.left - view.x) / view.k, width), clamp((e.clientY - r.top - view.y) / view.k, height)]
  }
  const down = (e, i) => {
    e.stopPropagation(); e.currentTarget.setPointerCapture(e.pointerId)
    if (i === null) { drag.current = { pan: true, sx: e.clientX, sy: e.clientY, vx: view.x, vy: view.y, moved: false }; return }
    onSelect(i); const [x, y] = toImage(e)
    drag.current = { i, dx: points[i][0] - x, dy: points[i][1] - y, sx: e.clientX, sy: e.clientY, moved: false }
  }
  const move = (e) => {
    const d = drag.current; if (!d) return
    if (!d.moved && Math.hypot(e.clientX - d.sx, e.clientY - d.sy) < 3) return
    if (!d.moved && !d.pan) onStart()
    d.moved = true
    if (d.pan) return setView((v) => ({ ...v, x: d.vx + e.clientX - d.sx, y: d.vy + e.clientY - d.sy }))
    const [x, y] = toImage(e)
    onMove(d.i, Math.round((x + d.dx) * 10) / 10, Math.round((y + d.dy) * 10) / 10)
  }
  const up = (e) => {
    const d = drag.current; drag.current = null
    // a click on the picture places the selected point if it has no position yet
    if (d?.pan && !d.moved && !points[sel][2]) { onStart(); onMove(sel, ...toImage(e), 2) }
  }
  const s = (p) => [view.x + p[0] * view.k, view.y + p[1] * view.k]

  return (
    <div ref={box} className="relative h-full w-full touch-none select-none overflow-hidden rounded-2xl bg-(--canvas)">
      <svg className="h-full w-full" onPointerDown={(e) => down(e, null)} onPointerMove={move} onPointerUp={up} onDoubleClick={() => { whole.current = !whole.current; fit(!whole.current) }}>
        <image href={src} x={view.x} y={view.y} width={width * view.k} height={height * view.k} />
        {LINES.map(([a, b]) => points[a][2] && points[b][2] ? (
          <line key={`${a}-${b}`} x1={s(points[a])[0]} y1={s(points[a])[1]} x2={s(points[b])[0]} y2={s(points[b])[1]} stroke="#fff" strokeOpacity="0.28" />
        ) : null)}
        {showDraft && draft.map((p, i) => p[2] && points[i][2] ? (
          <g key={i} pointerEvents="none">
            <line x1={s(p)[0]} y1={s(p)[1]} x2={s(points[i])[0]} y2={s(points[i])[1]} stroke="#ffe14d" strokeDasharray="3 3" />
            <circle cx={s(p)[0]} cy={s(p)[1]} r="3" fill="none" stroke="#ffe14d" />
          </g>
        ) : null)}
        {points.map((p, i) => {
          if (!p[2]) return null
          const [x, y] = s(p), c = colorOf(names[i].name), on = i === sel
          return (
            <g key={i} className="cursor-grab" onPointerDown={(e) => down(e, i)}>
              <circle cx={x} cy={y} r="12" fill="transparent" />
              {on && <circle cx={x} cy={y} r="11" fill="none" stroke="#fff" strokeWidth="2" />}
              <circle cx={x} cy={y} r="6" fill={p[2] === 2 ? c : 'transparent'} stroke={p[2] === 2 ? '#fff' : c} strokeWidth={p[2] === 2 ? 1.5 : 3} />
              {(showLabels || on) && (
                <text x={x + 9} y={y - 7} fontSize="12" fontWeight="700" fill="#fff" stroke="#000" strokeWidth="3" paintOrder="stroke" pointerEvents="none">
                  {on ? `${i} ${names[i].name}` : i}
                </text>
              )}
            </g>
          )
        })}
      </svg>
    </div>
  )
}
