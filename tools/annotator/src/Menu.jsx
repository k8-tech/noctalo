import { Button, Drawer, Switch, ToggleButton, ToggleButtonGroup } from '@heroui/react'
import { colorOf } from './Canvas.jsx'
import NAMES from './points.json'

function Section({ title, hint, children }) {
  return (
    <section className="mb-6 flex flex-col gap-2">
      <h3 className="text-sm font-semibold text-foreground">{title}</h3>
      {hint && <p className="text-xs text-muted">{hint}</p>}
      {children}
    </section>
  )
}

function Toggle({ value, onChange, label, hint }) {
  return (
    <div>
      <Switch size="sm" isSelected={value} onChange={onChange}>
        <Switch.Content><Switch.Control><Switch.Thumb /></Switch.Control>{label}</Switch.Content>
      </Switch>
      <p className="mt-1 text-xs text-muted">{hint}</p>
    </div>
  )
}

function Segmented({ value, onChange, options }) {
  return (
    <ToggleButtonGroup size="sm" fullWidth selectionMode="single" disallowEmptySelection selectedKeys={[value]}
      onSelectionChange={(keys) => onChange([...keys][0])}>
      {options.map(([id, text]) => <ToggleButton key={id} id={id}>{text}</ToggleButton>)}
    </ToggleButtonGroup>
  )
}

function Action({ onPress, label, hint, keys, variant = 'secondary' }) {
  return (
    <div>
      <Button size="sm" fullWidth variant={variant} onPress={onPress} className="justify-between">
        {label}<span className="text-xs opacity-60">{keys}</span>
      </Button>
      <p className="mt-1 text-xs text-muted">{hint}</p>
    </div>
  )
}

const HELP = [['Тянуть точку', 'передвинуть'], ['Стрелки', 'точнее: 0,5 px, с Shift 5 px'], ['1 · 2 · 3', 'видна · скрыта · нет в кадре'],
  ['Tab', 'следующая точка'], ['D · A', 'следующий и прошлый кадр'], ['Enter', 'кадр проверен'], ['⌘Z', 'отменить'],
  ['Колесо', 'масштаб'], ['Тянуть фон', 'сдвиг'], ['Двойной клик', 'весь кадр или лошадь'], ['M', 'открыть и закрыть меню']]

export default function Menu({ isOpen, onOpenChange, batches, batch, fi, sel, points, fixed, onBatch, onFrame, onSelect, onSwap, onUndo,
  onReset, onSkip, theme, setTheme, showDraft, setShowDraft, showLabels, setShowLabels }) {
  return (
    <Drawer.Backdrop variant="transparent" isOpen={isOpen} onOpenChange={onOpenChange}>
      <Drawer.Content placement="right">
        <Drawer.Dialog className="w-80 max-w-[90vw]">
          <Drawer.CloseTrigger />
          <Drawer.Header><Drawer.Heading>Меню</Drawer.Heading></Drawer.Header>
          <Drawer.Body>
            <Section title="Кадры" hint="Партия — набор кадров на проверку. ✓ проверен, … начат, — пропущен.">
              <Segmented value={batch.name} onChange={onBatch} options={batches.map((b) => [b.name, b.name.replace('_synthetic', ' синт.')])} />
              <div className="grid grid-cols-5 gap-1">
                {batch.frames.map((f, j) => (
                  <Button key={f.draft.image} size="sm" variant={j === fi ? 'primary' : 'tertiary'} aria-label={f.draft.image} onPress={() => onFrame(j)}>
                    {f.checked?.skip ? '—' : f.checked?.done ? '✓' : f.checked ? '…' : j + 1}
                  </Button>
                ))}
              </div>
            </Section>
            <Section title="Этот кадр">
              <Action label="Отменить" keys="⌘Z" hint="Шаг назад на текущем кадре." onPress={onUndo} />
              <Action label="Вернуть точку к черновику" keys="R" hint="Выбранная точка встаёт туда, где её поставил черновик." onPress={onReset} />
              <Action label="Поменять левый и правый бок" hint="Если бока перепутаны целиком. Стороны считаются по самой лошади." onPress={onSwap} />
              <Action label="Пропустить кадр" variant="danger-soft" hint="Лошади нет или разметить нельзя: кадр не пойдёт в обучение." onPress={onSkip} />
            </Section>
            <Section title={`Точки · исправлено ${fixed.filter(Boolean).length}`} hint="Выберите точку. Если её нет на кадре, нажмите 1 и перетащите на место.">
              <ul className="text-sm">
                {NAMES.map((n, i) => (
                  <li key={i}>
                    <button type="button" onClick={() => onSelect(i)} className={`flex w-full items-center gap-2 rounded-lg px-2 py-1 text-left ${i === sel ? 'bg-default' : ''}`}>
                      <span className="inline-block size-3 shrink-0 rounded-full border-2" style={{ borderColor: colorOf(n.name), background: points[i][2] === 2 ? colorOf(n.name) : 'transparent' }} />
                      <span className="w-5 tabular-nums text-muted">{i}</span>
                      <span className={`flex-1 ${points[i][2] ? '' : 'opacity-40'}`}>{n.name}</span>
                      {fixed[i] && <span className="text-accent">●</span>}
                    </button>
                  </li>
                ))}
              </ul>
            </Section>
            <Section title="Вид">
              <Segmented value={theme} onChange={setTheme} options={[['light', 'Светлая'], ['dark', 'Тёмная'], ['system', 'Как в системе']]} />
              <Toggle value={showLabels} onChange={setShowLabels} label="Номера точек" hint="Номера рядом с точками, как на вашей схеме." />
              <Toggle value={showDraft} onChange={setShowDraft} label="Показать черновик" hint="Пунктир от исходной точки к вашей: видно, что вы исправили." />
            </Section>
            <Section title="Как работать" hint="Всё сохраняется сразу. Черновик не перезаписывается.">
              <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
                {HELP.map(([k, v]) => <div key={k} className="contents"><dt className="font-medium">{k}</dt><dd className="text-muted">{v}</dd></div>)}
              </dl>
            </Section>
          </Drawer.Body>
        </Drawer.Dialog>
      </Drawer.Content>
    </Drawer.Backdrop>
  )
}
