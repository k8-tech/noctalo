import { useEffect, useState } from 'react'

// 'system' | 'light' | 'dark', kept in this browser
export function useTheme() {
  const [theme, setTheme] = useState(() => localStorage.getItem('theme') || 'system')
  useEffect(() => {
    localStorage.setItem('theme', theme)
    const media = matchMedia('(prefers-color-scheme: dark)')
    const apply = () => {
      const t = theme === 'dark' || (theme === 'system' && media.matches) ? 'dark' : 'light'
      document.documentElement.className = t; document.documentElement.dataset.theme = t
    }
    apply(); media.addEventListener('change', apply)
    return () => media.removeEventListener('change', apply)
  }, [theme])
  return [theme, setTheme]
}
