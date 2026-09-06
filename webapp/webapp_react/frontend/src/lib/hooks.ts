import { useCallback, useEffect, useRef, useState } from 'react'

/** Carga asincrona con estado (loading / error / data) y recarga. `deps` controla cuando se vuelve a pedir. */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[], enabled = true) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState<boolean>(enabled)
  const [tick, setTick] = useState(0)
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    if (!enabled) {
      setLoading(false)
      return
    }
    setLoading(true)
    setError(null)
    fn()
      .then((d) => {
        if (alive.current) setData(d)
      })
      .catch((e) => {
        if (alive.current) setError(e?.message || String(e))
      })
      .finally(() => {
        if (alive.current) setLoading(false)
      })
    return () => {
      alive.current = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick, enabled])
  const reload = useCallback(() => setTick((t) => t + 1), [])
  return { data, error, loading, reload, setData }
}

export function useDebounce<T>(value: T, ms = 250): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setV(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return v
}

/** Tema oscuro/claro persistido en localStorage y aplicado como clase en <html>. */
export function useTheme() {
  const [dark, setDark] = useState<boolean>(() => document.documentElement.classList.contains('dark'))
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    try {
      localStorage.setItem('fencingly-theme', dark ? 'dark' : 'light')
    } catch {
      /* ignore */
    }
  }, [dark])
  return { dark, toggle: () => setDark((d) => !d) }
}

/** Numero animado (count-up) para KPIs. */
export function useCountUp(target: number | null | undefined, duration = 900): number {
  const [v, setV] = useState(0)
  useEffect(() => {
    if (target == null || !isFinite(target)) {
      setV(0)
      return
    }
    let raf = 0
    const t0 = performance.now()
    const from = 0
    const step = (now: number) => {
      const k = Math.min(1, (now - t0) / duration)
      const e = 1 - Math.pow(1 - k, 3)
      setV(from + (target - from) * e)
      if (k < 1) raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [target, duration])
  return v
}
