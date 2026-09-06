/* SWR casero: cache en memoria por URL (stale-while-revalidate), deduplicacion de peticiones en vuelo y prefetch.
   Sin dependencias. Los datos del backend son estaticos durante la sesion (manifiesto/perfiles), asi que por
   defecto no se revalida al volver a montar salvo que la entrada tenga mas de `maxAge` ms. */
import { useCallback, useEffect, useState } from 'react'
import { getJSON } from './api'

interface Entry { data: unknown; at: number }
const cache = new Map<string, Entry>()
const inflight = new Map<string, Promise<unknown>>()
const controllers = new Map<string, AbortController>()
const keepAlive = new Map<string, number>()
const generations = new Map<string, number>()
const listeners = new Map<string, Set<() => void>>()
const DEFAULT_MAX_AGE = 10 * 60_000

function notify(key: string) {
  listeners.get(key)?.forEach(fn => fn())
}

function cancelUnused(key: string) {
  queueMicrotask(() => {
    if (listeners.get(key)?.size || keepAlive.get(key)) return
    controllers.get(key)?.abort()
    controllers.delete(key)
    inflight.delete(key)
  })
}
export function retainRequest(key: string) {
  keepAlive.set(key, (keepAlive.get(key) ?? 0) + 1)
  let released = false
  return () => {
    if (released) return
    released = true
    const remaining = (keepAlive.get(key) ?? 1) - 1
    if (remaining > 0) keepAlive.set(key, remaining)
    else { keepAlive.delete(key); cancelUnused(key) }
  }
}

/** Pide (o reutiliza) una URL JSON. Deduplica peticiones concurrentes a la misma URL. */
export function fetchCached<T>(url: string, force = false, maxAge = DEFAULT_MAX_AGE): Promise<T> {
  const hit = cache.get(url)
  if (hit && !force && Date.now() - hit.at < maxAge) return Promise.resolve(hit.data as T)
  const running = inflight.get(url)
  if (running) return running as Promise<T>
  const generation = generations.get(url) ?? 0
  const controller = new AbortController()
  const promise = getJSON<T>(url, controller.signal)
    .then(data => { if (!controller.signal.aborted && (generations.get(url) ?? 0) === generation) { cache.set(url, { data, at: Date.now() }); notify(url) }; return data })
    .finally(() => { if (inflight.get(url) === promise) { inflight.delete(url); controllers.delete(url) } })
  controllers.set(url, controller)
  inflight.set(url, promise)
  return promise
}

/** Precarga silenciosa (hover / seleccion en el autocompletado). Los errores se ignoran. */
export function prefetch(url: string | null | undefined) {
  if (!url) return
  const release = retainRequest(url)
  fetchCached(url).catch(() => {}).finally(release)
}

export function peek<T>(url: string): T | null {
  return (cache.get(url)?.data as T) ?? null
}

export function invalidate(prefix?: string) {
  const keys = new Set([...cache.keys(), ...inflight.keys(), ...listeners.keys()])
  for (const key of keys) if (!prefix || key.startsWith(prefix)) {
    generations.set(key, (generations.get(key) ?? 0) + 1)
    cache.delete(key)
    controllers.get(key)?.abort()
    controllers.delete(key)
    inflight.delete(key)
    notify(key)
  }
}

export interface SWRState<T> { data: T | null; error: string | null; loading: boolean; reload: () => void; stale: boolean }

/** Hook: `url` null/'' desactiva la peticion. Devuelve datos cacheados al instante y revalida si son viejos. */
export function useSWR<T>(url: string | null | undefined, maxAge = DEFAULT_MAX_AGE): SWRState<T> {
  const key = url || null
  const cached = key ? cache.get(key) : undefined
  const [state, setState] = useState<{ key: string | null; data: T | null; error: string | null; loading: boolean }>(() => ({ key, data: cached ? cached.data as T : null, error: null, loading: !!key && !cached }))
  const [refresh, setRefresh] = useState<{ key: string | null; token: number }>({ key: null, token: 0 })

  useEffect(() => {
    let active = true
    let request = 0
    if (!key) { setState({ key: null, data: null, error: null, loading: false }); return }
    const load = (force = false) => {
      const currentRequest = ++request
      const generation = generations.get(key) ?? 0
      const hit = cache.get(key)
      setState({ key, data: hit ? hit.data as T : null, error: null, loading: !hit })
      if (hit && !force && Date.now() - hit.at < maxAge) return
      fetchCached<T>(key, true, maxAge)
        .then(data => { if (active && currentRequest === request && (generations.get(key) ?? 0) === generation) setState({ key, data, error: null, loading: false }) })
        .catch(error => { if (active && currentRequest === request && (generations.get(key) ?? 0) === generation) setState({ key, data: hit ? hit.data as T : null, error: error?.message || String(error), loading: false }) })
    }
    // sincroniza si otra instancia actualiza la misma clave
    const sync = () => {
      if (!active) return
      const hit = cache.get(key)
      if (hit) setState({ key, data: hit.data as T, error: null, loading: false })
      else load(true)
    }
    const subscriptions = listeners.get(key) ?? new Set<() => void>()
    subscriptions.add(sync); listeners.set(key, subscriptions)
    load(refresh.key === key && refresh.token > 0)
    return () => { active = false; subscriptions.delete(sync); if (!subscriptions.size) listeners.delete(key); cancelUnused(key) }
  }, [key, maxAge, refresh])

  const reload = useCallback(() => setRefresh(current => ({ key, token: current.token + 1 })), [key])
  const current = state.key === key ? state : { data: cached ? cached.data as T : null, error: null, loading: !!key && !cached }
  return { data: key ? current.data : null, error: key ? current.error : null, loading: !!key && current.loading, reload, stale: !!cached && Date.now() - cached.at >= maxAge }
}
