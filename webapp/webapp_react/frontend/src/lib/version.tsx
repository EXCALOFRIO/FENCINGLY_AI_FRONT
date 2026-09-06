import { createContext, useContext, type ReactNode } from 'react'
import type { Version } from './api'
import { useSWR } from './swr'

interface Ctx { data: Version | null; error: string | null; loading: boolean; reload: () => void }
const VersionCtx = createContext<Ctx>({ data: null, error: null, loading: true, reload: () => {} })

/** Estado global de datos/modelo (GET /api/version) compartido por la cabecera y las paginas. */
export function VersionProvider({ children }: { children: ReactNode }) {
  const st = useSWR<Version>('/api/version')
  return <VersionCtx.Provider value={st}>{children}</VersionCtx.Provider>
}

export const useVersion = () => useContext(VersionCtx)
