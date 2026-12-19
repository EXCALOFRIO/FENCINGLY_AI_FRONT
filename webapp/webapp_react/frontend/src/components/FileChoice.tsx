import { useRef, type ReactNode } from 'react'

export function FileChoice({ accept, onChoose, children, primary = false }: {
  accept: string
  onChoose: (file: File) => void
  children: ReactNode
  primary?: boolean
}) {
  const input = useRef<HTMLInputElement>(null)
  return <>
    <input type="file" ref={input} accept={accept} hidden onChange={event => {
      const file = event.target.files?.[0]
      event.target.value = ''
      if (file) onChoose(file)
    }} />
    <button type="button" className={primary ? 'btn-primary' : 'btn-ghost'} onClick={() => input.current?.click()}>{children}</button>
  </>
}
