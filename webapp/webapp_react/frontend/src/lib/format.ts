import { numberLabel, percentLabel, tr } from './i18n'

export const pct = (x: number | null | undefined, nd = 1) => percentLabel(x, nd)
export const num = (x: number | null | undefined, nd = 2) => numberLabel(x, nd)
export const int = (x: number | null | undefined) => numberLabel(x, 0)
export const signed = (x: number | null | undefined, nd = 1, mult = 100, unit = ' pts') => (x == null || !isFinite(x) ? tr('n/a', 'n/d') : `${x * mult >= 0 ? '+' : ''}${numberLabel(x * mult, nd)}${unit}`)

export const SIDE_ES: Record<string, string> = {
  get left() { return tr('left', 'izquierda', 'sinistra') },
  get right() { return tr('right', 'derecha', 'destra') },
  get L() { return tr('left', 'izquierda', 'sinistra') },
  get R() { return tr('right', 'derecha', 'destra') },
}

/** Paleta estable por indice (clusters, series). */
export const PALETTE = ['#06b6d4', '#a855f7', '#f59e0b', '#22c55e', '#ef4444', '#3b82f6', '#ec4899', '#84cc16', '#14b8a6', '#f97316']
export const colorAt = (i: number) => PALETTE[((i % PALETTE.length) + PALETTE.length) % PALETTE.length]

const escHtml = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

/** ¿La URL apunta a un clip de video? (los enlaces del markdown de duelo son .mp4) */
export const isVideoUrl = (url: string) => /\.(mp4|webm|mov)(\?|#|$)/i.test(url)

/**
 * Markdown en linea -> HTML seguro: enlaces `[texto](url)` (solo http(s):// o rutas /), **negrita**, `codigo`, _cursiva_.
 * Los enlaces se protegen con marcadores para que las URLs (con `_` o `*`) no se rompan con las otras reglas;
 * los que apuntan a video llevan `class="clip"` (la web los abre en el reproductor).
 */
export function mdInline(s: string): string {
  const links: string[] = []
  let t = escHtml(s).replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, (_m, label: string, url: string) => {
    const safe = /^(https?:\/\/|\/)/i.test(url) ? url : '#'
    const cls = isVideoUrl(url) ? ' class="clip"' : ''
    links.push(`<a href="${safe}" target="_blank" rel="noreferrer"${cls}>${label}</a>`)
    return `\u0000${links.length - 1}\u0000`
  })
  t = t
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`(.+?)`/g, '<code>$1</code>')
    .replace(/(^|[^\w\u0000])_([^_\n]+?)_(?!\w)/g, '$1<em>$2</em>')
  return t.replace(/\u0000(\d+)\u0000/g, (_m, i: string) => links[Number(i)])
}

/** Divide una fila de tabla markdown en celdas; si hay mas celdas que columnas (un `|` dentro de la 1a celda), las funde. */
export function splitMdRow(line: string, ncols?: number): string[] {
  let cells = line.trim().replace(/^\|/, '').replace(/\|\s*$/, '').split('|')
  if (ncols && cells.length > ncols) {
    const extra = cells.length - ncols
    cells = [cells.slice(0, extra + 1).join('|'), ...cells.slice(extra + 1)]
  }
  return cells.map((c) => c.trim())
}

const isTableStart = (lines: string[], i: number) => /^\s*\|/.test(lines[i]) && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1]) && lines[i + 1].includes('-')

/** Markdown minimo (titulos, listas, tablas, enlaces, negrita, codigo) -> HTML seguro (escapado). */
export function mdToHtml(md: string): string {
  const inline = mdInline
  const lines = md.split(/\r?\n/)
  const out: string[] = []
  let i = 0
  while (i < lines.length) {
    const l = lines[i]
    if (isTableStart(lines, i)) {
      const hcells = splitMdRow(l)
      const head = hcells.map((c) => `<th>${inline(c)}</th>`).join('')
      i += 2
      const rows: string[] = []
      while (i < lines.length && /^\s*\|/.test(lines[i])) {
        rows.push('<tr>' + splitMdRow(lines[i], hcells.length).map((c) => `<td>${inline(c)}</td>`).join('') + '</tr>')
        i++
      }
      out.push(`<div class="md-table"><table><thead><tr>${head}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`)
      continue
    }
    if (/^\s*[-*] /.test(l)) {
      const items: string[] = []
      while (i < lines.length && /^\s*[-*] /.test(lines[i])) {
        items.push(`<li>${inline(lines[i].replace(/^\s*[-*] /, ''))}</li>`)
        i++
      }
      out.push(`<ul>${items.join('')}</ul>`)
      continue
    }
    if (/^\s*\d+[.)] /.test(l)) {
      const items: string[] = []
      while (i < lines.length && /^\s*\d+[.)] /.test(lines[i])) {
        items.push(`<li>${inline(lines[i].replace(/^\s*\d+[.)] /, ''))}</li>`)
        i++
      }
      out.push(`<ol>${items.join('')}</ol>`)
      continue
    }
    if (/^\s*(-{3,}|\*{3,})\s*$/.test(l)) { out.push('<hr />'); i++; continue }
    const h = /^(#{1,4})\s+(.*)$/.exec(l)
    if (h) out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`)
    else if (/^\s*>\s?/.test(l)) out.push(`<blockquote>${inline(l.replace(/^\s*>\s?/, ''))}</blockquote>`)
    else if (l.trim()) out.push(`<p>${inline(l)}</p>`)
    i++
  }
  return out.join('\n')
}

export type MdBlock = { type: 'md'; text: string } | { type: 'table'; header: string[]; rows: string[][] }

/** Separa un markdown en bloques: tablas (ya parseadas en celdas de texto plano) y el resto (markdown). Mantiene el orden. */
export function splitMdBlocks(md: string): MdBlock[] {
  const lines = md.split(/\r?\n/)
  const blocks: MdBlock[] = []
  let buf: string[] = []
  const flush = () => { if (buf.some((x) => x.trim())) blocks.push({ type: 'md', text: buf.join('\n') }); buf = [] }
  let i = 0
  while (i < lines.length) {
    if (isTableStart(lines, i)) {
      flush()
      const header = splitMdRow(lines[i])
      i += 2
      const rows: string[][] = []
      while (i < lines.length && /^\s*\|/.test(lines[i])) { rows.push(splitMdRow(lines[i], header.length)); i++ }
      blocks.push({ type: 'table', header, rows })
      continue
    }
    buf.push(lines[i]); i++
  }
  flush()
  return blocks
}

/** Titulo del enlace de un clip: texto del enlace + el titulo (h1-h4) mas cercano por encima. */
export function clipTitleFor(a: HTMLAnchorElement): string {
  const label = (a.textContent ?? '').trim()
  let el: Element | null = a.closest('p, li, td, th, div.md-table') ?? a
  let head = ''
  while (el && !head) {
    el = el.previousElementSibling
    if (el && /^H[1-4]$/.test(el.tagName)) head = (el.textContent ?? '').trim()
  }
  return head ? `${label} · ${head}` : label
}
