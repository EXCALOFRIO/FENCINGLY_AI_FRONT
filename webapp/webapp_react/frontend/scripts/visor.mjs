// Construye la misma página de campañas para abrir desde el disco, sin servidor.
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { build } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const destination = resolve('../../test_output/FencingLy.html')
const result = await build({
  configFile: false,
  publicDir: false,
  plugins: [react(), tailwindcss()],
  define: { 'process.env.NODE_ENV': '"production"' },
  build: {
    write: false,
    lib: { entry: 'src/visor.tsx', formats: ['iife'], name: 'FencingLy' },
    cssCodeSplit: false,
  },
})

const files = [result].flat().flatMap(bundle => bundle.output)
const script = files.find(f => f.type === 'chunk' && f.isEntry)
const style = files.find(f => f.type === 'asset' && f.fileName.endsWith('.css'))
if (!script || !style || files.length !== 2) throw new Error('Unexpected files in offline viewer build')
const html = `<!doctype html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="color-scheme" content="dark">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; media-src blob:">
  <title>FencingLy</title>
  <style>${style.source.replace(/<\/style/gi, '<\\/style')}</style>
</head>
<body><div id="root"></div><script>${script.code.replace(/<\/script/gi, '<\\/script')}</script></body>
</html>`
await mkdir(dirname(destination), { recursive: true })
await writeFile(destination, html)
console.log(destination)
