import { useEffect, useId, useRef, useState } from 'react'
import { ArrowRight, CheckCircle2, FileArchive, Loader2, RefreshCw, ShieldCheck, Upload, X } from 'lucide-react'
import { SelectField } from './analysis/AnalysisUI'
import { numberLabel, useI18n } from '../lib/i18n'
import { useSWR } from '../lib/swr'
import { activateWorkspace, isWorkspaceState, prepareWorkspace, WORKSPACE_URL, workspaceFileIssue, type PreparedWorkspace, type UploadProgress, type WorkspaceActivation, type WorkspaceFileIssue } from '../lib/workspace'

type Phase = 'idle' | 'uploading' | 'verifying' | 'ready' | 'activating'
type Failure = WorkspaceFileIssue | 'multiple' | 'prepare' | 'activate' | null

export default function WorkspaceImporter({ onActivated, onBusyChange, activationPending, onActivationPendingChange, disabled = false }: { onActivated: (result: WorkspaceActivation) => void; onBusyChange: (busy: boolean) => void; activationPending: boolean; onActivationPendingChange: (pending: boolean) => void; disabled?: boolean }) {
  const { t } = useI18n()
  const id = useId()
  const workspace = useSWR<unknown>(WORKSPACE_URL, 0)
  const state = isWorkspaceState(workspace.data) ? workspace.data : null
  const [file, setFile] = useState<File | null>(null)
  const [phase, setPhase] = useState<Phase>('idle')
  const [progress, setProgress] = useState<UploadProgress>({ loaded: 0, total: null })
  const [prepared, setPrepared] = useState<PreparedWorkspace | null>(null)
  const [filenames, setFilenames] = useState<Record<string, string>>({})
  const [failure, setFailure] = useState<Failure>(null)
  const [sourceError, setSourceError] = useState<string | null>(null)
  const [cancelled, setCancelled] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const readyHeading = useRef<HTMLHeadingElement>(null)
  const errorNotice = useRef<HTMLDivElement>(null)
  const abort = useRef<(() => void) | null>(null)
  const request = useRef(0)
  const mounted = useRef(true)
  const busy = phase === 'uploading' || phase === 'verifying' || phase === 'activating'
  const locked = busy || disabled || activationPending
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; request.current++; abort.current?.() } }, [])
  useEffect(() => { onBusyChange(busy); return () => onBusyChange(false) }, [busy, onBusyChange])
  useEffect(() => { if (phase === 'ready' && !failure) readyHeading.current?.focus() }, [phase, failure])
  useEffect(() => { if (failure) errorNotice.current?.focus() }, [failure])

  const choose = (files: FileList | null) => {
    if (!files?.length || locked) return
    const selected = Array.from(files)
    setFailure(null); setSourceError(null); setCancelled(false); setPrepared(null); setPhase('idle')
    if (input.current) input.current.value = ''
    if (selected.length !== 1) { setFile(null); setFailure('multiple'); return }
    const next = selected[0]
    const issue = workspaceFileIssue(next)
    setFile(next); setFailure(issue)
  }
  const prepare = async () => {
    if (!file || locked) return
    const issue = workspaceFileIssue(file)
    if (issue) { setFailure(issue); return }
    const token = ++request.current
    setPhase('uploading'); setFailure(null); setSourceError(null); setCancelled(false); setPrepared(null); setProgress({ loaded: 0, total: null })
    const upload = prepareWorkspace(file, next => { if (token === request.current && mounted.current) setProgress(next) }, () => { if (token === request.current && mounted.current) setPhase('verifying') })
    abort.current = upload.abort
    try {
      const result = await upload.promise
      if (token !== request.current || !mounted.current) return
      setPrepared(result); setFilenames(names => ({ ...names, [result.import_id]: file.name })); setPhase('ready'); workspace.reload()
    } catch (error) {
      if (token !== request.current || !mounted.current) return
      setPhase('idle'); setFailure('prepare'); setSourceError(error instanceof Error ? error.message : String(error))
    } finally { if (token === request.current) abort.current = null }
  }
  const cancel = () => {
    request.current++; abort.current?.(); abort.current = null
    setPhase('idle'); setProgress({ loaded: 0, total: null }); setFailure(null); setSourceError(null); setCancelled(true); workspace.reload()
  }
  const activate = async () => {
    if (!prepared || locked) return
    setPhase('activating'); setFailure(null); setSourceError(null); onActivationPendingChange(true)
    try {
      const result = await activateWorkspace(prepared.import_id)
      onActivated(result)
    } catch (error) {
      if (!mounted.current) return
      setPhase('ready'); setFailure('activate'); setSourceError(error instanceof Error ? error.message : String(error)); workspace.reload()
    } finally { onActivationPendingChange(false) }
  }
  const recover = (importId: string) => {
    if (locked) return
    const candidate = state?.prepared.find(item => item.import_id === importId) ?? null
    setPrepared(candidate); setFile(null); setPhase(candidate ? 'ready' : 'idle'); setFailure(null); setSourceError(null); setCancelled(false)
    if (input.current) input.current.value = ''
  }
  const errorMessage = failure === 'too_large' ? t('This ZIP exceeds 1 GiB. Export a smaller data archive without node_modules; nothing was uploaded.', 'Este ZIP supera 1 GiB. Exporta un archivo de datos más pequeño, sin node_modules; no se ha subido nada.')
    : failure === 'not_zip' ? t('Choose a ZIP data archive, not an executable or another file type.', 'Elige un archivo ZIP de datos, no un ejecutable ni otro tipo de archivo.')
      : failure === 'empty' ? t('The archive is empty. Choose a non-empty ZIP.', 'El archivo está vacío. Elige un ZIP con contenido.')
        : failure === 'multiple' ? t('Choose one ZIP archive at a time.', 'Elige un solo archivo ZIP cada vez.')
          : failure === 'prepare' ? t('The workspace was not prepared. Your active workspace has not been changed. You can retry this ZIP or choose another.', 'No se ha preparado el workspace. No se ha cambiado el workspace activo. Puedes reintentar este ZIP o elegir otro.')
            : t('Activation was not confirmed. Check the current workspace below, then retry. Previous files are not deleted by this operation.', 'No se ha confirmado la activación. Comprueba el workspace actual más abajo y reintenta. Esta operación no elimina los archivos anteriores.')
  const percentage = progress.total ? Math.max(0, Math.min(100, Math.round(progress.loaded / progress.total * 100))) : null
  const sizeLabel = (bytes: number) => bytes < 1024 ? `${numberLabel(bytes, 0)} B` : bytes < 1024 ** 2 ? `${numberLabel(bytes / 1024, 2)} KiB` : `${numberLabel(bytes / 1024 ** 2, 2)} MiB`
  const knownName = prepared ? filenames[prepared.import_id] : null

  return <section className="workspace-import rounded-xl border border-zinc-200 p-4 dark:border-white/10" aria-labelledby={`${id}-title`}>
    <div className="flex items-center gap-2"><FileArchive className="h-4 w-4 text-brand-600 dark:text-brand-300" aria-hidden="true" /><h3 id={`${id}-title`} className="label">{t('Colab workspace', 'Workspace de Colab')}</h3></div>
    <p className="muted mt-2 text-xs leading-relaxed">{t('Import one ZIP with your data, FIE records, metrics and optional model. Keep node_modules out. The app transfers data; it does not run code from the archive.', 'Importa un ZIP con tus datos, registros FIE, métricas y modelo opcional. Excluye node_modules. La aplicación transfiere datos; no ejecuta código del archivo.')}</p>
    {activationPending && phase !== 'activating' && <p role="status" className="mt-3 text-xs text-brand-700 dark:text-brand-300">{t('A workspace activation is awaiting server confirmation. Import controls remain locked until it finishes.', 'Una activación de workspace espera confirmación del servidor. Los controles de importación siguen bloqueados hasta que termine.')}</p>}
    <ol className="workspace-steps mt-4" aria-label={t('Workspace import steps', 'Pasos para importar el workspace')}>
      <li aria-current={prepared ? undefined : 'step'}><span aria-hidden="true">1</span>{t('Prepare ZIP', 'Preparar ZIP')}</li>
      <li aria-current={prepared ? 'step' : undefined}><span aria-hidden="true">2</span>{t('Activate explicitly', 'Activar expresamente')}</li>
    </ol>
    <input ref={input} id={`${id}-file`} type="file" accept=".zip,application/zip,application/x-zip-compressed" className="hidden" aria-label={t('Workspace ZIP file', 'Archivo ZIP del workspace')} onChange={event => choose(event.target.files)} disabled={locked} />
    <button type="button" className="workspace-picker mt-3" aria-describedby={`${id}-limit`} disabled={locked} onClick={() => input.current?.click()} onDragOver={event => event.preventDefault()} onDrop={event => { event.preventDefault(); choose(event.dataTransfer.files) }}>
      <Upload className="h-5 w-5 shrink-0 text-brand-600 dark:text-brand-300" aria-hidden="true" /><span className="min-w-0"><span className="block text-sm font-medium">{t('Choose workspace ZIP', 'Elegir ZIP del workspace')}</span><span className="muted mt-1 block break-all text-xs">{file ? `${file.name} · ${sizeLabel(file.size)}` : t('Choose a file or drop it here', 'Elige un archivo o arrástralo aquí')}</span></span>
    </button>
    <p id={`${id}-limit`} className="muted mt-2 text-xs leading-relaxed">{t('Maximum 1 GiB (1,073,741,824 bytes). Preparing never switches the active dataset or model.', 'Máximo 1 GiB (1.073.741.824 bytes). Preparar nunca cambia el conjunto de datos ni el modelo activo.')}</p>
    {file && !prepared && <button type="button" className="btn-primary mt-3 w-full" onClick={prepare} disabled={locked || !!workspaceFileIssue(file)}><Upload className="h-4 w-4" aria-hidden="true" />{failure === 'prepare' ? t('Retry preparation', 'Reintentar preparación') : t('Prepare workspace', 'Preparar workspace')}</button>}
    {(phase === 'uploading' || phase === 'verifying') && <div className="mt-4 space-y-2">
      <div className="flex items-center gap-2 text-sm" role="status"><Loader2 className="h-4 w-4 shrink-0 animate-spin text-brand-600 dark:text-brand-300" aria-hidden="true" /><span>{phase === 'verifying' ? t('Upload complete. Verifying archive integrity and contracts…', 'Subida completada. Verificando integridad y contratos del archivo…') : t('Uploading ZIP…', 'Subiendo ZIP…')}</span></div>
      <progress className="workspace-progress" max={100} value={phase === 'uploading' && percentage !== null ? percentage : undefined} aria-label={phase === 'verifying' ? t('Archive verification in progress', 'Verificación del archivo en curso') : t('ZIP upload progress', 'Progreso de subida del ZIP')} />
      <p className="muted text-xs tabular-nums">{phase === 'verifying' ? t('Verification duration is unknown. The active workspace is unchanged.', 'No se conoce la duración de la verificación. El workspace activo no ha cambiado.') : `${sizeLabel(progress.loaded)} ${t('uploaded', 'subidos')}${percentage !== null ? ` · ${percentage}% ${t('of upload only', 'solo de la subida')}` : ''}`}</p>
      <button type="button" className="btn-ghost w-full" onClick={cancel}><X className="h-4 w-4" aria-hidden="true" />{t('Cancel request', 'Cancelar solicitud')}</button>
    </div>}
    {cancelled && <p role="status" className="muted mt-3 text-xs leading-relaxed">{t('Request cancelled. No activation was requested. If verification finishes on the server, the prepared archive can appear below.', 'Solicitud cancelada. No se ha solicitado activar nada. Si la verificación termina en el servidor, el archivo preparado puede aparecer más abajo.')}</p>}
    {failure && <div ref={errorNotice} tabIndex={-1} role="alert" className="mt-3 rounded-lg border border-amber-500/30 bg-amber-500/5 p-3 text-sm"><p>{errorMessage}</p>{sourceError && <details className="mt-2 text-xs"><summary className="cursor-pointer muted">{t('Source details', 'Detalles de la fuente')}</summary><p className="break-all muted">{sourceError}</p></details>}</div>}
    {prepared && <div className="workspace-ready mt-4">
      <div className="flex items-start gap-2"><ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-brand-600 dark:text-brand-300" aria-hidden="true" /><div className="min-w-0"><h4 ref={readyHeading} tabIndex={-1} className="text-sm font-semibold">{t('Ready for your approval', 'Listo para tu aprobación')}</h4><p className="muted mt-1 break-all text-xs">{knownName || t('Previously prepared archive', 'Archivo preparado previamente')}</p></div></div>
      <p className="mt-3 text-xs leading-relaxed">{t('Integrity and supported contracts verified — not detector accuracy. This archive stays inactive until you choose Activate workspace.', 'Integridad y contratos compatibles verificados; no la precisión del detector. Este archivo no se activa hasta que elijas Activar workspace.')}</p>
      <dl className="workspace-summary mt-3">
        <div><dt>{t('Archive records', 'Registros del archivo')}</dt><dd>{numberLabel(prepared.summary.records, 0)}</dd></div>
        <div><dt>{t('Processed clips', 'Clips procesados')}</dt><dd>{numberLabel(prepared.summary.processed_clips, 0)}</dd></div>
        <div><dt>{t('Model contract', 'Contrato del modelo')}</dt><dd>{prepared.summary.model_verified ? t('Verified', 'Verificado') : t('Not verified', 'No verificado')}</dd></div>
        <div><dt>{t('Model format', 'Formato del modelo')}</dt><dd className="break-all">{prepared.summary.model_format || t('Not supplied', 'No informado')}</dd></div>
      </dl>
      <details className="mt-2 text-xs"><summary className="cursor-pointer muted">{t('Manifest, import ID and SHA-256', 'Manifiesto, ID de importación y SHA-256')}</summary><dl className="mt-1 space-y-2 break-all"><div><dt className="muted">{t('Primary manifest', 'Manifiesto principal')}</dt><dd>{prepared.summary.primary_manifest ?? t('Not supplied', 'No informado')}</dd></div><div><dt className="muted">{t('Import ID', 'ID de importación')}</dt><dd className="font-mono">{prepared.import_id}</dd></div><div><dt className="muted">{t('Server-reported content SHA-256', 'SHA-256 del contenido informado por el servidor')}</dt><dd className="font-mono">{prepared.summary.content_sha256}</dd></div></dl></details>
      <p className="muted mt-2 text-xs leading-relaxed">{t('Activation switches data and model together, preserves the previous files, clears cached analysis and returns you to Search.', 'La activación cambia datos y modelo juntos, conserva los archivos anteriores, vacía la caché de análisis y vuelve a Buscar.')}</p>
      <button type="button" className="btn-primary mt-3 w-full" onClick={activate} disabled={locked}>{phase === 'activating' ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" /> : <ArrowRight className="h-4 w-4" aria-hidden="true" />}{phase === 'activating' ? t('Activating workspace…', 'Activando workspace…') : t('Activate workspace', 'Activar workspace')}</button>
      {phase === 'activating' && <p role="status" className="muted mt-2 text-xs">{t('Waiting for server confirmation. Do not upload another archive while activation is pending.', 'Esperando confirmación del servidor. No subas otro archivo mientras la activación esté pendiente.')}</p>}
    </div>}
    <div className="mt-4 border-t border-zinc-200 pt-3 dark:border-white/10">
      <div className="flex items-center justify-between gap-3"><span className="muted text-xs">{state ? `${t('Active generation', 'Generación activa')} · ${state.generation}` : t('Current workspace', 'Workspace actual')}</span><button type="button" className="btn-quiet shrink-0 !p-0" onClick={workspace.reload} disabled={locked || workspace.loading} aria-label={t('Refresh prepared workspaces', 'Actualizar workspaces preparados')}><RefreshCw className={`h-4 w-4 ${workspace.loading ? 'animate-spin' : ''}`} aria-hidden="true" /></button></div>
      {workspace.loading && !state && <p role="status" className="muted text-xs">{t('Checking prepared archives…', 'Comprobando archivos preparados…')}</p>}
      {(workspace.error || workspace.data !== null && !state) && <div className="mt-2 rounded-lg border border-amber-500/25 p-3" role="alert"><p className="text-xs leading-relaxed">{t('Workspace import is unavailable or its response is incompatible. Check that the portable-workspace API is running, then retry.', 'La importación de workspace no está disponible o su respuesta es incompatible. Comprueba que se ejecuta la API de workspace portable y reintenta.')}</p><button type="button" className="btn-ghost mt-2 w-full" onClick={workspace.reload} disabled={locked} aria-label={t('Retry workspace metadata', 'Reintentar metadatos del workspace')}><RefreshCw className="h-4 w-4" aria-hidden="true" />{t('Retry', 'Reintentar')}</button><details className="mt-1 text-xs"><summary className="cursor-pointer muted">{t('Source details', 'Detalles de la fuente')}</summary><p className="break-all muted">{workspace.error || 'workspace_state_contract_invalid'}</p></details></div>}
      {!!state?.prepared.length && <div className="mt-2"><SelectField label={t('Recover a prepared archive', 'Recuperar un archivo preparado')} value={state.prepared.some(item => item.import_id === prepared?.import_id) ? prepared!.import_id : ''} onChange={recover} disabled={locked}><option value="">{t('Choose an import — never auto-activates', 'Elige una importación; nunca se activa sola')}</option>{state.prepared.map(item => <option key={item.import_id} value={item.import_id}>{item.import_id} · {numberLabel(item.summary.records, 0)} {t('records', 'registros')}</option>)}</SelectField></div>}
      {state && <details className="mt-1 text-xs"><summary className="cursor-pointer muted">{t('Active workspace path', 'Ruta del workspace activo')}</summary><p className="break-all font-mono muted">{state.active_work_dir}</p></details>}
      {state && !state.prepared.length && !busy && !prepared && <p className="muted mt-2 flex items-center gap-2 text-xs"><CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />{t('No prepared archives awaiting activation.', 'No hay archivos preparados pendientes de activar.')}</p>}
    </div>
  </section>
}
