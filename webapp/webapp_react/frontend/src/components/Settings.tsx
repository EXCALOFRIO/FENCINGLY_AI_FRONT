import { useEffect, useId, useRef, useState } from 'react'
import { Cpu, Database, ExternalLink, FileArchive, Languages, Loader2, Moon, Sun, Upload, CheckCircle2, Circle, ShieldCheck } from 'lucide-react'
import { ErrorBox, Sheet } from './ui'
import { api, uploadFile, type ModelResponse } from '../lib/api'
import { useTheme } from '../lib/hooks'
import { useVersion } from '../lib/version'
import { countLabel, countValue, dateLabel } from '../lib/evidence'
import { invalidate, useSWR } from '../lib/swr'
import { countedLabel, LANGUAGE_NAMES, LOCALES, monthYearLabel, numberLabel, useI18n } from '../lib/i18n'
import type { WorkspaceActivation } from '../lib/workspace'
import WorkspaceImporter from './WorkspaceImporter'

/**
 * Hoja 'Ajustes' (engranaje arriba a la derecha). Aqui vive todo lo que NO es el flujo principal:
 * Modelo (subir / cargar bundle, estado), Datos (version, datos hasta, ficheros), tema y enlace a /docs.
 */
export default function Settings({ open, onClose, section, onWorkspaceActivated, activationPending, onActivationPendingChange }: { open: boolean; onClose: () => void; section?: string | null; onWorkspaceActivated: (result: WorkspaceActivation) => void; activationPending: boolean; onActivationPendingChange: (pending: boolean) => void }) {
  const { t, locale, persistent, setLocale } = useI18n()
  const id = useId()
  const { data: v, error: versionError, reload } = useVersion()
  const { dark, toggle } = useTheme()
  const [busy, setBusy] = useState(false)
  const [workspaceBusy, setWorkspaceBusy] = useState(false)
  const [modelChecking, setModelChecking] = useState(false)
  const modelState = useSWR<ModelResponse>(open ? '/api/model' : null, 0)
  const activeModel = modelState.data ?? v?.model
  const modelLocked = busy || workspaceBusy || activationPending
  const [prog, setProg] = useState(0)
  const [err, setErr] = useState<string | null>(null)
  const [ok, setOk] = useState<ModelResponse | null>(null)
  const [path, setPath] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)
  const modelRef = useRef<HTMLDivElement>(null)
  const dataRef = useRef<HTMLDivElement>(null)
  const workspaceRef = useRef<HTMLDivElement>(null)
  const abortRef = useRef<(() => void) | null>(null)
  useEffect(() => () => { abortRef.current?.() }, [])
  useEffect(() => {
    if (!open || !section) return
    const timer = setTimeout(() => (section === 'datos' ? dataRef : section === 'workspace' ? workspaceRef : modelRef).current?.scrollIntoView({ block: 'start' }), 60)
    return () => clearTimeout(timer)
  }, [open, section])

  const done = (response: ModelResponse) => {
    if (response.error || !response.loaded) { setErr(response.error || 'model_bundle_not_loaded'); return }
    setOk(response); invalidate('/api/')
  }
  const onUpload = (file: File | undefined) => {
    if (!file || modelLocked) return
    setBusy(true); setErr(null); setOk(null); setProg(0); setModelChecking(false)
    if (inputRef.current) inputRef.current.value = ''
    const request = uploadFile<ModelResponse>('/api/bundle', file, setProg, () => setModelChecking(true))
    abortRef.current = request.abort
    request.promise.then(done).catch(error => setErr(error.message || String(error))).finally(() => { setBusy(false); abortRef.current = null })
  }
  const onPath = () => {
    if (!path.trim() || modelLocked) return
    setBusy(true); setErr(null); setOk(null); setModelChecking(true)
    api.bundlePath(path.trim()).then(done).catch(error => setErr(error.message || String(error))).finally(() => setBusy(false))
  }
  const meta = (activeModel?.meta ?? {}) as Record<string, any>
  const portable = modelState.data?.portable_verification
  const portablePassed = activeModel?.loaded === true && portable?.status === 'passed_local_cpu_conformance'
  const evalTest = meta.eval_test as Record<string, any> | undefined
  const until = v?.data_until
  const untilLabel = monthYearLabel(until?.year, until?.month)
  return (
    <Sheet open={open} onClose={onClose} title={t('Settings', 'Ajustes')}>
      <div className="space-y-7 text-sm">
        <section className="card-pad border-t-2 border-t-brand-500/60" aria-labelledby={`${id}-language-title`}>
          <h3 id={`${id}-language-title`} className="label flex items-center gap-2"><Languages className="h-4 w-4 text-brand-600 dark:text-brand-300" aria-hidden="true" />{t('Interface language', 'Idioma de la interfaz', 'Lingua dell’interfaccia')}</h3>
          <fieldset className="locale-control mt-4" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))' }} aria-describedby={`${id}-language-note`}>
            <legend className="sr-only">{t('Language', 'Idioma', 'Lingua')}</legend>
            {LOCALES.map(language => <label key={language} className={`min-w-0 flex-col !gap-2 !px-2 !py-3 text-center font-medium ${locale === language ? 'active' : ''}`}>
              <input type="radio" name={`${id}-interface-language`} value={language} checked={locale === language} onChange={() => setLocale(language)} style={{ accentColor: 'var(--focus-color)' }} />
              <span lang={language} translate="no">{LANGUAGE_NAMES[language]}</span>
            </label>)}
          </fieldset>
          <p id={`${id}-language-note`} className="muted mt-3 text-xs leading-relaxed" role="status">{persistent
            ? t('Saved on this device and synchronized across open tabs. PDF reports stay in Spanish.', 'Guardado en este dispositivo y sincronizado entre pestañas. Los informes PDF siguen en español.', 'Salvata su questo dispositivo e sincronizzata fra le schede aperte. I report PDF restano in spagnolo.')
            : t('Your browser blocked local storage. The language is selected for this session only. PDF reports stay in Spanish.', 'El navegador ha bloqueado el almacenamiento local. El idioma se aplica solo a esta sesión. Los informes PDF siguen en español.', 'Il browser ha bloccato l’archiviazione locale. La lingua è selezionata solo per questa sessione. I report PDF restano in spagnolo.')}</p>
          <p className="muted mt-2 text-xs leading-relaxed">{t('Original FIE documents and source metadata keep their published wording.', 'Los documentos originales de FIE y los metadatos de la fuente conservan su redacción publicada.', 'I documenti originali FIE e i metadati della fonte mantengono il testo pubblicato.')}</p>
        </section>
        <div ref={workspaceRef} className="scroll-mt-4"><WorkspaceImporter onActivated={onWorkspaceActivated} onBusyChange={setWorkspaceBusy} disabled={busy} activationPending={activationPending} onActivationPendingChange={onActivationPendingChange} /></div>
        {versionError && <ErrorBox error={versionError} onRetry={reload} />}
        {/* ------------------------------------------------------------ modelo */}
        <section ref={modelRef} className="card-pad scroll-mt-4" aria-labelledby={`${id}-model-title`}>
          <h3 id={`${id}-model-title`} className="label flex items-center gap-2"><Cpu className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />{t('Model', 'Modelo')}</h3>
          <div className="mt-2 flex items-center gap-2">{activeModel?.loaded ? <CheckCircle2 className="h-4 w-4 shrink-0 text-brand-500" strokeWidth={1.75} aria-hidden="true" /> : <Circle className="h-4 w-4 shrink-0 text-zinc-400" strokeWidth={1.75} aria-hidden="true" />}<span className="font-medium">{activeModel ? activeModel.loaded ? t('Loaded', 'Cargado') : t('No model loaded', 'Sin modelo cargado') : t('Loading…', 'Cargando…')}</span>{activeModel?.loaded && <span className="muted truncate text-xs">{activeModel.bundle?.split(/[\\/]/).pop()}</span>}</div>
          {modelState.error && <div className="mt-2"><ErrorBox error={modelState.error} onRetry={modelState.reload} /></div>}
          {(activeModel?.loaded || portable) && <div className="mt-3 rounded-lg border border-cyan-600/20 p-3 text-xs" data-portable-status={portable?.status || 'not_supplied'}><span className="flex items-center gap-2 font-medium"><ShieldCheck className="h-4 w-4 shrink-0 text-cyan-700 dark:text-cyan-300" aria-hidden="true" />{portablePassed ? t('Portable checkpoint · CPU conformance passed', 'Checkpoint portable · conformidad CPU superada') : t('Checkpoint · portable conformance not confirmed', 'Checkpoint · conformidad portable no confirmada')}</span><p className="muted mt-2 leading-relaxed">{t('Portability checks verify supported model contracts on the local CPU, not detector accuracy, real-world reliability or per-clip confidence.', 'Las comprobaciones de portabilidad verifican contratos compatibles del modelo en la CPU local; no la precisión del detector, la fiabilidad en uso real ni la confianza por clip.')}</p><details className="mt-1"><summary className="cursor-pointer muted">{t('Portable verification source', 'Fuente de la verificación portable')}</summary><p className="break-all font-mono muted">{portable?.status || t('Not supplied by GET /api/model', 'No informado por GET /api/model')}</p></details></div>}
          {activeModel?.loaded && <dl className="mt-2 space-y-1 text-xs"><Row k={t('Created', 'Creado')} v={dateLabel(String(meta.created ?? ''))} /><Row k={t('Features / d', 'Rasgos / d')} v={`${countLabel(activeModel.n_features ?? meta.n_features)} / ${countLabel(meta.d)}`} />{evalTest && <div><dt className="sr-only">{t('Evaluation', 'Evaluación')}</dt><dd><details className="pt-1"><summary className="cursor-pointer font-medium">{t('Internal retrospective evaluation', 'Evaluación interna retrospectiva')}</summary><p className="muted mt-1">{typeof evalTest.acc === 'number' && Number.isFinite(evalTest.acc) && evalTest.acc >= 0 && evalTest.acc <= 1 && countValue(evalTest.n) ? `${numberLabel(evalTest.acc, 1, { style: 'percent', minimumFractionDigits: 1 })} · n = ${countLabel(evalTest.n)}. ` : `${t('Result or sample size unavailable.', 'Resultado o tamaño de muestra no disponible.')} `}{t('This is not validated real-world accuracy or per-clip confidence.', 'No es precisión validada en uso real ni confianza por clip.')}</p></details></dd></div>}</dl>}
          {activeModel && !activeModel.loaded && activeModel.error && <details className="mt-2 text-xs"><summary className="cursor-pointer muted">{t('Model source details', 'Detalles de la fuente del modelo')}</summary><p className="break-words muted">{activeModel.error}</p></details>}
          <div role="button" tabIndex={modelLocked ? -1 : 0} aria-label={t('Choose model file', 'Elegir archivo del modelo')} aria-describedby={`${id}-model-limit`} aria-disabled={modelLocked} onKeyDown={event => { if (!modelLocked && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); inputRef.current?.click() } }} onDragOver={event => event.preventDefault()} onDrop={event => { event.preventDefault(); onUpload(event.dataTransfer.files?.[0]) }} onClick={() => !modelLocked && inputRef.current?.click()} className="mt-3 flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-zinc-300 p-5 text-center transition-colors hover:border-brand-500 dark:border-white/20">
            <input ref={inputRef} type="file" accept=".zip,application/zip" className="hidden" aria-label={t('Model ZIP file', 'Archivo ZIP del modelo')} disabled={modelLocked} onChange={event => onUpload(event.target.files?.[0])} />{busy ? <Loader2 className="h-6 w-6 animate-spin text-brand-500" strokeWidth={1.5} aria-hidden="true" /> : <FileArchive className="h-6 w-6 text-zinc-400" strokeWidth={1.5} aria-hidden="true" />}<div className="mt-2 text-sm font-medium" role={busy ? 'status' : undefined}>{busy ? modelChecking ? t('Checking model…', 'Comprobando modelo…') : `${t('Uploading', 'Subiendo')}… ${numberLabel(prog, 0, { style: 'percent' })}` : t('Upload model_bundle.zip', 'Subir model_bundle.zip')}</div><div className="muted mt-1 text-xs">{t('Model-only upload: activates after verification. A failed import preserves the previous model.', 'Subida solo de modelo: se activa tras verificarlo. Si la importación falla, se conserva el modelo anterior.')}</div>
          </div>
          <p id={`${id}-model-limit`} className="muted mt-2 text-xs leading-relaxed">{t('Model ZIP limit: 128 MiB (134,217,728 bytes).', 'Límite del ZIP del modelo: 128 MiB (134.217.728 bytes).', 'Limite ZIP del modello: 128 MiB (134.217.728 byte).')}</p>
          {busy && <progress className="workspace-progress mt-3" max={1} value={modelChecking ? undefined : prog} aria-label={modelChecking ? t('Model verification in progress', 'Verificación del modelo en curso', 'Verifica del modello in corso') : t('Model upload progress', 'Progreso de subida del modelo', 'Avanzamento del caricamento del modello')} />}
          <div className="mt-2 flex gap-2"><input className="input !w-0 flex-1" aria-label={t('Local path to model file', 'Ruta local al archivo del modelo')} placeholder={t('Or a local path to the ZIP…', 'O una ruta local al ZIP…')} value={path} onChange={event => setPath(event.target.value)} disabled={modelLocked} /><button type="button" className="btn-ghost shrink-0 whitespace-nowrap text-xs" onClick={onPath} disabled={modelLocked || !path.trim()}><Upload className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />{t('Load', 'Cargar')}</button></div>
          {err && <div className="mt-3"><p className="muted mb-2 text-xs">{activeModel?.loaded ? t('The model import failed. The previous model remains active; choose the file again to retry.', 'La importación del modelo ha fallado. El modelo anterior sigue activo; vuelve a elegir el archivo para reintentar.') : t('The model import failed; no model has been activated. Choose the file again to retry.', 'La importación del modelo ha fallado; no se ha activado ningún modelo. Vuelve a elegir el archivo para reintentar.')}</p><ErrorBox error={err} /></div>}{ok && <p className="mt-2 text-xs text-brand-700 dark:text-brand-300" role="status">{`${t('Model loaded', 'Modelo cargado')} · ${ok.bundle?.split(/[\\/]/).pop() || ''}`}</p>}
        </section>

        {/* ------------------------------------------------------------ datos */}
        <section ref={dataRef} className="card-pad scroll-mt-4" aria-labelledby={`${id}-data-title`}>
          <h3 id={`${id}-data-title`} className="label flex items-center gap-2"><Database className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />{t('Data', 'Datos')}</h3>
          {v ? <dl className="mt-3 space-y-1 text-xs">
            <Row k={t('Data through', 'Datos hasta')} v={untilLabel} />
            <Row k={t('Clips', 'Clips')} v={`${countLabel(v.manifest?.n_clips)} · ${countedLabel(countValue(v.manifest?.n_fencers), { en: 'fencer', es: 'tirador', it: 'schermidore' }, { en: 'fencers', es: 'tiradores', it: 'schermidori' })} · ${countedLabel(countValue(v.manifest?.n_tournaments), { en: 'tournament', es: 'torneo', it: 'torneo' }, { en: 'tournaments', es: 'torneos', it: 'tornei' })}`} />
            <Row k={t('Years', 'Años')} v={`${v.manifest?.year_min ?? t('n/a', 'n/d')} – ${v.manifest?.year_max ?? t('n/a', 'n/d')}`} />
            <Row k={t('Clips with poses', 'Clips con poses')} v={`${countLabel(v.processed?.n_ok)} · ${countedLabel(countValue(v.taxonomy?.n_types), { en: 'estimated type', es: 'tipo estimado', it: 'tipo stimato' }, { en: 'estimated types', es: 'tipos estimados', it: 'tipi stimati' })}`} />
            <Row k={t('Work directory', 'Directorio de trabajo')} v={v.work_dir} mono />
            <Row k={t('Local clips', 'Clips locales')} v={v.clips_dirs.map(directory => directory.split(/[\\/]/).slice(-2).join('/')).join(', ') || '—'} mono />
            <Row k="FIE" v={v.fie_enabled ? t('Enabled', 'Activo') : t('Disabled', 'Desactivado')} />
            <Row k="API" v={`v${v.api_version} · ${numberLabel(Math.round(v.uptime_s / 60), 0)} min`} />
          </dl> : <div className="mt-2 space-y-2"><div className="skeleton h-3 w-2/3" /><div className="skeleton h-3 w-1/2" /></div>}
          {v?.generated_files.length ? <details className="mt-2 text-xs"><summary className="cursor-pointer muted">{countedLabel(v.generated_files.length, { en: 'generated file', es: 'fichero generado', it: 'file generato' }, { en: 'generated files', es: 'ficheros generados', it: 'file generati' })} (PDF, PNG, JSON)</summary><ul className="mt-1 max-h-40 space-y-0.5 overflow-auto">{v.generated_files.map(file => <li key={file}><a className="inline-flex min-h-11 items-center break-all text-brand-700 hover:underline dark:text-brand-300" href={`/files/${file}`} target="_blank" rel="noreferrer">{file}</a></li>)}</ul></details> : null}
          {v?.footer && <details className="mt-2 text-xs"><summary className="cursor-pointer muted">{t('Original dataset version note', 'Nota original de versión del conjunto')}</summary><p className="muted break-words" translate="no">{v.footer}</p></details>}
        </section>

        {/* ------------------------------------------------------------ apariencia + docs */}
        <section className="card-pad"><div className="flex items-center justify-between gap-3"><span className="label">{t('Theme', 'Tema')}</span><button type="button" className="btn-ghost text-xs" onClick={toggle} aria-label={t('Change theme', 'Cambiar tema')}>{dark ? <Sun className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" /> : <Moon className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />}{dark ? t('Light', 'Claro') : t('Dark', 'Oscuro')}</button></div><div className="mt-4 flex items-center justify-between"><span className="label">API</span><a className="btn-ghost text-xs" href="/docs" target="_blank" rel="noreferrer"><ExternalLink className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />{t('API documentation', 'Documentación de API')}</a></div></section>
      </div>
    </Sheet>
  )
}

function Row({ k, v, mono = false }: { k: string; v?: string | null; mono?: boolean }) {
  const { t } = useI18n()
  return <div className="flex justify-between gap-3 py-1"><dt className="shrink-0 muted">{k}</dt><dd className={`min-w-0 break-words text-right ${mono ? 'break-all font-mono text-xs' : ''}`} title={v ?? undefined}>{v ?? t('n/a', 'n/d')}</dd></div>
}
