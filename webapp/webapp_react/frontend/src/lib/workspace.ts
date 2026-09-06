import { ApiError, postJSON } from './api'

export const WORKSPACE_URL = '/api/workspace'
export const MAX_WORKSPACE_BYTES = 1024 ** 3
export const WORKSPACE_VERIFICATION_SCOPE = 'verified_integrity_and_contract_not_detector_accuracy'

export interface WorkspaceSummary {
  records: number
  processed_clips: number
  model_verified: boolean
  model_format: string | number | null
  primary_manifest: string | null
  content_sha256: string
  scope: typeof WORKSPACE_VERIFICATION_SCOPE
  [extra: string]: unknown
}
export interface PreparedWorkspace { import_id: string; summary: WorkspaceSummary }
export interface WorkspaceReady extends PreparedWorkspace { status: 'ready'; active_workspace_unchanged: true }
export interface WorkspaceState { generation: string | number; active_work_dir: string; prepared: PreparedWorkspace[] }
export interface WorkspaceActivation { status: 'active'; generation: string | number; summary: WorkspaceSummary; previous_data_preserved: boolean }
export interface UploadProgress { loaded: number; total: number | null }
export type WorkspaceFileIssue = 'too_large' | 'not_zip' | 'empty'

export function workspaceFileIssue(file: Pick<File, 'name' | 'size'>): WorkspaceFileIssue | null {
  if (file.size > MAX_WORKSPACE_BYTES) return 'too_large'
  if (!Number.isFinite(file.size) || file.size <= 0) return 'empty'
  if (!/\.zip$/i.test(file.name)) return 'not_zip'
  return null
}

function record(value: unknown): value is Record<string, unknown> { return !!value && typeof value === 'object' && !Array.isArray(value) }
function count(value: unknown): boolean { return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 }
function generation(value: unknown): boolean { return count(value) || typeof value === 'string' && value.trim().length > 0 }
export function isWorkspaceSummary(value: unknown): value is WorkspaceSummary {
  return record(value) && count(value.records) && count(value.processed_clips) && typeof value.model_verified === 'boolean'
    && (value.model_format === null || typeof value.model_format === 'string' || count(value.model_format) && Number(value.model_format) > 0) && (value.primary_manifest === null || typeof value.primary_manifest === 'string')
    && typeof value.content_sha256 === 'string' && /^[a-f0-9]{64}$/i.test(value.content_sha256) && value.scope === WORKSPACE_VERIFICATION_SCOPE
}
export function isPreparedWorkspace(value: unknown): value is PreparedWorkspace { return record(value) && typeof value.import_id === 'string' && value.import_id.trim().length > 0 && isWorkspaceSummary(value.summary) }
export function isWorkspaceState(value: unknown): value is WorkspaceState { return record(value) && generation(value.generation) && typeof value.active_work_dir === 'string' && Array.isArray(value.prepared) && value.prepared.every(isPreparedWorkspace) }
export function isWorkspaceReady(value: unknown): value is WorkspaceReady { return isPreparedWorkspace(value) && record(value) && value.status === 'ready' && value.active_workspace_unchanged === true }

function sourceError(value: unknown, fallback: string): string {
  if (!record(value)) return fallback
  const detail = value.error ?? value.detail
  if (typeof detail === 'string') return detail
  if (record(detail) && typeof detail.message === 'string') return detail.message
  return detail ? JSON.stringify(detail) : fallback
}

export function prepareWorkspace(file: File, onProgress?: (progress: UploadProgress) => void, onUploaded?: () => void): { promise: Promise<WorkspaceReady>; abort: () => void } {
  const issue = workspaceFileIssue(file)
  if (issue) return { promise: Promise.reject(new ApiError(issue === 'too_large' ? 413 : 400, `workspace_${issue}`)), abort: () => {} }
  const xhr = new XMLHttpRequest()
  const promise = new Promise<WorkspaceReady>((resolve, reject) => {
    xhr.open('POST', WORKSPACE_URL)
    xhr.responseType = 'json'
    xhr.setRequestHeader('Content-Type', 'application/octet-stream')
    xhr.setRequestHeader('Accept', 'application/json')
    xhr.upload.onprogress = event => onProgress?.({ loaded: event.loaded, total: event.lengthComputable && event.total > 0 ? event.total : null })
    xhr.upload.onload = () => onUploaded?.()
    xhr.onerror = () => reject(new ApiError(0, 'workspace_network_error'))
    xhr.onabort = () => reject(new ApiError(0, 'workspace_request_cancelled'))
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) reject(new ApiError(xhr.status, sourceError(xhr.response, `HTTP ${xhr.status}`), xhr.response))
      else if (!isWorkspaceReady(xhr.response)) reject(new ApiError(502, 'workspace_ready_contract_invalid', xhr.response))
      else resolve(xhr.response)
    }
    xhr.send(file)
  })
  return { promise, abort: () => xhr.abort() }
}

export async function activateWorkspace(importId: string): Promise<WorkspaceActivation> {
  if (!importId.trim()) throw new ApiError(400, 'workspace_import_id_missing')
  const response = await postJSON<WorkspaceActivation>(`${WORKSPACE_URL}/${encodeURIComponent(importId)}/activate`, {})
  if (!record(response) || response.status !== 'active' || !generation(response.generation)) throw new ApiError(502, 'workspace_activation_not_confirmed', response)
  return response
}
