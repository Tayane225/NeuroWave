// Typed fetch wrappers over the FastAPI service. All URLs are proxied by Vite in dev.
import type {
  CachedBer, Experiment, JobView, LearnItem, ModelDetail, ModelSummary,
  RunResult, ScenarioInfo, SimulationConfig, SystemInfo, ValidationResult,
} from '../types';

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      message = body?.detail?.message ?? body?.detail ?? message;
    } catch { /* keep default */ }
    throw new Error(typeof message === 'string' ? message : JSON.stringify(message));
  }
  return res.json() as Promise<T>;
}

function get<T>(url: string): Promise<T> { return fetch(url).then((r) => parseJson<T>(r)); }
function post<T>(url: string, body: unknown): Promise<T> {
  return fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    .then((r) => parseJson<T>(r));
}
function patch<T>(url: string, body: unknown): Promise<T> {
  return fetch(url, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    .then((r) => parseJson<T>(r));
}

export const api = {
  health: () => get<{ status: string; engine_version: string }>('/api/health'),
  systemInfo: () => get<SystemInfo>('/api/system/info'),
  scenarios: () => get<ScenarioInfo[]>('/api/scenarios'),
  validate: (config: SimulationConfig) => post<ValidationResult>('/api/simulations/validate', { config }),
  run: (body: { config: SimulationConfig; snr_db: number; n_symbols: number; seed: number; detectors: string[]; sample_count: number }) =>
    post<RunResult>('/api/simulations/run', body),
  submitSweep: (body: Record<string, unknown>) => post<JobView>('/api/sweeps/ber', body),
  submitTraining: (body: Record<string, unknown>) => post<JobView>('/api/training/jobs', body),
  getJob: (id: string, since = 0) => get<JobView>(`/api/jobs/${id}?since=${since}`),
  cancelJob: (id: string) => post<JobView>(`/api/jobs/${id}/cancel`, {}),
  jobResult: (id: string) => get<{ result_path: string; result?: any; note?: string }>(`/api/jobs/${id}/result`),
  models: () => get<ModelSummary[]>('/api/models'),
  modelDetail: (scenario: string, name: string) => get<ModelDetail>(`/api/models/${scenario}/${name}`),
  experiments: () => get<Experiment[]>('/api/experiments'),
  createExperiment: (body: Record<string, unknown>) => post<Experiment>('/api/experiments', body),
  patchExperiment: (id: string, body: Record<string, unknown>) => patch<Experiment>(`/api/experiments/${id}`, body),
  duplicateExperiment: (id: string) => post<Experiment>(`/api/experiments/${id}/duplicate`, {}),
  archiveExperiment: (id: string) => post<Experiment>(`/api/experiments/${id}/archive`, {}),
  deleteExperiment: (id: string) => fetch(`/api/experiments/${id}`, { method: 'DELETE' }).then((r) => parseJson<{ deleted: string }>(r)),
  runExperiment: (id: string, body: Record<string, unknown>) =>
    post<{ experiment: Experiment; result: RunResult }>(`/api/experiments/${id}/run`, body),
  reportUrl: (id: string) => `/api/experiments/${id}/report.md`,
  fetchReport: (id: string) => fetch(`/api/experiments/${id}/report.md`).then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.text();
  }),
  cachedBer: (scenario: string) => get<CachedBer>(`/api/results/ber/${scenario}`),
  cachedAlpha: () => get<{ source_file: string; provenance: string; result: any }>('/api/results/alpha'),
  cachedComplexity: () => get<{ source_file: string; provenance: string; result: any }>('/api/results/complexity'),
  cachedErrorPropagation: () => get<{ source_file: string; provenance: string; result: any }>('/api/results/error-propagation'),
  docsIndex: () => get<{ id: string; title: string }[]>('/api/docs/content'),
  docsItem: (key: string) => get<LearnItem>(`/api/docs/content/${key}`),
};
