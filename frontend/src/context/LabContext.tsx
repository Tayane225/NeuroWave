// Global laboratory state: the single SimulationConfig shared by the Studio
// canvas and the Designer form, the last live run, validation, workflow,
// selected sample, detectors, models/scenarios and theme. Hooks call the
// backend API; this module owns the state, components own the rendering.

import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type {
  LearnLevel, ModelSummary, RunResult, ScenarioInfo, SimulationConfig,
  SystemInfo, ValidationResult, WorkflowGraph, WorkspaceId,
} from '../types';
import { DEFAULT_CONFIG } from '../types';

interface LabState {
  workspace: WorkspaceId;
  navigate: (w: WorkspaceId) => void;
  config: SimulationConfig;
  setConfig: (c: SimulationConfig) => void;
  updateConfig: (patch: Partial<SimulationConfig>) => void;
  validation: ValidationResult | null;
  revalidate: () => void;
  run: RunResult | null;
  running: boolean;
  runError: string | null;
  doRun: (opts: { snr_db: number; n_symbols: number; seed: number; detectors: string[] }) => Promise<RunResult | null>;
  applyRun: (r: RunResult | null) => void;
  refreshModels: () => void;
  runParams: { snr_db: number; n_symbols: number; seed: number };
  setRunParams: (p: Partial<{ snr_db: number; n_symbols: number; seed: number }>) => void;
  detectors: string[];
  setDetectors: (d: string[]) => void;
  workflow: WorkflowGraph | null;
  setWorkflow: (w: WorkflowGraph) => void;
  selectedSample: number;
  setSelectedSample: (i: number) => void;
  systemInfo: SystemInfo | null;
  scenarios: ScenarioInfo[];
  applyScenario: (key: string) => void;
  models: ModelSummary[];
  backendOk: boolean | null;
  theme: 'dark' | 'light';
  toggleTheme: () => void;
  learnLevel: LearnLevel;
  setLearnLevel: (l: LearnLevel) => void;
  helpTopic: string | null;
  openHelp: (topic: string) => void;
  lastJob: { id: string; kind: string; status: string } | null;
  setLastJob: (j: { id: string; kind: string; status: string } | null) => void;
}

const Ctx = createContext<LabState | null>(null);

export function useLab(): LabState {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error('useLab outside LabProvider');
  return ctx;
}

export function LabProvider({ children }: { children: React.ReactNode }) {
  const [workspace, setWorkspace] = useState<WorkspaceId>('overview');
  const [config, setConfig] = useState<SimulationConfig>(DEFAULT_CONFIG);
  const [validation, setValidation] = useState<ValidationResult | null>(null);
  const [run, setRun] = useState<RunResult | null>(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [runParams, setRunParamsState] = useState({ snr_db: 30, n_symbols: 20000, seed: 0 });
  const [detectors, setDetectors] = useState<string[]>(['sic']);
  const [workflow, setWorkflow] = useState<WorkflowGraph | null>(null);
  const [selectedSample, setSelectedSample] = useState(0);
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioInfo[]>([]);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [backendOk, setBackendOk] = useState<boolean | null>(null);
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [learnLevel, setLearnLevel] = useState<LearnLevel>('intermediate');
  const [helpTopic, setHelpTopic] = useState<string | null>(null);
  const [lastJob, setLastJob] = useState<{ id: string; kind: string; status: string } | null>(null);
  const validateTimer = useRef<number | null>(null);

  const revalidate = useCallback(() => {
    if (validateTimer.current) window.clearTimeout(validateTimer.current);
    validateTimer.current = window.setTimeout(() => {
      api.validate(config).then(setValidation).catch(() => setValidation(null));
    }, 250);
  }, [config]);

  useEffect(() => { revalidate(); }, [revalidate]);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
  }, [theme]);

  useEffect(() => {
    api.health().then(() => setBackendOk(true)).catch(() => setBackendOk(false));
    api.systemInfo().then(setSystemInfo).catch(() => undefined);
    api.scenarios().then(setScenarios).catch(() => undefined);
    api.models().then(setModels).catch(() => undefined);
  }, []);

  const updateConfig = useCallback((patch: Partial<SimulationConfig>) => {
    setConfig((c) => ({ ...c, ...patch }));
  }, []);

  const setRunParams = useCallback((p: Partial<{ snr_db: number; n_symbols: number; seed: number }>) => {
    setRunParamsState((prev) => ({ ...prev, ...p }));
  }, []);

  const doRun = useCallback(async (opts: { snr_db: number; n_symbols: number; seed: number; detectors: string[] }) => {
    setRunning(true);
    setRunError(null);
    try {
      const res = await api.run({ config, ...opts, sample_count: 2000 });
      setRun(res);
      setSelectedSample(0);
      return res;
    } catch (e) {
      setRunError(e instanceof Error ? e.message : String(e));
      return null;
    } finally {
      setRunning(false);
    }
  }, [config]);

  const applyScenario = useCallback((key: string) => {
    const sc = scenarios.find((s) => s.key === key);
    if (sc) setConfig({ ...sc.config });
  }, [scenarios]);

  const value: LabState = {
    workspace,
    navigate: (w) => { setWorkspace(w); setHelpTopic(null); },
    config, setConfig, updateConfig, validation, revalidate,
    run, running, runError, doRun,
    applyRun: (r) => { setRun(r); if (r) setSelectedSample(0); },
    refreshModels: () => { api.models().then(setModels).catch(() => undefined); },
    runParams, setRunParams,
    detectors, setDetectors, workflow, setWorkflow,
    selectedSample, setSelectedSample,
    systemInfo, scenarios, applyScenario, models, backendOk,
    theme, toggleTheme: () => setTheme((t) => (t === 'dark' ? 'light' : 'dark')),
    learnLevel, setLearnLevel, helpTopic,
    openHelp: (topic) => { setHelpTopic(topic); setWorkspace('docs'); },
    lastJob, setLastJob,
  };

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
