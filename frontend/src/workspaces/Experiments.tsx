// Experiment Manager workspace: create/list/inspect experiments (immutable
// config + workflow snapshots), load into the Studio, run, duplicate,
// archive, compare two configurations, and jump to report generation.

import { useCallback, useEffect, useState } from 'react';
import { Archive, Copy, Play, RefreshCw, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import { Badge, EmptyState, Field, GhostButton, PrimaryButton, SectionTitle } from '../components/ui';
import { useLab } from '../context/LabContext';
import type { Experiment } from '../types';

export default function Experiments() {
  const lab = useLab();
  const [list, setList] = useState<Experiment[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [name, setName] = useState('New NOMA experiment');
  const [desc, setDesc] = useState('');
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const refresh = useCallback(() => {
    api.experiments().then(setList).catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, []);
  useEffect(refresh, [refresh]);

  const selected = list.find((e) => e.id === selectedId) ?? null;
  const compared = list.filter((e) => compareIds.includes(e.id));

  async function create() {
    setErr(null); setMsg(null);
    try {
      const created = await api.createExperiment({
        name, description: desc, config: lab.config, workflow: lab.workflow,
        seed: lab.runParams.seed,
      });
      setSelectedId(created.id);
      refresh();
      setMsg(`Created ${created.id.slice(0, 8)}… with the current Designer/Studio configuration snapshot.`);
    } catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  }

  async function act(id: string, fn: () => Promise<unknown>, done: string) {
    setErr(null); setMsg(null);
    try { await fn(); setMsg(done); refresh(); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  }

  async function runSelected() {
    if (!selected) return;
    setErr(null); setMsg('Running…');
    try {
      const detectors = lab.detectors.length ? lab.detectors : detectorsFallback(selected);
      const res = await api.runExperiment(selected.id, { config: selected.config, ...lab.runParams, detectors, sample_count: 2000 });
      lab.applyRun(res.result);
      setMsg(`Run complete (seed ${res.result.seed}). Traces loaded into Signal/Channel/SIC workspaces.`);
      refresh();
    } catch (e) { setErr(e instanceof Error ? e.message : String(e)); setMsg(null); }
  }

  function detectorsFallback(exp: Experiment): string[] {
    return exp.workflow ? ['sic'] : ['sic'];
  }

  function loadIntoStudio(exp: Experiment) {
    lab.setConfig({ ...exp.config });
    if (exp.workflow) lab.setWorkflow(exp.workflow);
    setMsg(`Loaded "${exp.name}" into Designer/Studio (workflow restores canvas positions).`);
    lab.navigate('studio');
  }

  return (
    <div className="p-4 md:p-6 space-y-4 max-w-7xl mx-auto">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h1 className="text-xl font-semibold">Experiment Manager</h1>
        <GhostButton onClick={refresh}><RefreshCw size={14} /> Refresh</GhostButton>
      </div>
      {err ? <p className="text-sm text-red-600 dark:text-red-300">{err}</p> : null}
      {msg ? <p className="text-sm nw-ink2">{msg}</p> : null}

      <section className="nw-surface rounded-lg p-4">
        <SectionTitle>Create from current configuration</SectionTitle>
        <p className="text-xs nw-ink2 mb-3">
          Snapshot = Designer config (m₁={lab.config.m1}, m₂={lab.config.m2}, α₁={lab.config.alpha1.toFixed(4)}, {lab.config.fading}, CSI {lab.config.csi})
          + current Studio workflow + seed {lab.runParams.seed}. Snapshots are immutable: editing the Designer afterwards never alters saved experiments.
        </p>
        <div className="grid md:grid-cols-3 gap-3 items-end">
          <Field label="Name"><input type="text" value={name} onChange={(e) => setName(e.target.value)} /></Field>
          <Field label="Description"><input type="text" value={desc} onChange={(e) => setDesc(e.target.value)} /></Field>
          <PrimaryButton onClick={create}>Create experiment</PrimaryButton>
        </div>
      </section>

      <div className="grid lg:grid-cols-2 gap-4 items-start">
        <section className="nw-surface rounded-lg p-3">
          <SectionTitle>Experiments ({list.length})</SectionTitle>
          <div className="space-y-1.5 max-h-[55vh] overflow-y-auto pr-1">
            {list.map((e) => (
              <div key={e.id} className={`rounded-lg border px-3 py-2 ${selectedId === e.id ? 'border-teal-600 bg-[var(--surface-2)]' : 'nw-line'}`}>
                <div className="flex items-center gap-2">
                  <button type="button" className="font-medium text-sm text-left flex-1 truncate" onClick={() => setSelectedId(e.id)}>{e.name}</button>
                  <Badge tone={e.status === 'completed' ? 'ok' : e.status === 'archived' ? 'neutral' : 'accent'}>{e.status}</Badge>
                  <label className="text-[11px] nw-ink2 flex items-center gap-1">
                    <input type="checkbox" checked={compareIds.includes(e.id)}
                      onChange={(ev) => setCompareIds(ev.target.checked ? [...compareIds.slice(-1), e.id] : compareIds.filter((x) => x !== e.id))}
                      aria-label="Select for comparison" /> compare
                  </label>
                </div>
                <p className="text-[11px] nw-ink2 font-mono">{e.id.slice(0, 8)}… · {e.config.m1}/{e.config.m2}-QAM · α₁={e.config.alpha1.toFixed(4)} · seed {e.seed} · {new Date(e.updated_at).toLocaleString()}</p>
                {e.description ? <p className="text-xs nw-ink2 truncate">{e.description}</p> : null}
              </div>
            ))}
            {list.length === 0 ? <EmptyState title="No experiments yet">Create one above — configuration snapshots and workflow graphs persist in the local SQLite store.</EmptyState> : null}
          </div>
        </section>

        <section className="nw-surface rounded-lg p-4">
          <SectionTitle>Detail</SectionTitle>
          {!selected ? <p className="text-sm nw-ink2">Select an experiment.</p> : (
            <>
              <p className="font-medium">{selected.name}</p>
              <p className="text-xs nw-ink2 font-mono mt-0.5">id {selected.id} · v{selected.software_version} · preset {selected.scenario_key ?? 'custom'} · seed {selected.seed}</p>
              {selected.description ? <p className="text-sm mt-2">{selected.description}</p> : null}
              <table className="w-full text-xs mt-3">
                <tbody>
                  {Object.entries(selected.config).map(([k, v]) => (
                    <tr key={k} className="border-t nw-line">
                      <td className="py-1 pr-3 nw-ink2">{k}</td>
                      <td className="py-1 font-mono">{String(v)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-xs nw-ink2 mt-2">
                Workflow: {selected.workflow ? `${selected.workflow.nodes.length} nodes, ${selected.workflow.edges.length} edges (restored on load)` : 'none saved'} ·
                Result: {selected.result_path ? <span className="font-mono break-all">{selected.result_path}</span> : 'not run yet'}
              </p>
              <div className="flex flex-wrap gap-2 mt-3">
                <GhostButton onClick={() => loadIntoStudio(selected)}>Load into Studio</GhostButton>
                <PrimaryButton onClick={runSelected}><Play size={14} /> Run single simulation</PrimaryButton>
                <GhostButton onClick={() => act(selected.id, () => api.duplicateExperiment(selected.id), 'Duplicated.') }><Copy size={14} /> Duplicate</GhostButton>
                <GhostButton onClick={() => act(selected.id, () => api.archiveExperiment(selected.id), 'Archived.')}><Archive size={14} /> Archive</GhostButton>
                <GhostButton onClick={() => act(selected.id, () => api.patchExperiment(selected.id, { status: 'draft' }), 'Reset to draft.')}><RefreshCw size={14} /> Reset status</GhostButton>
                <GhostButton onClick={() => act(selected.id, () => api.deleteExperiment(selected.id).then(() => { setSelectedId(null); }), 'Deleted.')}><Trash2 size={14} /> Delete</GhostButton>
                <GhostButton onClick={() => lab.navigate('reports')}>Generate report</GhostButton>
              </div>
              <p className="text-[11px] nw-ink2 mt-2">Single runs use the Designer run bar (SNR/symbols/seed) and the Studio detector selection. Multi-SNR sweeps run as background jobs via POST /api/sweeps/ber.</p>
            </>
          )}
        </section>
      </div>

      {compared.length === 2 ? (
        <section className="nw-surface rounded-lg p-4">
          <SectionTitle>Comparison — {compared[0].name} vs {compared[1].name}</SectionTitle>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead><tr className="text-left nw-ink2"><th className="py-1 pr-3">Field</th><th className="py-1 pr-3">{compared[0].name}</th><th className="py-1">{compared[1].name}</th></tr></thead>
              <tbody>
                {Object.keys(compared[0].config).map((k) => {
                  const a = String((compared[0].config as any)[k]);
                  const b = String((compared[1].config as any)[k]);
                  return (
                    <tr key={k} className={`border-t nw-line ${a !== b ? 'font-medium' : ''}`}>
                      <td className="py-1 pr-3 nw-ink2">{k}</td>
                      <td className="py-1 pr-3 font-mono">{a}</td>
                      <td className="py-1 font-mono">{b}{a !== b ? ' ≠' : ''}</td>
                    </tr>
                  );
                })}
                <tr className="border-t nw-line"><td className="py-1 pr-3 nw-ink2">status</td><td className="py-1 pr-3">{compared[0].status}</td><td className="py-1">{compared[1].status}</td></tr>
                <tr className="border-t nw-line"><td className="py-1 pr-3 nw-ink2">seed</td><td className="py-1 pr-3 font-mono">{compared[0].seed}</td><td className="py-1 font-mono">{compared[1].seed}</td></tr>
              </tbody>
            </table>
          </div>
          <p className="text-[11px] nw-ink2 mt-2">Measured BER comparison for saved runs lives in Performance → Live runs (attach the experiment run output / job result).</p>
        </section>
      ) : null}
    </div>
  );
}
