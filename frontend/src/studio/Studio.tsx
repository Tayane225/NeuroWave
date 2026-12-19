import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Background, Controls, MiniMap, ReactFlow, ReactFlowProvider,
  addEdge, useEdgesState, useNodesState, useReactFlow,
  type Connection, type Edge, type Node,
} from '@xyflow/react';
import { Camera, Play, RotateCcw, Save, Scan, SlidersHorizontal, X } from 'lucide-react';
import { api } from '../api/client';
import { useLab } from '../context/LabContext';
import { Badge, Eq, Field, GhostButton, HelpButton, NumField, PrimaryButton, SelectField, SliderField } from '../components/ui';
import type { SimulationConfig, WorkflowGraph } from '../types';
import { defaultWorkflow } from './defaultWorkflow';
import { NwNode } from './nodes';
import { NODE_KINDS, detectorsFromWorkflow, kindMeta, validateWorkflow } from './workflow';

const nodeTypes = { nw: NwNode };

type FlowNode = Node<{ kind: string; enabled: boolean; detectorId?: string }>;

function toFlow(g: WorkflowGraph): { nodes: FlowNode[]; edges: Edge[] } {
  return {
    nodes: g.nodes.map((n) => ({ id: n.id, type: 'nw', position: n.position, data: { ...n.data } })),
    edges: g.edges.map((e) => ({ id: e.id, source: e.source, target: e.target })),
  };
}

function toGraph(nodes: FlowNode[], edges: Edge[]): WorkflowGraph {
  return {
    nodes: nodes.map((n) => ({ id: n.id, type: 'nw', position: n.position, data: n.data })),
    edges: edges.map((e) => ({ id: e.id, source: e.source, target: e.target })),
  };
}

let uid = 1000;
const nextId = (prefix: string) => `${prefix}-${++uid}`;

function StudioInner() {
  const lab = useLab();
  const { fitView, screenToFlowPosition } = useReactFlow();
  const initial = useMemo(() => toFlow(lab.workflow ?? defaultWorkflow()), []); // eslint-disable-line
  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode>(initial.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(initial.edges);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showParams, setShowParams] = useState(false); // small-screen parameters drawer
  const [extras, setExtras] = useState({ joint_ml: false, map: false });
  const [expName, setExpName] = useState('Untitled NOMA experiment');
  const [saveMsg, setSaveMsg] = useState<string | null>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  const graph = useMemo(() => toGraph(nodes, edges), [nodes, edges]);
  const graphValidation = useMemo(() => validateWorkflow(graph), [graph]);
  const workflowDetectors = useMemo(() => detectorsFromWorkflow(graph), [graph]);
  const effectiveDetectors = useMemo(
    () => [...new Set([...workflowDetectors, ...(extras.joint_ml ? ['joint_ml'] : []), ...(extras.map ? ['map'] : [])])],
    [workflowDetectors, extras],
  );

  useEffect(() => { lab.setWorkflow(graph); }, [graph]); // eslint-disable-line
  useEffect(() => { lab.setDetectors(effectiveDetectors); }, [effectiveDetectors]); // eslint-disable-line

  const selected: FlowNode | undefined = nodes.find((n) => n.id === selectedId);
  const selKind = selected?.data.kind ?? '';

  const onConnect = useCallback(
    (c: Connection) => setEdges((eds) => addEdge({ ...c, id: nextId('e') }, eds)),
    [setEdges],
  );

  const updateData = useCallback((patch: Partial<FlowNode['data']>) => {
    if (!selectedId) return;
    setNodes((ns) => ns.map((n) => (n.id === selectedId ? { ...n, data: { ...n.data, ...patch } } : n)));
  }, [selectedId, setNodes]);

  const addNode = useCallback((kind: string, at?: { x: number; y: number }) => {
    const id = nextId(kind);
    const pos = at ?? { x: 120 + (uid % 5) * 60, y: 120 + (uid % 7) * 40 };
    setNodes((ns) => [...ns, { id, type: 'nw', position: pos, data: { kind, enabled: true } }]);
    setSelectedId(id);
  }, [setNodes]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    const kind = e.dataTransfer.getData('application/nw-node');
    if (!kind) return;
    addNode(kind, screenToFlowPosition({ x: e.clientX, y: e.clientY }));
  }, [addNode, screenToFlowPosition]);

  const reset = useCallback(() => {
    const d = toFlow(defaultWorkflow());
    setNodes(d.nodes); setEdges(d.edges);
    setTimeout(() => fitView({ padding: 0.15 }), 60);
  }, [setNodes, setEdges, fitView]);

  const exportPng = useCallback(async () => {
    const el = wrapRef.current?.querySelector('.react-flow');
    if (!el) return;
    const { toPng } = await import('html-to-image');
    const url = await toPng(el as HTMLElement, { backgroundColor: '#0b1118', cacheBust: true });
    const a = document.createElement('a');
    a.download = 'neurowave-workflow.png';
    a.href = url;
    a.click();
  }, []);

  const saveExperiment = useCallback(async () => {
    setSaveMsg(null);
    try {
      const created = await api.createExperiment({
        name: expName, description: 'Saved from Visual Simulation Studio',
        config: lab.config, workflow: graph, seed: lab.runParams.seed,
      });
      setSaveMsg(`Saved as experiment ${created.id.slice(0, 8)}… — open Experiment Manager to run/manage it.`);
    } catch (err) {
      setSaveMsg(`Save failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [expName, lab.config, lab.runParams.seed, graph]);

  const runNow = useCallback(async () => {
    const res = await lab.doRun({ ...lab.runParams, detectors: effectiveDetectors });
    if (res) setSaveMsg(`Run complete at SNR ${res.snr_db} dB — see Signal, Channel, SIC and Performance workspaces.`);
  }, [lab, effectiveDetectors]);

  const backendWarnings = lab.validation?.warnings ?? [];

  return (
    <div className="flex flex-col h-full min-h-0">
      {/* toolbar */}
      <div className="flex flex-wrap items-center gap-2 px-3 py-2 border-b nw-line">
        <span className="text-sm font-semibold">Visual Simulation Studio</span>
        <HelpButton topic="studio" label="How the canvas maps to the engine" />
        <span className="mx-1 h-4 w-px nw-surface2" />
        {lab.scenarios.map((s) => (
          <GhostButton key={s.key} onClick={() => lab.applyScenario(s.key)} title={s.description}>
            {s.key}
          </GhostButton>
        ))}
        <span className="mx-1 h-4 w-px nw-surface2" />
        <GhostButton onClick={reset}><RotateCcw size={14} /> Reset NOMA preset</GhostButton>
        <GhostButton onClick={() => fitView({ padding: 0.15 })}><Scan size={14} /> Fit view</GhostButton>
        <GhostButton onClick={exportPng}><Camera size={14} /> Export diagram (PNG)</GhostButton>
        <GhostButton onClick={() => setShowParams((v) => !v)}><SlidersHorizontal size={14} /> Paramètres</GhostButton>
        <span className="text-xs nw-ink2 hidden md:inline">Cliquez un bloc du schéma pour régler ses paramètres (modulateur = QAM de l'utilisateur, puissance = α₁, canal = évanouissement…)</span>
        <div className="flex items-center gap-1 ml-auto">
          <input type="text" className="!w-52" value={expName} onChange={(e) => setExpName(e.target.value)}
            aria-label="Experiment name" />
          <GhostButton onClick={saveExperiment}><Save size={14} /> Save experiment</GhostButton>
        </div>
      </div>

      <div className="flex flex-1 min-h-0">
        {/* palette */}
        <aside className="w-36 lg:w-44 shrink-0 border-r nw-line overflow-y-auto p-2 hidden lg:block" aria-label="Node palette">
          <p className="text-[11px] uppercase tracking-wide nw-ink2 px-1 mb-1">Stages — click or drag</p>
          {(['Transmitter', 'Channel', 'Receiver', 'Analysis'] as const).map((group) => (
            <div key={group} className="mb-2">
              <p className="text-[11px] font-semibold nw-accent px-1">{group}</p>
              {NODE_KINDS.filter((k) => k.group === group).map((k) => (
                <button key={k.kind} type="button" draggable
                  onDragStart={(e) => e.dataTransfer.setData('application/nw-node', k.kind)}
                  onClick={() => addNode(k.kind)}
                  className="block w-full text-left text-xs rounded px-2 py-1.5 hover:bg-[var(--surface-2)]"
                  title={k.description}>
                  {k.title}
                </button>
              ))}
            </div>
          ))}
        </aside>

        {/* canvas */}
        <div className="flex-1 min-w-0 flex flex-col">
          <div ref={wrapRef} className="flex-1 min-h-[380px] relative"
            onDrop={onDrop} onDragOver={(e) => e.preventDefault()}>
            <ReactFlow
              nodes={nodes} edges={edges} nodeTypes={nodeTypes}
              onNodesChange={onNodesChange} onEdgesChange={onEdgesChange} onConnect={onConnect}
              onNodeClick={(_, n) => { setSelectedId(n.id); if (window.innerWidth < 1024) setShowParams(true); }}
              onPaneClick={() => setSelectedId(null)}
              deleteKeyCode={['Backspace', 'Delete']}
              fitView fitViewOptions={{ padding: 0.15 }} minZoom={0.15} maxZoom={2}
              proOptions={{ hideAttribution: true }}
            >
              <Background />
              <Controls />
              <MiniMap pannable zoomable />
            </ReactFlow>
          </div>

          {/* run bar */}
          <div className="border-t nw-line px-3 py-2.5 flex flex-wrap items-end gap-3">
            <div className="w-40">
              <SelectField label="User 1 QAM (weak)" helpTopic="qam" value={String(lab.config.m1)}
                onChange={(v) => lab.updateConfig({ m1: Number(v) })}
                options={[4, 16, 64, 256].map((o) => ({ value: String(o), label: o === 4 ? 'QPSK' : `${o}-QAM` }))} />
            </div>
            <div className="w-40">
              <SelectField label="User 2 QAM (strong)" helpTopic="qam" value={String(lab.config.m2)}
                onChange={(v) => lab.updateConfig({ m2: Number(v) })}
                options={[4, 16, 64, 256].map((o) => ({ value: String(o), label: o === 4 ? 'QPSK' : `${o}-QAM` }))} />
            </div>
            <div className="w-52">
              <SliderField label="α₁ power share (User 1)" helpTopic="power-allocation" value={lab.config.alpha1}
                onChange={(v) => lab.updateConfig({ alpha1: v })} min={0.5} max={0.999} step={0.0001}
                format={(v) => v.toFixed(4)} />
            </div>
            <div className="w-52">
              <SliderField label="SNR (dB)" value={lab.runParams.snr_db}
                onChange={(v) => lab.setRunParams({ snr_db: v })} min={0} max={60} step={1}
                helpTopic="snr" />
            </div>
            <div className="w-36">
              <NumField label="Symbols" value={lab.runParams.n_symbols}
                onChange={(v) => lab.setRunParams({ n_symbols: Math.max(100, Math.min(200000, Math.round(v) || 20000)) })} step={1000} />
            </div>
            <div className="w-28">
              <NumField label="Seed" value={lab.runParams.seed}
                onChange={(v) => lab.setRunParams({ seed: Math.round(v) || 0 })} step={1} />
            </div>
            <label className="flex items-center gap-1.5 text-xs pb-2">
              <input type="checkbox" checked={extras.joint_ml} onChange={(e) => setExtras({ ...extras, joint_ml: e.target.checked })} /> Joint ML
            </label>
            <label className="flex items-center gap-1.5 text-xs pb-2">
              <input type="checkbox" checked={extras.map} onChange={(e) => setExtras({ ...extras, map: e.target.checked })} /> Bitwise MAP
            </label>
            <span className="text-xs nw-ink2 pb-2">Detectors: {effectiveDetectors.join(', ') || 'none — enable SIC or DL node'}</span>
            <PrimaryButton onClick={runNow} disabled={lab.running || !graphValidation.valid || effectiveDetectors.length === 0}
              title={!graphValidation.valid ? 'Fix graph errors first' : undefined}>
              <Play size={14} /> {lab.running ? 'Running…' : 'Run simulation'}
            </PrimaryButton>
            {lab.runError ? <span className="text-xs text-red-600 dark:text-red-300 pb-2">{lab.runError}</span> : null}
            {saveMsg ? <span className="text-xs nw-ink2 pb-2">{saveMsg}</span> : null}
          </div>
        </div>

        {/* config panel (fixed on large screens) */}
        <aside className="w-72 shrink-0 border-l nw-line overflow-y-auto p-3 hidden lg:block" aria-label="Node configuration">
          <ConfigPanel kind={selKind} node={selected} updateData={updateData}
            graphErrors={graphValidation.errors} graphWarnings={graphValidation.warnings}
            backendWarnings={backendWarnings} />
        </aside>
      </div>
      {/* parameters drawer (small screens): opened via the Paramètres button or a node click */}
      {showParams && (
        <div className="lg:hidden fixed inset-y-0 right-0 w-80 max-w-[92vw] z-50 nw-surface border-l nw-line shadow-2xl overflow-y-auto p-3" role="dialog" aria-label="Paramètres du nœud sélectionné">
          <div className="flex items-center justify-between mb-2">
            <p className="font-semibold text-sm flex items-center gap-1.5"><SlidersHorizontal size={15} /> Paramètres</p>
            <button type="button" onClick={() => setShowParams(false)} aria-label="Fermer les paramètres"
              className="rounded-md border nw-line p-1.5 hover:opacity-80"><X size={15} /></button>
          </div>
          <p className="text-xs nw-ink2 mb-3">Cliquez un bloc du schéma (modulateur, puissance, canal…) pour régler l'utilisateur correspondant.</p>
          <ConfigPanel kind={selKind} node={selected} updateData={updateData}
            graphErrors={graphValidation.errors} graphWarnings={graphValidation.warnings}
            backendWarnings={backendWarnings} />
        </div>
      )}
    </div>
  );
}

function ConfigPanel({ kind, node, updateData, graphErrors, graphWarnings, backendWarnings }: {
  kind: string;
  node: FlowNode | undefined;
  updateData: (patch: Partial<FlowNode['data']>) => void;
  graphErrors: string[];
  graphWarnings: string[];
  backendWarnings: { code: string; level: string; message: string }[];
}) {
  const lab = useLab();
  const cfg = lab.config;
  const meta = kindMeta(kind || 'power');
  const orders = [4, 16, 64, 256];

  return (
    <div className="space-y-4">
      <div>
        <p className="text-[11px] uppercase tracking-wide nw-ink2">Selected stage</p>
        <p className="font-semibold text-sm mt-0.5">{node ? meta.title : 'None — click a node'}</p>
        {node ? <p className="text-xs nw-ink2 mt-1">{meta.description}</p> : null}
        {node && (kind === 'sic' || kind === 'dl') ? (
          <label className="flex items-center gap-2 text-xs mt-2">
            <input type="checkbox" checked={node.data.enabled}
              onChange={(e) => updateData({ enabled: e.target.checked })} />
            Enabled in runs
          </label>
        ) : null}
      </div>

      {kind === 'mod-u1' && (
        <SelectField label="User 1 modulation" helpTopic="qam" value={String(cfg.m1)}
          onChange={(v) => lab.updateConfig({ m1: Number(v) })}
          options={orders.map((o) => ({ value: String(o), label: o === 4 ? 'QPSK (4-QAM)' : `${o}-QAM` }))} />
      )}
      {kind === 'mod-u2' && (
        <SelectField label="User 2 modulation" helpTopic="qam" value={String(cfg.m2)}
          onChange={(v) => lab.updateConfig({ m2: Number(v) })}
          options={orders.map((o) => ({ value: String(o), label: o === 4 ? 'QPSK (4-QAM)' : `${o}-QAM` }))} />
      )}
      {kind === 'power' && (
        <>
          <Eq>x = √(α₁P)·s₁ + √(α₂P)·s₂, α₁+α₂=1</Eq>
          <SliderField label="α₁ (User-1 power share)" helpTopic="power-allocation" value={cfg.alpha1}
            onChange={(v) => lab.updateConfig({ alpha1: v })} min={0.5} max={0.999} step={0.0001}
            format={(v) => v.toFixed(4)} />
          <NumField label="α₁ (exact)" value={cfg.alpha1} step={0.0001}
            onChange={(v) => lab.updateConfig({ alpha1: Math.min(0.9999, Math.max(0.0001, v)) })} />
          <NumField label="Total power P" value={cfg.total_power} step={0.1}
            onChange={(v) => lab.updateConfig({ total_power: Math.max(0.001, v) })} />
          {lab.validation ? (
            <div className="text-xs space-y-1">
              <p>α₂ = <span className="font-mono">{lab.validation.allocation.alpha2.toFixed(4)}</span></p>
              <p>Separability needs α₁ &gt; <span className="font-mono">{lab.validation.allocation.separability_alpha1.toFixed(4)}</span></p>
              <p>Uniform-grid α₁* = <span className="font-mono">{lab.validation.allocation.uniform_grid_alpha1.toFixed(4)}</span></p>
              <p>Guard margin = <span className="font-mono">{lab.validation.allocation.sic_guard_margin.toFixed(4)}</span> →{' '}
                <Badge tone={lab.validation.allocation.sic_separable ? 'ok' : 'err'}>
                  {lab.validation.allocation.sic_separable ? 'SIC-separable' : 'SIC error floor'}
                </Badge></p>
            </div>
          ) : null}
        </>
      )}
      {(kind === 'channel-u1' || kind === 'channel-u2') && (
        <>
          <p className="text-[11px] nw-ink2">Fading model and CSI apply to both links (engine limitation, shown honestly).</p>
          <SelectField label="Fading model" helpTopic="channel" value={cfg.fading}
            onChange={(v) => lab.updateConfig({ fading: v as SimulationConfig['fading'] })}
            options={[{ value: 'rayleigh', label: 'Rayleigh' }, { value: 'rician', label: 'Rician' }, { value: 'awgn', label: 'AWGN only (constant h)' }]} />
          {cfg.fading === 'rician' && (
            <NumField label="Rician K (dB)" value={cfg.rician_k_db} step={1}
              onChange={(v) => lab.updateConfig({ rician_k_db: v })} />
          )}
          <SliderField label={kind === 'channel-u1' ? 'E|h₁|² (average strength)' : 'E|h₂|² (average strength)'}
            helpTopic="channel" value={kind === 'channel-u1' ? cfg.var_h1 : cfg.var_h2}
            onChange={(v) => lab.updateConfig(kind === 'channel-u1' ? { var_h1: v } : { var_h2: v })}
            min={0.05} max={4} step={0.05} format={(v) => v.toFixed(2)} />
          <NumField label="Frame length (symbols)" value={cfg.frame_len} step={1}
            onChange={(v) => lab.updateConfig({ frame_len: Math.max(1, Math.round(v) || 1) })}
            hint="1 = independent fading per symbol; larger = block fading." />
          <SelectField label="CSI mode" helpTopic="csi" value={cfg.csi}
            onChange={(v) => lab.updateConfig({ csi: v as SimulationConfig['csi'] })}
            options={[{ value: 'perfect', label: 'Perfect CSI' }, { value: 'ls', label: 'Least-squares (pilots)' }]} />
          {cfg.csi === 'ls' && (
            <NumField label="Pilots per frame" value={cfg.n_pilots} step={1}
              onChange={(v) => lab.updateConfig({ n_pilots: Math.max(1, Math.round(v) || 1) })} />
          )}
        </>
      )}
      {kind === 'csi' && (
        <p className="text-xs nw-ink2">CSI parameters live on the Channel stages (perfect vs LS pilots). h_est is what receivers actually use; true h is a simulation diagnostic only.</p>
      )}
      {kind === 'dl' && (
        <SelectField label="Checkpoint" value={node?.data.detectorId ?? ''}
          onChange={(v) => updateData({ detectorId: v || undefined })}
          options={[{ value: '', label: '— select checkpoint —' },
            ...lab.models.filter((m) => m.has_checkpoint).map((m) => ({ value: m.id, label: `${m.display_name} (${m.scenario}/${m.name})` }))]}
          hint="Compatibility (modulation orders, alpha1, power) is checked by the backend at run time." />
      )}
      {(kind === 'sic' || kind === 'decode-u2' || kind === 'reconstruct' || kind === 'cancel') && (
        <>
          <Eq>ŝ₁=Q₆₄((y₂/h₂)/√(α₁P)); r₂=y₂−√(α₁P)h₂ŝ₁; ŝ₂=Q₂₅₆((r₂/h₂)/√(α₂P))</Eq>
          <Field label="About these stages" helpTopic="sic" hint="Executed by SICDetector.trace() — identical arithmetic to detect().">
            <p className="text-xs nw-ink2">Hard-decision SIC. Cancellation is only as good as the stage-1 decision: inspect correct vs incorrect cancellation in the SIC workspace.</p>
          </Field>
        </>
      )}
      {kind === 'ber' && (
        <p className="text-xs nw-ink2">Counts bit and symbol errors for every enabled detector at both receivers, with 95% Wilson intervals. Use the run bar (below the canvas) for SNR/symbols/seed and Joint ML / Bitwise MAP extras.</p>
      )}
      {(kind === 'src-u1' || kind === 'src-u2' || kind === 'bitgen-u1' || kind === 'bitgen-u2') && (
        <p className="text-xs nw-ink2">Bits are drawn uniformly at random from the run seed (bottom run bar). There is no fixed bit pattern in the engine.</p>
      )}

      <div className="space-y-1.5 pt-1">
        <p className="text-[11px] uppercase tracking-wide nw-ink2">Graph validation</p>
        {graphErrors.length === 0 && graphWarnings.length === 0 ? (
          <p className="text-xs"><Badge tone="ok">Chain valid</Badge></p>
        ) : null}
        {graphErrors.map((m) => <p key={m} className="text-xs text-red-600 dark:text-red-300">{m}</p>)}
        {graphWarnings.map((m) => <p key={m} className="text-xs text-amber-600 dark:text-amber-300">{m}</p>)}
      </div>

      <div className="space-y-1.5">
        <p className="text-[11px] uppercase tracking-wide nw-ink2">Physics validation (backend)</p>
        {backendWarnings.length === 0 ? <p className="text-xs nw-ink2">No warnings.</p> : null}
        {backendWarnings.map((w) => (
          <p key={w.code} className={`text-xs ${w.level === 'error' ? 'text-red-600 dark:text-red-300' : 'nw-ink2'}`}>{w.message}</p>
        ))}
      </div>

      {lab.validation ? (
        <div className="text-[11px] nw-ink2 space-y-1">
          <p>Normalization: E|s₁|²={lab.validation.constellation.m1.mean_energy_exact.toFixed(6)}, E|s₂|²={lab.validation.constellation.m2.mean_energy_exact.toFixed(6)} (exact).</p>
          <p>Composite min distance = {lab.validation.allocation.composite_min_distance.toFixed(5)}</p>
        </div>
      ) : null}
    </div>
  );
}

export default function Studio() {
  return (
    <ReactFlowProvider>
      <StudioInner />
    </ReactFlowProvider>
  );
}
