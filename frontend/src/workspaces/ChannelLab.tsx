// Channel Laboratory workspace: conceptual link diagram plus measured
// amplitude/phase distributions, gain-over-time, effective SNR and SINR
// from the last live run, with a genuinely re-run AWGN-only comparison.

import { useMemo, useState } from 'react';
import { api } from '../api/client';
import PlotlyChart from '../components/PlotlyChart';
import { EmptyState, GhostButton, HelpButton, PrimaryButton, Provenance, SectionTitle } from '../components/ui';
import { useLab } from '../context/LabContext';
import type { Cplx, RunResult } from '../types';

const amp = (pts: Cplx[]) => pts.map((p) => Math.hypot(p[0], p[1]));
const phase = (pts: Cplx[]) => pts.map((p) => Math.atan2(p[1], p[0]));
const xs = (n: number) => Array.from({ length: n }, (_, i) => i);

function histTrace(values: number[], name: string, color: string, bins = 40) {
  return { type: 'histogram', name, x: values, marker: { color, opacity: 0.75 }, nbinsx: bins, hoverinfo: 'skip' };
}

export default function ChannelLab() {
  const lab = useLab();
  const run = lab.run;
  const [awgnRun, setAwgnRun] = useState<RunResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const charts = useMemo(() => {
    if (!run) return null;
    const s = run.series;
    const n = s.h1.length;
    return {
      ampHist: [
        histTrace(amp(s.h1), '|h1| true (diagnostic)', '#2a78d6'),
        histTrace(amp(s.h2), '|h2| true (diagnostic)', '#eb6834'),
        histTrace(amp(s.h1_est), '|ĥ1| observable', '#1baf7a'),
      ],
      phaseHist: [
        histTrace(phase(s.h1), 'arg h1', '#2a78d6', 36),
        histTrace(phase(s.h2), 'arg h2', '#eb6834', 36),
      ],
      gainTime: [
        { type: 'scatter', mode: 'lines', name: '|h1| (diagnostic)', x: xs(n), y: amp(s.h1), line: { color: '#2a78d6', width: 1 } },
        { type: 'scatter', mode: 'lines', name: '|h2| (diagnostic)', x: xs(n), y: amp(s.h2), line: { color: '#eb6834', width: 1 } },
      ],
      snrTime: [
        { type: 'scatter', mode: 'lines', name: 'SNR_eff Rx1 (dB, observable)', x: xs(n), y: s.snr_eff1_db, line: { color: '#2a78d6', width: 1 } },
        { type: 'scatter', mode: 'lines', name: 'SNR_eff Rx2 (dB, observable)', x: xs(n), y: s.snr_eff2_db, line: { color: '#eb6834', width: 1 } },
      ],
      sinrTime: [
        { type: 'scatter', mode: 'lines', name: 'Stage-1 SINR Rx1 (derived)', x: xs(n), y: s.sinr1_stage1_rx1_db, line: { color: '#2a78d6', width: 1 } },
        { type: 'scatter', mode: 'lines', name: 'Stage-1 SINR Rx2 (derived)', x: xs(n), y: s.sinr1_stage1_rx2_db, line: { color: '#eb6834', width: 1 } },
      ],
    };
  }, [run]);

  if (!run || !charts) {
    return (
      <div className="p-4 md:p-6">
        <EmptyState title="No channel trace yet" action={<PrimaryButton onClick={() => lab.navigate('studio')}>Run a simulation first</PrimaryButton>}>
          Channel distributions are computed from the sampled coefficients of your last live run — nothing is drawn from a textbook curve.
        </EmptyState>
      </div>
    );
  }

  const cfg = run.config;
  const runAwgn = async () => {
    setBusy(true); setErr(null);
    try {
      const res = await api.run({ config: { ...cfg, fading: 'awgn' }, snr_db: 30, n_symbols: 5000, seed: 11, detectors: ['sic'], sample_count: 1000 });
      setAwgnRun(res);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally { setBusy(false); }
  };

  return (
    <div className="p-4 md:p-6 space-y-4 max-w-7xl mx-auto">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h1 className="text-xl font-semibold">Channel &amp; Propagation Laboratory</h1>
        <HelpButton topic="channel" label="Fading model" />
      </div>

      <section className="nw-surface rounded-lg p-4">
        <SectionTitle>Link geometry (conceptual — not to scale)</SectionTitle>
        <svg viewBox="0 0 720 210" className="w-full max-w-3xl" role="img" aria-label="Conceptual base station to two user diagram">
          <rect x="30" y="70" width="120" height="70" rx="10" fill="none" stroke="var(--accent)" strokeWidth="2" />
          <text x="90" y="100" textAnchor="middle" fill="var(--ink)" fontSize="13" fontWeight="600">Base Station</text>
          <text x="90" y="122" textAnchor="middle" fill="var(--ink-2)" fontSize="11">P = {cfg.total_power} · {cfg.fading}</text>
          <line x1="150" y1="85" x2="540" y2="45" stroke="#2a78d6" strokeWidth="2" strokeDasharray="6 4" />
          <line x1="150" y1="125" x2="540" y2="165" stroke="#eb6834" strokeWidth="2" strokeDasharray="6 4" />
          <text x="345" y="52" textAnchor="middle" fill="var(--ink)" fontSize="12">h₁ · E|h₁|² = {cfg.var_h1}</text>
          <text x="345" y="168" textAnchor="middle" fill="var(--ink)" fontSize="12">h₂ · E|h₂|² = {cfg.var_h2}</text>
          <circle cx="575" cy="42" r="26" fill="none" stroke="#2a78d6" strokeWidth="2" />
          <text x="575" y="38" textAnchor="middle" fill="var(--ink)" fontSize="12" fontWeight="600">User 1</text>
          <text x="575" y="54" textAnchor="middle" fill="var(--ink-2)" fontSize="10">{cfg.m1}-QAM</text>
          <circle cx="575" cy="168" r="26" fill="none" stroke="#eb6834" strokeWidth="2" />
          <text x="575" y="164" textAnchor="middle" fill="var(--ink)" fontSize="12" fontWeight="600">User 2</text>
          <text x="575" y="180" textAnchor="middle" fill="var(--ink-2)" fontSize="10">{cfg.m2}-QAM</text>
        </svg>
        <p className="text-xs nw-ink2 mt-2">
          Conceptual illustration only — the engine has no geometric propagation model. Distances and angles carry no meaning;
          only the statistical channel parameters (E|h₁|², E|h₂|², fading law, CSI mode) are simulated.
          Average strength does <strong>not</strong> imply |h₂| &gt; |h₁| for every symbol (per-symbol fading).
        </p>
      </section>

      <div className="grid lg:grid-cols-2 gap-4">
        <section className="nw-surface rounded-lg p-3">
          <SectionTitle>Amplitude distribution |h|</SectionTitle>
          <PlotlyChart data={charts.ampHist} layout={{ barmode: 'overlay', xaxis: { title: '|h|' }, yaxis: { title: 'count' } }} />
        </section>
        <section className="nw-surface rounded-lg p-3">
          <SectionTitle>Phase distribution arg(h)</SectionTitle>
          <PlotlyChart data={charts.phaseHist} layout={{ barmode: 'overlay', xaxis: { title: 'phase [rad]' }, yaxis: { title: 'count' } }} />
        </section>
        <section className="nw-surface rounded-lg p-3">
          <SectionTitle>Channel gain over time (diagnostic)</SectionTitle>
          <PlotlyChart data={charts.gainTime} layout={{ xaxis: { title: 'sample index (sampled)' }, yaxis: { title: '|h|' } }} />
        </section>
        <section className="nw-surface rounded-lg p-3">
          <SectionTitle>Effective SNR over time (receiver-observable)</SectionTitle>
          <PlotlyChart data={charts.snrTime} layout={{ xaxis: { title: 'sample index (sampled)' }, yaxis: { title: '10·log₁₀(|ĥ|²/σ²) [dB]' } }} />
          <Provenance text="Derived diagnostic: stage-1 SINR treats the other user's signal as interference: SINR₁ = α₁P|h|² / (α₂P|h|²+σ²)." />
        </section>
      </div>

      <section className="nw-surface rounded-lg p-4">
        <SectionTitle>Stage-1 SINR (User-1 signal vs User-2 interference + noise)</SectionTitle>
        <PlotlyChart data={charts.sinrTime} layout={{ xaxis: { title: 'sample index (sampled)' }, yaxis: { title: 'SIN R [dB]' } }} />
      </section>

      <section className="nw-surface rounded-lg p-4">
        <SectionTitle right={<GhostButton onClick={runAwgn} disabled={busy}>{busy ? 'Running…' : 'Run AWGN-only comparison (5k, 30 dB)'}</GhostButton>}>
          Ideal vs fading channel
        </SectionTitle>
        <p className="text-sm nw-ink2 mb-2">
          {cfg.fading === 'awgn'
            ? 'Current run already uses the AWGN-only channel (constant h = √var_h) — |h| histograms above are degenerate spikes at √E|h|².'
            : 'Run the same configuration through the AWGN-only channel (constant h) to contrast with fading: under AWGN-only the gains are constants, under Rayleigh they spread.'}
        </p>
        {err ? <p className="text-sm text-red-600 dark:text-red-300">{err}</p> : null}
        {awgnRun ? (
          <PlotlyChart data={[
            histTrace(amp(run.series.h2), `|h2| ${cfg.fading} (current run)`, '#2a78d6'),
            histTrace(amp(awgnRun.series.h2), '|h2| awgn-only (comparison run)', '#eb6834'),
          ]} layout={{ barmode: 'overlay', xaxis: { title: '|h2|' }, yaxis: { title: 'count' } }} />
        ) : null}
        <Provenance text={run.provenance} />
      </section>
    </div>
  );
}
