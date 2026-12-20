// SIC Visualization workspace: the 7 SIC steps driven by the backend
// trace() fields of the last live run, with cancellation-quality counters
// and the cached error-propagation study at the nearest SNR.

import { useEffect, useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { api } from '../api/client';
import PlotlyChart from '../components/PlotlyChart';
import { Badge, EmptyState, Eq, GhostButton, HelpButton, PrimaryButton, Provenance, SectionTitle } from '../components/ui';
import { useLab } from '../context/LabContext';
import type { Cplx } from '../types';

interface Step {
  id: number;
  title: string;
  math: string;
  text: string;
}

const STEPS: Step[] = [
  { id: 1, title: 'Receive', math: 'y₂ = h₂·x + n₂', text: 'The strong receiver observes the superimposed signal through its own fading channel. Everything afterwards uses only y₂ and the channel estimate ĥ₂.' },
  { id: 2, title: 'Equalise', math: 'z₂ = y₂ / ĥ₂ = x + n₂/ĥ₂', text: 'Zero-forcing equalisation removes the channel rotation/scaling. The result is the superimposed constellation plus enhanced noise.' },
  { id: 3, title: 'Decode User 1', math: 'ŝ₁ = Q₆₄(z₂ / √(α₁P))', text: 'User 2 present treats as noise. ŝ₁ is correct iff the 256-QAM cloud (scaled) stays inside this 64-QAM decision cell — the separability condition. Red × = true s₁ (diagnostic).' },
  { id: 4, title: 'Reconstruct', math: 'ŝ₁,rec = √(α₁P)·ŝ₁', text: 'The receiver recreates the (cancelled) User-1 contribution in the equalised domain from its own decision. Wrong ŝ₁ means a wrong reconstruction.' },
  { id: 5, title: 'Cancel', math: 'r₂ = z₂ − √(α₁P)·ŝ₁', text: 'Subtracting the reconstruction leaves (ideally) √(α₂P)·s₂ + noise. If ŝ₁ was wrong, the residual contains a doubled error — error propagation.' },
  { id: 6, title: 'Decode User 2', math: 'ŝ₂ = Q₂₅₆(r₂ / √(α₂P))', text: 'The residual is normalised and sliced to the 256-QAM grid. Red × marks where the true s₂ was.' },
  { id: 7, title: 'Errors', math: 'BER₂ from ŝ₂ vs true bits₂', text: 'Final bit/symbol errors at Receiver 2. Compare the classical SIC row with genie-aided cancellation in the cached error-propagation study below.' },
];

function grid(levels: number[], scale = 1, cap = 2500): Cplx[] {
  const pts: Cplx[] = [];
  for (const a of levels) for (const b of levels) pts.push([scale * a, scale * b]);
  const stride = Math.max(1, Math.ceil(pts.length / cap));
  return pts.filter((_, i) => i % stride === 0);
}

export default function SicViz() {
  const lab = useLab();
  const run = lab.run;
  const [step, setStep] = useState(2);
  const [prop, setProp] = useState<any>(null);

  useEffect(() => {
    api.cachedErrorPropagation().then((r) => setProp(r.result)).catch(() => undefined);
  }, []);

  const n = run?.series.z2.length ?? 0;
  const idx = Math.min(lab.selectedSample, Math.max(0, n - 1));

  const traces = useMemo(() => {
    if (!run || !lab.validation) return [];
    const cfg = run.config;
    const amp1 = Math.sqrt(cfg.alpha1 * cfg.total_power);
    const amp2 = Math.sqrt((1 - cfg.alpha1) * cfg.total_power);
    const cons = lab.validation.constellation;
    const s = run.series;
    const sc = (pts: Cplx[], name: string, color: string, size = 4, symbol?: string) => ({
      type: 'scatter', mode: 'markers', name,
      x: pts.map((p) => p[0]), y: pts.map((p) => p[1]),
      marker: { size, color, opacity: 0.8, line: { width: 0 }, symbol },
      hoverinfo: 'name',
    });
    const idl = (pts: Cplx[], name: string) => ({
      type: 'scatter', mode: 'markers', name,
      x: pts.map((p) => p[0]), y: pts.map((p) => p[1]),
      marker: { size: 3, color: '#111827', opacity: 0.5, line: { width: 0 } }, hoverinfo: 'skip',
    });
    const tru = (pts: Cplx[], name: string) => sc(pts, name, '#dc2626', 8, 'x');
    const cur = (p?: Cplx) => (p ? { type: 'scatter', mode: 'markers', name: 'selected', x: [p[0]], y: [p[1]],
      marker: { size: 13, symbol: 'diamond-open', color: '#f59e0b', line: { width: 2 } } } : null);
    const comp = grid(lab.validation.composite_axis_levels);
    switch (step) {
      case 1: return [sc(s.y2, 'y₂ observed', '#6250d6'), cur(s.y2[idx])].filter(Boolean);
      case 2: return [idl(comp, 'ideal superimposed'), sc(s.z2, 'z₂ equalised', '#2a78d6'), cur(s.z2[idx])].filter(Boolean);
      case 3: return [idl(grid(cons.m1.axis_levels), '64-QAM ideal'), sc(s.sic_rx2.s1_hat, 'ŝ₁ decision', '#2a78d6'), tru(s.s1, 'true s₁ (diagnostic)'), cur(s.sic_rx2.s1_hat[idx])].filter(Boolean);
      case 4: {
        const rec = s.sic_rx2.s1_hat.map(([a, b]): Cplx => [amp1 * a, amp1 * b]);
        const trueRec = s.s1.map(([a, b]): Cplx => [amp1 * a, amp1 * b]);
        return [sc(s.z2, 'z₂', '#6250d6', 3), sc(trueRec, '√(α₁P)·s₁ true (diagnostic)', '#dc2626', 4), sc(rec, '√(α₁P)·ŝ₁ reconstruction', '#1baf7a', 5), cur(rec[idx])].filter(Boolean);
      }
      case 5: return [idl(grid(cons.m2.axis_levels, amp2), '√(α₂P)·256-QAM ideal'), sc(s.sic_rx2.residual, 'residual r₂', '#e87ba4'), cur(s.sic_rx2.residual[idx])].filter(Boolean);
      case 6: return [idl(grid(cons.m2.axis_levels), '256-QAM ideal'), sc(s.sic_rx2.s2_hat, 'ŝ₂ decision', '#eb6834', 3), tru(s.s2, 'true s₂ (diagnostic)'), cur(s.sic_rx2.s2_hat[idx])].filter(Boolean);
      case 7: return [idl(grid(cons.m2.axis_levels), '256-QAM ideal'), sc(s.sic_rx2.s2_hat, 'ŝ₂', '#eb6834', 3), tru(s.s2, 'true s₂'), cur(s.sic_rx2.s2_hat[idx])].filter(Boolean);
    }
    return [];
  }, [run, lab.validation, step, idx]);

  if (!run) {
    return (
      <div className="p-4 md:p-6">
        <EmptyState title="No SIC trace yet" action={<PrimaryButton onClick={() => lab.navigate('studio')}>Run a simulation first</PrimaryButton>}>
          Steps are driven by SICDetector.trace() on your live run — the same arithmetic as the SIC baseline detector.
        </EmptyState>
      </div>
    );
  }

  const s = run.series;
  const sampledCorrect = s.s1_correct_at_rx2.filter(Boolean).length;
  const sicMetrics = run.detectors['sic'];
  const cur1 = STEPS.find((x) => x.id === step)!;
  const propRows: any[] = prop?.main ?? [];
  const nearestProp = propRows.length
    ? propRows.reduce((best: any, r: any) => (Math.abs(r.snr_db - run.snr_db) < Math.abs(best.snr_db - run.snr_db) ? r : best), propRows[0])
    : null;

  return (
    <div className="p-4 md:p-6 space-y-4 max-w-7xl mx-auto">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h1 className="text-xl font-semibold">SIC Visualization — Receiver 2</h1>
        <HelpButton topic="sic" label="SIC maths" />
      </div>
      <Eq>ŝ₁ = Q₆₄((y₂/ĥ₂)/√(α₁P)) · r₂ = y₂ − √(α₁P)·ĥ₂·ŝ₁ · ŝ₂ = Q₂₅₆((r₂/ĥ₂)/√(α₂P))</Eq>

      <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="SIC step">
        {STEPS.map((st) => (
          <button key={st.id} role="tab" aria-selected={step === st.id} onClick={() => setStep(st.id)}
            className={`rounded-md px-2.5 py-1.5 text-xs border ${step === st.id ? 'bg-teal-700 text-white border-teal-700 dark:bg-teal-600' : 'nw-line'}`}>
            {st.id}. {st.title}
          </button>
        ))}
        <span className="ml-auto flex gap-1">
          <GhostButton onClick={() => setStep(Math.max(1, step - 1))} disabled={step === 1}><ChevronLeft size={14} /></GhostButton>
          <GhostButton onClick={() => setStep(Math.min(7, step + 1))} disabled={step === 7}><ChevronRight size={14} /></GhostButton>
        </span>
      </div>

      <section className="nw-surface rounded-lg p-3">
        <SectionTitle>{cur1.id}. {cur1.title}</SectionTitle>
        <Eq>{cur1.math}</Eq>
        <p className="text-sm nw-ink2 my-2">{cur1.text}</p>
        <PlotlyChart data={traces} revision={`${step}-${idx}`}
          layout={{ width: 640, height: 560, autosize: false, xaxis: { title: 'In-phase', zeroline: true }, yaxis: { title: 'Quadrature', zeroline: true, scaleanchor: 'x' }, margin: { t: 8, r: 12, b: 40, l: 48 } }} />
        <div className="flex flex-wrap items-center gap-3 mt-1">
          <label className="text-xs flex items-center gap-2 flex-1 min-w-52">Sample
            <input type="range" className="flex-1" min={0} max={Math.max(0, n - 1)} value={idx}
              aria-label="SIC sample" onChange={(e) => lab.setSelectedSample(Number(e.target.value))} />
          </label>
          <Badge tone={s.s1_correct_at_rx2[idx] ? 'ok' : 'err'}>ŝ₁ correct: {s.s1_correct_at_rx2[idx] ? 'yes' : 'no'}</Badge>
          <span className="text-xs nw-ink2">global #{run.sample_indices[idx]}</span>
        </div>
        <Provenance text={run.provenance} />
      </section>

      <div className="grid md:grid-cols-2 gap-4">
        <section className="nw-surface rounded-lg p-4">
          <SectionTitle>Cancellation quality (this run)</SectionTitle>
          <p className="text-sm">Stage-1 correct in sampled trace: <strong>{sampledCorrect} / {n}</strong> ({((sampledCorrect / Math.max(1, n)) * 100).toFixed(1)}%).</p>
          {sicMetrics ? (
            <p className="text-sm mt-1">Full-run SIC: User-1 BER <span className="font-mono">{sicMetrics.user1.ber.toExponential(3)}</span> (at Rx1 direct detection), User-2 BER after SIC <span className="font-mono">{sicMetrics.user2.ber.toExponential(3)}</span> over {sicMetrics.user2.n_symbols.toLocaleString()} symbols.</p>
          ) : <p className="text-sm nw-ink2 mt-1">SIC detector was not part of this run — enable the SIC node and re-run to populate full-run counters.</p>}
          <p className="text-xs nw-ink2 mt-2">Incorrect cancellation is expected whenever ŝ₁ is wrong — by noise at low SNR, or structurally when α₁ is below the separability threshold (error floor). The visualization never assumes perfect SIC.</p>
        </section>

        <section className="nw-surface rounded-lg p-4">
          <SectionTitle>Error propagation (cached study, α₁*=0.9844)</SectionTitle>
          {nearestProp ? (
            <div className="text-sm space-y-1">
              <p>Nearest cached SNR {nearestProp['snr_db']} dB: P(ŝ₁ wrong at Rx2) = <span className="font-mono">{nearestProp['P(s1 wrong at Rx2)'].toExponential(2)}</span></p>
              <p>BER₂ | ŝ₁ correct = <span className="font-mono">{nearestProp['BER2 | s1 correct'].toExponential(2)}</span> · | ŝ₁ wrong = <span className="font-mono">{nearestProp['BER2 | s1 wrong'].toExponential(2)}</span></p>
              <p>Share of User-2 errors from propagation: <strong>{(nearestProp['share of U2 errors caused by propagation'] * 100).toFixed(1)}%</strong> · genie SIC BER₂ = <span className="font-mono">{nearestProp['BER2 genie SIC'].toExponential(2)}</span></p>
              <p className="text-[11px] nw-ink2 font-mono mt-2">results/part2_error_propagation.json (Monte Carlo, scripts/part2_sic_baseline.py)</p>
            </div>
          ) : <p className="text-sm nw-ink2">Loading cached study…</p>}
          <p className="text-xs nw-ink2 mt-2">Why two receivers differ: User 1 only direct-detects (its signal dominates); User 2 must first remove User 1 to reach its weaker signal — hence SIC at Receiver 2 only.</p>
        </section>
      </div>
    </div>
  );
}
