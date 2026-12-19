import { useEffect, useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, Square } from 'lucide-react';
import PlotlyChart, { cplxXY } from '../components/PlotlyChart';
import { Badge, EmptyState, Field, GhostButton, HelpButton, PrimaryButton, Provenance, SectionTitle } from '../components/ui';
import { useLab } from '../context/LabContext';
import type { Cplx } from '../types';

type ViewId = 's1' | 's2' | 'x' | 'y2' | 'z2' | 's1hat' | 'residual' | 's2hat';

function productGrid(levels: number[], maxPoints = 2500): Cplx[] {
  const pts: Cplx[] = [];
  for (const a of levels) for (const b of levels) pts.push([a, b]);
  const stride = Math.max(1, Math.ceil(pts.length / maxPoints));
  return pts.filter((_, i) => i % stride === 0);
}

const fmtC = (p?: Cplx) => (p ? `${p[0].toFixed(3)} ${p[1] >= 0 ? '+' : '−'} ${Math.abs(p[1]).toFixed(3)}j` : '—');

export default function SignalViz() {
  const lab = useLab();
  const [view, setView] = useState<ViewId>('z2');
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const run = lab.run;
  const n = run?.series.s1.length ?? 0;
  const idx = Math.min(lab.selectedSample, Math.max(0, n - 1));

  useEffect(() => {
    if (!playing || n === 0) return;
    const t = window.setInterval(() => {
      lab.setSelectedSample((lab.selectedSample + 1) % n);
    }, 320 / speed);
    return () => window.clearInterval(t);
  }, [playing, speed, n, lab.selectedSample]); // eslint-disable-line

  const traces = useMemo(() => {
    if (!run || !lab.validation) return [];
    const cfg = run.config;
    const amp1 = Math.sqrt(cfg.alpha1 * cfg.total_power);
    const amp2 = Math.sqrt((1 - cfg.alpha1) * cfg.total_power);
    void amp2;
    const cons = lab.validation.constellation;
    const axesX = lab.validation.composite_axis_levels;
    const idealM1 = productGrid(cons.m1.axis_levels);
    const idealM2 = productGrid(cons.m2.axis_levels);
    const idealComposite = productGrid(axesX);
    const scatter = (pts: Cplx[], name: string, color: string, size = 4) => ({
      type: 'scatter', mode: 'markers', name,
      x: pts.map((p) => p[0]), y: pts.map((p) => p[1]),
      marker: { size, color, opacity: 0.75, line: { width: 0 } },
      hoverinfo: 'name',
    });
    const ideal = (pts: Cplx[], name: string) => ({
      type: 'scatter', mode: 'markers', name,
      x: pts.map((p) => p[0]), y: pts.map((p) => p[1]),
      marker: { size: 5, symbol: 'circle-open', color: 'rgba(0,0,0,0)', opacity: 0.9, line: { width: 0.8, color: '#111827' } },
      hoverinfo: 'skip',
    });
    const marks = (pts: Cplx[], name: string) => ({
      type: 'scatter', mode: 'markers', name,
      x: pts.map((p) => p[0]), y: pts.map((p) => p[1]),
      marker: { size: 9, symbol: 'x', color: '#dc2626', line: { width: 1.2 } },
      hoverinfo: 'skip',
    });
    const cur = (p?: Cplx) => (p ? { type: 'scatter', mode: 'markers', name: 'selected sample',
      x: [p[0]], y: [p[1]], marker: { size: 13, symbol: 'diamond-open', color: '#f59e0b', line: { width: 2 } } } : null);
    const s = run.series;
    switch (view) {
      case 's1': return [ideal(idealM1, `${cfg.m1}-QAM ideal`), scatter(s.s1, 's1 samples (diagnostic)', '#2a78d6'), cur(s.s1[idx])].filter(Boolean);
      case 's2': return [ideal(idealM2, `${cfg.m2}-QAM ideal`), scatter(s.s2, 's2 samples (diagnostic)', '#eb6834', 3), cur(s.s2[idx])].filter(Boolean);
      case 'x': return [ideal(idealComposite, 'superimposed grid (per-axis levels × itself)'), scatter(s.x, 'x samples (diagnostic)', '#1baf7a', 3), cur(s.x[idx])].filter(Boolean);
      case 'y2': return [scatter(s.y2, 'y2 = h2·x + n2 (observable)', '#6250d6'), cur(s.y2[idx])].filter(Boolean);
      case 'z2':
        return [ideal(idealComposite, 'ideal superimposed points'), scatter(s.z2, 'z2 = y2/h2_est (observable)', '#2a78d6', 4), cur(s.z2[idx])].filter(Boolean);
      case 's1hat': return [ideal(idealM1, `${cfg.m1}-QAM ideal`), scatter(s.sic_rx2.s1_hat, 'ŝ1 at Rx2 (receiver-computed)', '#2a78d6'), marks(s.s1, 'true s1 (diagnostic)'), cur(s.sic_rx2.s1_hat[idx])].filter(Boolean);
      case 'residual': {
        const scaledIdeal = idealM2.map(([a, b]): Cplx => [amp2 * a, amp2 * b]);
        void amp1;
        return [ideal(scaledIdeal, `√(α₂P)·${cfg.m2}-QAM ideal`), scatter(s.sic_rx2.residual, 'SIC residual (equalised)', '#e87ba4', 4), cur(s.sic_rx2.residual[idx])].filter(Boolean);
      }
      case 's2hat': return [ideal(idealM2, `${cfg.m2}-QAM ideal`), scatter(s.sic_rx2.s2_hat, 'ŝ2 at Rx2 (receiver-computed)', '#eb6834', 3), marks(s.s2, 'true s2 (diagnostic)'), cur(s.sic_rx2.s2_hat[idx])].filter(Boolean);
    }
  }, [run, lab.validation, view, idx]); // eslint-disable-line

  if (!run) {
    return (
      <div className="p-4 md:p-6">
        <EmptyState title="No simulation run yet"
          action={<PrimaryButton onClick={() => lab.navigate('studio')}>Open Studio and run</PrimaryButton>}>
          Signal views render sampled traces from a live, seeded <span className="font-mono">NomaDownlink.simulate()</span> run.
          Nothing here is pre-computed or illustrative.
        </EmptyState>
      </div>
    );
  }

  const s = run.series;
  const inRange = idx < n;
  const bitsStr = (b?: number[]) => (b ? b.join('') : '—');
  const sicDet = run.detections['sic'];
  const rx2Bits2 = sicDet?.bits2_hat_rx2[idx];
  const s2ok = rx2Bits2 ? rx2Bits2.every((b, i) => b === s.bits2[idx]?.[i]) : null;

  const axisRange = (() => {
    if (!lab.validation) return undefined;
    const pad = (vals: number[], f = 0.25) => {
      const lo = Math.min(...vals), hi = Math.max(...vals);
      const m = (hi - lo) * f || 0.5;
      return [lo - m, hi + m];
    };
    const cfg = run.config;
    const amp2v = Math.sqrt((1 - cfg.alpha1) * cfg.total_power);
    const cons = lab.validation.constellation;
    switch (view) {
      case 's1': case 's1hat': return pad(cons.m1.axis_levels);
      case 's2': case 's2hat': return pad(cons.m2.axis_levels);
      case 'residual': return pad(cons.m2.axis_levels.map((v) => v * amp2v));
      case 'y2': return pad(lab.validation.composite_axis_levels, 1.6);
      default: return pad(lab.validation.composite_axis_levels);
    }
  })();

  const views: { id: ViewId; label: string }[] = [
    { id: 's1', label: 's₁ transmitted' },
    { id: 's2', label: 's₂ transmitted' },
    { id: 'x', label: 'x superimposed' },
    { id: 'y2', label: 'y₂ received (raw)' },
    { id: 'z2', label: 'z₂ equalised' },
    { id: 's1hat', label: 'ŝ₁ (SIC stage 1)' },
    { id: 'residual', label: 'SIC residual' },
    { id: 's2hat', label: 'ŝ₂ detected' },
  ];

  return (
    <div className="p-4 md:p-6 space-y-4 max-w-7xl mx-auto">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h1 className="text-xl font-semibold">Signal Visualization</h1>
        <HelpButton topic="qam" label="QAM & Gray mapping" />
      </div>
      <p className="text-sm nw-ink2">
        Live run: SNR {run.snr_db} dB · {run.n_symbols.toLocaleString()} symbols · seed {run.seed} · showing {n} sampled points.
        <span className="font-mono">(diagnostic)</span> ground-truth fields exist only inside the simulator;
        <span className="font-mono">(observable)</span> fields are what a receiver could know.
      </p>

      <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Constellation view">
        {views.map((v) => (
          <button key={v.id} role="tab" aria-selected={view === v.id} onClick={() => setView(v.id)}
            className={`rounded-md px-2.5 py-1.5 text-xs border ${view === v.id ? 'bg-teal-700 text-white border-teal-700 dark:bg-teal-600' : 'nw-line'}`}>
            {v.label}
          </button>
        ))}
      </div>

      <section className="nw-surface rounded-lg p-3">
        <SectionTitle>Constellation — {views.find((v) => v.id === view)?.label}</SectionTitle>
        <PlotlyChart data={traces} revision={idx}
          onClickPoint={(pi) => { if (pi >= 0 && pi < n) lab.setSelectedSample(pi); }}
          layout={{
            width: 640, height: 560, autosize: false,
            xaxis: { title: 'In-phase', zeroline: true, range: axisRange },
            yaxis: { title: 'Quadrature', zeroline: true, scaleanchor: 'x', range: axisRange },
            margin: { t: 10, r: 12, b: 40, l: 48 },
          }} />
        <Provenance text={run.provenance} />
      </section>

      <section className="nw-surface rounded-lg p-4">
        <SectionTitle>Waveform / sample playback</SectionTitle>
        <div className="flex flex-wrap items-center gap-2">
          <GhostButton onClick={() => { setPlaying(false); lab.setSelectedSample(Math.max(0, idx - 1)); }} aria-label="Step back"><ChevronLeft size={15} /></GhostButton>
          {playing
            ? <GhostButton onClick={() => setPlaying(false)}><Pause size={14} /> Pause</GhostButton>
            : <PrimaryButton onClick={() => setPlaying(true)}><Play size={14} /> Play</PrimaryButton>}
          <GhostButton onClick={() => setPlaying(false)}><Square size={14} /> Stop</GhostButton>
          <GhostButton onClick={() => { setPlaying(false); lab.setSelectedSample(Math.min(n - 1, idx + 1)); }} aria-label="Step forward"><ChevronRight size={15} /></GhostButton>
          <label className="text-xs flex items-center gap-1.5">Speed
            <select className="!w-20" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Playback speed">
              <option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option><option value={4}>4×</option>
            </select>
          </label>
          <Badge tone="neutral">sample {inRange ? idx : '—'} / {n} (global #{run.sample_indices[idx] ?? '—'})</Badge>
        </div>
        <input type="range" className="w-full mt-3" min={0} max={Math.max(0, n - 1)} value={idx}
          aria-label="Sample timeline"
          onChange={(e) => { setPlaying(false); lab.setSelectedSample(Number(e.target.value)); }} />
        <div className="grid md:grid-cols-3 gap-4 mt-3 text-sm">
          <div>
            <p className="text-xs uppercase tracking-wide nw-ink2 mb-1">Transmitted (diagnostic)</p>
            <p className="font-mono text-xs">bits1 {bitsStr(s.bits1[idx])} · label {s.label1[idx]}</p>
            <p className="font-mono text-xs">bits2 {bitsStr(s.bits2[idx])} · label {s.label2[idx]}</p>
            <p className="font-mono text-xs">s₁ {fmtC(s.s1[idx])} · s₂ {fmtC(s.s2[idx])}</p>
            <p className="font-mono text-xs">x {fmtC(s.x[idx])}</p>
          </div>
          <div>
            <p className="text-xs uppercase tracking-wide nw-ink2 mb-1">Receiver-observable</p>
            <p className="font-mono text-xs">y₂ {fmtC(s.y2[idx])} · z₂ {fmtC(s.z2[idx])}</p>
            <p className="font-mono text-xs">ĥ₂ {fmtC(s.h2_est[idx])} · SNR_eff {(s.snr_eff2_db[idx] ?? 0).toFixed(1)} dB</p>
            <p className="font-mono text-xs">ŝ₁ {fmtC(s.sic_rx2.s1_hat[idx])} · residual {fmtC(s.sic_rx2.residual[idx])} · ŝ₂ {fmtC(s.sic_rx2.s2_hat[idx])}</p>
          </div>
          <div>
            <p className="text-xs uppercase tracking-wide nw-ink2 mb-1">Diagnostics &amp; verdicts</p>
            <p className="font-mono text-xs">h₂ {fmtC(s.h2[idx])} · n₂,true {fmtC(s.noise2_true[idx])}</p>
            <p className="text-xs">SIC stage-1 (Rx2) correct: <Badge tone={s.s1_correct_at_rx2[idx] ? 'ok' : 'err'}>{s.s1_correct_at_rx2[idx] ? 'yes' : 'no'}</Badge>
              {' '}ŝ₂ bits correct: <Badge tone={s2ok === null ? 'neutral' : s2ok ? 'ok' : 'err'}>{s2ok === null ? '—' : s2ok ? 'yes' : 'no'}</Badge></p>
            <p className="text-[11px] nw-ink2 mt-1">True h and true noise are simulator ground truth — a real receiver never sees them.</p>
          </div>
        </div>
      </section>

      <section className="nw-surface rounded-lg p-4">
        <SectionTitle>Run detectors (measured on this run)</SectionTitle>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead><tr className="text-left nw-ink2 text-xs"><th className="py-1 pr-3">Detector</th><th className="py-1 pr-3">User</th><th className="py-1 pr-3">BER</th><th className="py-1 pr-3">SER</th><th className="py-1 pr-3">Bit errors</th><th className="py-1">95% CI</th></tr></thead>
            <tbody>
              {Object.entries(run.detectors).flatMap(([id, d]) => (['user1', 'user2'] as const).map((u) => (
                <tr key={`${id}-${u}`} className="border-t nw-line">
                  <td className="py-1.5 pr-3 font-medium">{d.name}</td>
                  <td className="py-1.5 pr-3">{u === 'user1' ? '1' : '2'}</td>
                  <td className="py-1.5 pr-3 font-mono">{d[u].ber.toExponential(3)}{d[u].low_confidence ? ' *' : ''}</td>
                  <td className="py-1.5 pr-3 font-mono">{d[u].ser.toExponential(3)}</td>
                  <td className="py-1.5 pr-3 font-mono">{d[u].bit_errors.toLocaleString()} / {d[u].trials_bits.toLocaleString()}</td>
                  <td className="py-1.5 font-mono text-xs">[{d[u].ber_ci95[0].toExponential(2)}, {d[u].ber_ci95[1].toExponential(2)}]</td>
                </tr>
              )))}
            </tbody>
          </table>
        </div>
        <p className="text-[11px] nw-ink2 mt-2">* fewer than 30 bit errors — low statistical confidence. Intervals: Wilson 95% (backend).</p>
      </section>
    </div>
  );
}
