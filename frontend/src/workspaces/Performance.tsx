// Performance Analysis workspace: cached-study charts/tables (BER vs SNR,
// power sweep, complexity, error propagation) and live-run/sweep results,
// with Plotly PNG/SVG export and CSV download of the served data.

import { useEffect, useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import { api } from '../api/client';
import PlotlyChart from '../components/PlotlyChart';
import { Badge, EmptyState, Field, GhostButton, HelpButton, PrimaryButton, Provenance, SectionTitle } from '../components/ui';
import { useLab } from '../context/LabContext';
import type { CachedBer } from '../types';

type Tab = 'ber' | 'alpha' | 'complexity' | 'propagation' | 'live';

const DET_COLORS: Record<string, string> = {
  'SIC': '#2a78d6', 'Joint ML': '#6250d6', 'Bitwise MAP': '#52514e',
  'NeuroWave AxisNet': '#eb6834', 'DeepSIC (Option B)': '#1baf7a',
  'DNN-MLP 2x64 (spec)': '#eda100',
};

function downloadCsv(filename: string, rows: string[][]) {
  const csv = rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(',')).join('\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

export default function Performance() {
  const lab = useLab();
  const [tab, setTab] = useState<Tab>('ber');
  const [scenario, setScenario] = useState('main');
  const [user, setUser] = useState<1 | 2>(1);
  const [ber, setBer] = useState<CachedBer | null>(null);
  const [alpha, setAlpha] = useState<any>(null);
  const [alphaSnr, setAlphaSnr] = useState(50);
  const [complexity, setComplexity] = useState<any>(null);
  const [prop, setProp] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [jobId, setJobId] = useState('');
  const [sweep, setSweep] = useState<any>(null);
  const [sweepErr, setSweepErr] = useState<string | null>(null);

  useEffect(() => {
    setErr(null);
    api.cachedBer(scenario).then(setBer).catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, [scenario]);

  useEffect(() => {
    api.cachedAlpha().then((r) => setAlpha(r.result)).catch(() => undefined);
    api.cachedComplexity().then((r) => setComplexity(r.result)).catch(() => undefined);
    api.cachedErrorPropagation().then((r) => setProp(r.result)).catch(() => undefined);
  }, []);

  const berTraces = useMemo(() => {
    if (!ber) return [];
    const key = user === 1 ? 'ber1' : 'ber2';
    const out = Object.entries(ber.result.detectors).map(([name, d]) => ({
      type: 'scatter', mode: 'lines+markers', name,
      x: ber.result.snr_db, y: d[key].map((v) => (v > 0 ? v : null)),
      line: { color: DET_COLORS[name] }, marker: { color: DET_COLORS[name] },
    }));
    const theory = ber.result.theory?.['SIC (exact)'];
    if (theory) {
      out.push({
        type: 'scatter', mode: 'lines', name: 'SIC (exact theory)',
        x: theory.snr_db, y: theory[user === 1 ? 'ber1' : 'ber2'],
        line: { color: '#111827', dash: 'dot', width: 1.2 }, marker: { color: '#111827' },
      } as any);
    }
    return out;
  }, [ber, user]);

  const alphaTraces = useMemo(() => {
    if (!alpha) return [];
    const j = alpha.snr_db.indexOf(alphaSnr);
    if (j < 0) return [];
    const grid = (alpha.grid as number[]).map((a) => 1 - a);
    const u = user - 1;
    const out: any[] = [
      { type: 'scatter', mode: 'lines', name: 'SIC (exact)', x: grid, y: (alpha.sic as number[][][]).map((r) => r[j][u]), line: { color: '#2a78d6' } },
      { type: 'scatter', mode: 'lines', name: 'Joint ML (exact)', x: grid, y: (alpha.ml as number[][][]).map((r) => r[j][u]), line: { color: '#6250d6' } },
    ];
    for (const row of alpha.mc ?? []) {
      for (const name of ['Bitwise MAP', 'NeuroWave AxisNet']) {
        const d = row.results?.detectors?.[name];
        if (d) {
          out.push({
            type: 'scatter', mode: 'markers', name: `${name} (MC)`,
            x: [1 - row.alpha1], y: [d[user === 1 ? 'ber1' : 'ber2'][j]],
            marker: { color: name === 'Bitwise MAP' ? '#52514e' : '#eb6834', size: 8, symbol: name === 'Bitwise MAP' ? 'circle' : 'square' },
          });
        }
      }
    }
    return out;
  }, [alpha, alphaSnr, user]);

  const sweepTraces = useMemo(() => {
    if (!sweep) return [];
    const key = user === 1 ? 'ber1' : 'ber2';
    return Object.entries(sweep.detectors ?? {}).map(([name, d]: any) => ({
      type: 'scatter', mode: 'lines+markers', name, x: sweep.snr_db, y: d[key],
    }));
  }, [sweep, user]);

  const loadSweep = async () => {
    setSweepErr(null);
    try {
      const r = await api.jobResult(jobId.trim());
      if (!r.result) { setSweepErr(r.note ?? 'No numeric result for this job.'); return; }
      setSweep(r.result);
    } catch (e) { setSweepErr(e instanceof Error ? e.message : String(e)); }
  };

  const [sweepBusy, setSweepBusy] = useState(false);
  const startSweep = async () => {
    setSweepBusy(true); setSweepErr(null);
    try {
      const job = await api.submitSweep({
        config: lab.config, snr_db: [0, 10, 20, 30, 40, 50, 60],
        detectors: lab.detectors.length ? lab.detectors : ['sic'], seed: lab.runParams.seed,
        min_errors: 100, min_symbols: 50000, max_symbols: 300000,
      });
      setJobId(job.id);
      lab.setLastJob({ id: job.id, kind: 'sweep', status: job.status });
      const deadline = Date.now() + 10 * 60_000;
      while (Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 2000));
        const v = await api.getJob(job.id);
        lab.setLastJob({ id: v.id, kind: 'sweep', status: v.status });
        if (v.status === 'completed' || v.status === 'cancelled') {
          const r = await api.jobResult(job.id);
          if (r.result) setSweep(r.result);
          break;
        }
        if (v.status === 'failed') { setSweepErr(v.error ?? 'sweep failed'); break; }
      }
    } catch (e) { setSweepErr(e instanceof Error ? e.message : String(e)); }
    finally { setSweepBusy(false); }
  };

  const tabs: { id: Tab; label: string }[] = [
    { id: 'ber', label: 'BER vs SNR (cached)' },
    { id: 'alpha', label: 'Power allocation (cached)' },
    { id: 'complexity', label: 'Complexity (cached)' },
    { id: 'propagation', label: 'SIC error propagation' },
    { id: 'live', label: 'Live runs & sweeps' },
  ];

  return (
    <div className="p-4 md:p-6 space-y-4 max-w-7xl mx-auto">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h1 className="text-xl font-semibold">Performance Analysis</h1>
        <HelpButton topic="ber-ser" label="BER/SER & confidence" />
      </div>

      <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Performance view">
        {tabs.map((t) => (
          <button key={t.id} role="tab" aria-selected={tab === t.id} onClick={() => setTab(t.id)}
            className={`rounded-md px-2.5 py-1.5 text-xs border ${tab === t.id ? 'bg-teal-700 text-white border-teal-700 dark:bg-teal-600' : 'nw-line'}`}>
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'ber' && (
        <section className="nw-surface rounded-lg p-4 space-y-3">
          <SectionTitle right={<>
            <select className="!w-32" value={scenario} onChange={(e) => setScenario(e.target.value)} aria-label="Scenario">
              <option value="main">main (α₁*=0.9844)</option>
              <option value="spec">spec (α₁=0.8)</option>
              <option value="qpsk">qpsk</option>
            </select>{' '}
            <GhostButton onClick={() => setUser(user === 1 ? 2 : 1)}>User {user} → switch</GhostButton>
          </>}>BER vs SNR — User {user} (log scale)</SectionTitle>
          {err ? <p className="text-sm text-red-600 dark:text-red-300">{err}</p> : null}
          {ber ? (
            <>
              <PlotlyChart data={berTraces} layout={{ xaxis: { title: 'SNR = 10·log₁₀(P/σ²) [dB]' }, yaxis: { type: 'log', title: 'BER', range: [-5.5, -0.2] } }} />
              <Provenance text={`${ber.provenance} · ${ber.source_file} · config α₁=${ber.result.config.alpha1} ${ber.result.config.m1}/${ber.result.config.m2}-QAM`} />
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead><tr className="text-left nw-ink2">
                    <th className="py-1 pr-3">Detector</th>
                    {ber.result.snr_db.filter((s) => [0, 20, 40, 60].includes(s) || s === ber.result.snr_db[ber.result.snr_db.length - 1]).map((s) => (
                      <th key={s} className="py-1 pr-3">errors @{s} dB</th>
                    ))}
                    <th className="py-1">symbols @{ber.result.snr_db[ber.result.snr_db.length - 1]} dB</th>
                  </tr></thead>
                  <tbody>
                    {Object.entries(ber.result.detectors).map(([name, d]) => {
                      const picks = ber.result.snr_db.map((s, i) => ({ s, i })).filter(({ s }) => [0, 20, 40, 60].includes(s) || s === ber.result.snr_db[ber.result.snr_db.length - 1]);
                      return (
                        <tr key={name} className="border-t nw-line">
                          <td className="py-1.5 pr-3">{name}</td>
                          {picks.map(({ i }) => {
                            const e = user === 1 ? d.err1[i] : d.err2[i];
                            return <td key={i} className="py-1.5 pr-3 font-mono">{e.toLocaleString()}{e < 30 ? ' *' : ''}</td>;
                          })}
                          <td className="py-1.5 font-mono">{ber.result.n_symbols[ber.result.n_symbols.length - 1]?.toLocaleString()}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="text-[11px] nw-ink2">* fewer than 30 observed errors — treat the point as low-confidence. Export this chart as PNG/SVG from the Plotly toolbar; CSV export below.</p>
              <GhostButton onClick={() => downloadCsv(`ber_${scenario}_user${user}.csv`, [
                ['snr_db', ...Object.keys(ber.result.detectors)],
                ...ber.result.snr_db.map((s, i) => [String(s), ...Object.values(ber.result.detectors).map((d) => String((user === 1 ? d.ber1 : d.ber2)[i]))]),
              ])}><Download size={14} /> CSV (User {user})</GhostButton>
            </>
          ) : <p className="text-sm nw-ink2">Loading cached study…</p>}
        </section>
      )}

      {tab === 'alpha' && (
        <section className="nw-surface rounded-lg p-4 space-y-3">
          <SectionTitle right={<>
            <select className="!w-28" value={alphaSnr} onChange={(e) => setAlphaSnr(Number(e.target.value))} aria-label="SNR">
              <option value={40}>40 dB</option><option value={50}>50 dB</option>
            </select>{' '}
            <GhostButton onClick={() => setUser(user === 1 ? 2 : 1)}>User {user} → switch</GhostButton>
          </>}>BER vs power split α₂ — User {user} at {alphaSnr} dB</SectionTitle>
          {alpha ? (
            <>
              <PlotlyChart data={alphaTraces} layout={{ xaxis: { type: 'log', title: 'α₂ = 1 − α₁ (User-2 power, log scale)' }, yaxis: { type: 'log', title: 'BER', range: [-4, -0.2] } }} />
              <Provenance text="results/p4_alpha.json — exact semi-analytic curves + Monte Carlo markers (common random numbers)." />
              {alpha.sic_optimum ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead><tr className="text-left nw-ink2"><th className="py-1 pr-3">SNR</th><th className="py-1 pr-3">SIC min-max α₁</th><th className="py-1 pr-3">(BER₁, BER₂)</th><th className="py-1 pr-3">SIC min-sum α₁</th><th className="py-1">(BER₁, BER₂)</th></tr></thead>
                    <tbody>
                      {Object.entries(alpha.sic_optimum).map(([snr, o]: any) => (
                        <tr key={snr} className="border-t nw-line">
                          <td className="py-1.5 pr-3">{snr} dB</td>
                          <td className="py-1.5 pr-3 font-mono">{o.minmax_alpha1.toFixed(4)}</td>
                          <td className="py-1.5 pr-3 font-mono">({o.minmax_ber[0].toExponential(2)}, {o.minmax_ber[1].toExponential(2)})</td>
                          <td className="py-1.5 pr-3 font-mono">{o.minsum_alpha1.toFixed(4)}</td>
                          <td className="py-1.5 font-mono">({o.minsum_ber[0].toExponential(2)}, {o.minsum_ber[1].toExponential(2)})</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </>
          ) : <p className="text-sm nw-ink2">Loading…</p>}
        </section>
      )}

      {tab === 'complexity' && (
        <section className="nw-surface rounded-lg p-4">
          <SectionTitle>Computational complexity (measured)</SectionTitle>
          {complexity ? (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="text-left nw-ink2 text-xs"><th className="py-1 pr-3">Detector</th><th className="py-1 pr-3">Parameters</th><th className="py-1 pr-3">MACs/mult</th><th className="py-1 pr-3">exp/sin</th><th className="py-1 pr-3">Comparisons</th><th className="py-1">Latency µs/sym</th></tr></thead>
                <tbody>
                  {complexity.rows.map((r: any) => (
                    <tr key={r.detector} className="border-t nw-line">
                      <td className="py-1.5 pr-3">{r.detector}</td>
                      <td className="py-1.5 pr-3 font-mono">{r.params.toLocaleString()}</td>
                      <td className="py-1.5 pr-3 font-mono">{r.macs.toLocaleString()}</td>
                      <td className="py-1.5 pr-3 font-mono">{r.transcendental}</td>
                      <td className="py-1.5 pr-3 font-mono">{r.comparisons}</td>
                      <td className="py-1.5 font-mono">{r.latency_us.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <Provenance text={`results/p4_complexity.json · best-of-7 latency, batch 200k symbols, ${complexity.threads} CPU thread(s) at measurement time.`} />
            </div>
          ) : <p className="text-sm nw-ink2">Loading…</p>}
        </section>
      )}

      {tab === 'propagation' && (
        <section className="nw-surface rounded-lg p-4">
          <SectionTitle>SIC error propagation (cached)</SectionTitle>
          {prop ? (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead><tr className="text-left nw-ink2"><th className="py-1 pr-3">Scenario</th><th className="py-1 pr-3">SNR</th><th className="py-1 pr-3">P(ŝ₁ wrong)</th><th className="py-1 pr-3">BER₂|correct</th><th className="py-1 pr-3">BER₂|wrong</th><th className="py-1 pr-3">Propagation share</th><th className="py-1">Genie BER₂</th></tr></thead>
                <tbody>
                  {Object.entries(prop).flatMap(([scn, rows]: any) => (rows as any[]).filter((r) => [0, 20, 40, 60].includes(r.snr_db) || r.snr_db === 36).map((r: any) => (
                    <tr key={`${scn}-${r.snr_db}`} className="border-t nw-line">
                      <td className="py-1.5 pr-3">{scn}</td>
                      <td className="py-1.5 pr-3 font-mono">{r.snr_db} dB</td>
                      <td className="py-1.5 pr-3 font-mono">{r['P(s1 wrong at Rx2)'].toExponential(2)}</td>
                      <td className="py-1.5 pr-3 font-mono">{r['BER2 | s1 correct'].toExponential(2)}</td>
                      <td className="py-1.5 pr-3 font-mono">{r['BER2 | s1 wrong'].toExponential(2)}</td>
                      <td className="py-1.5 pr-3 font-mono">{(r['share of U2 errors caused by propagation'] * 100).toFixed(1)}%</td>
                      <td className="py-1.5 font-mono">{r['BER2 genie SIC'].toExponential(2)}</td>
                    </tr>
                  )))}
                </tbody>
              </table>
              <Provenance text="results/part2_error_propagation.json — genie cancellation uses the true s₁ on identical samples." />
            </div>
          ) : <p className="text-sm nw-ink2">Loading…</p>}
        </section>
      )}

      {tab === 'live' && (
        <div className="space-y-4">
          <section className="nw-surface rounded-lg p-4 space-y-3">
            <SectionTitle>Load a BER-sweep job result</SectionTitle>
            <p className="text-sm nw-ink2">Run a coarse BER-vs-SNR sweep (0–60 dB, your current Designer config + Studio detectors) as a background job, or load any sweep job by ID. Last job: <span className="font-mono">{lab.lastJob?.id ?? '—'}</span></p>
            <div><PrimaryButton onClick={startSweep} disabled={sweepBusy}>{sweepBusy ? 'Sweep running…' : 'Start BER sweep (current config)'}</PrimaryButton></div>
            <div className="flex gap-2 items-end flex-wrap">
              <div className="w-80">
                <Field label="Job ID"><input type="text" value={jobId} onChange={(e) => setJobId(e.target.value)} placeholder="sweep job id" /></Field>
              </div>
              <PrimaryButton onClick={loadSweep} disabled={!jobId.trim()}>Load result</PrimaryButton>
              <GhostButton onClick={() => setUser(user === 1 ? 2 : 1)}>User {user} → switch</GhostButton>
            </div>
            {sweepErr ? <p className="text-sm text-red-600 dark:text-red-300">{sweepErr}</p> : null}
            {sweep ? (
              <>
                <PlotlyChart data={sweepTraces} layout={{ xaxis: { title: 'SNR [dB]' }, yaxis: { type: 'log', title: `BER (User ${user})`, range: [-6, -0.2] } }} />
                <Provenance text={`live sweep job · config α₁=${sweep.config?.alpha1} · symbols/point ${JSON.stringify(sweep.n_symbols)}`} />
                {sweep.theory ? <p className="text-xs nw-ink2">Exact-theory curves were attached by the producing study where available; this live payload carries Monte Carlo BER only.</p> : null}
              </>
            ) : null}
          </section>

          <section className="nw-surface rounded-lg p-4">
            <SectionTitle>Current live run (single SNR)</SectionTitle>
            {lab.run ? (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead><tr className="text-left nw-ink2 text-xs"><th className="py-1 pr-3">Detector</th><th className="py-1 pr-3">User</th><th className="py-1 pr-3">BER</th><th className="py-1 pr-3">SER</th><th className="py-1">Bit errors</th></tr></thead>
                  <tbody>
                    {Object.entries(lab.run.detectors).flatMap(([id, d]) => (['user1', 'user2'] as const).map((u) => (
                      <tr key={`${id}-${u}`} className="border-t nw-line">
                        <td className="py-1.5 pr-3">{d.name}</td><td className="py-1.5 pr-3">{u === 'user1' ? 1 : 2}</td>
                        <td className="py-1.5 pr-3 font-mono">{d[u].ber.toExponential(3)}{d[u].low_confidence ? ' *' : ''}</td>
                        <td className="py-1.5 pr-3 font-mono">{d[u].ser.toExponential(3)}</td>
                        <td className="py-1.5 font-mono">{d[u].bit_errors.toLocaleString()}</td>
                      </tr>
                    )))}
                  </tbody>
                </table>
                <p className="text-[11px] nw-ink2 mt-1">SNR {lab.run.snr_db} dB · {lab.run.n_symbols.toLocaleString()} symbols · seed {lab.run.seed}. * low confidence (&lt;30 errors).</p>
              </div>
            ) : <EmptyState title="No live run yet" action={<GhostButton onClick={() => lab.navigate('studio')}>Run in Studio</GhostButton>} />}
          </section>
          <p><Badge tone="neutral">SER is computed for live runs; cached studies stored BER only — SER is never back-filled for cached curves.</Badge></p>
        </div>
      )}
    </div>
  );
}
