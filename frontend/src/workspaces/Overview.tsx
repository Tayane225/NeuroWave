// Overview dashboard: platform status, headline cached BER results, quick
// actions and the last live run summary. All numbers come from the API or
// the cached studies in results/ — nothing is computed here.

import { useEffect, useState } from 'react';
import { ArrowRight, FlaskConical, Gauge, Play } from 'lucide-react';
import { api } from '../api/client';
import { useLab } from '../context/LabContext';
import { Badge, GhostButton, PrimaryButton, SectionTitle, Stat } from '../components/ui';
import type { CachedBer } from '../types';

export default function Overview() {
  const lab = useLab();
  const [ber, setBer] = useState<CachedBer | null>(null);
  const [berErr, setBerErr] = useState<string | null>(null);

  useEffect(() => {
    api.cachedBer('main').then(setBer).catch((e) => setBerErr(e instanceof Error ? e.message : String(e)));
  }, []);

  const lastIdx = ber ? ber.result.snr_db.length - 1 : -1;
  const pick = (name: string) => ber?.result.detectors[name];

  return (
    <div className="p-4 md:p-6 space-y-6 max-w-7xl mx-auto">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">NeuroWave — Interactive Wireless Intelligence Laboratory</h1>
        <p className="nw-ink2 text-sm mt-1 max-w-3xl">
          A visual laboratory over the real NeuroWave engine: design a two-user downlink NOMA system on the
          canvas, execute seeded simulations, inspect signals and SIC step by step, examine the actual neural
          detectors, and compare measured BER — every number on this page comes from the simulation engine or
          from the cached measured studies in <span className="font-mono">results/</span>.
        </p>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <Stat label="Backend" value={lab.backendOk === null ? '…' : lab.backendOk ? 'Connected' : 'Offline'}
          sub={lab.backendOk ? 'FastAPI service over neurowave engine' : 'Start with: python backend/run.py'} />
        <Stat label="Engine version" value={lab.systemInfo?.engine_version ?? '—'} sub="neurowave Python library" />
        <Stat label="Checkpoints" value={String(lab.models.length)} sub="trained detectors in models/ registry" />
        <Stat label="Scenarios" value={String(lab.scenarios.length)} sub="main · spec · qpsk · a090 · a095" />
      </div>

      <section className="nw-surface rounded-lg p-4">
        <SectionTitle right={<button className="text-xs nw-accent hover:underline" onClick={() => lab.navigate('performance')}>Open Performance Analysis</button>}>
          Headline measured results — BER at {ber ? `${ber.result.snr_db[lastIdx]} dB` : '…'} (cached study, α₁*=0.9844)
        </SectionTitle>
        {berErr ? <p className="text-sm text-red-600 dark:text-red-300">{berErr}</p> : null}
        {ber ? (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead><tr className="text-left nw-ink2 text-xs">
                <th className="py-1 pr-3">Detector</th><th className="py-1 pr-3">User 1 BER</th><th className="py-1">User 2 BER</th>
              </tr></thead>
              <tbody>
                {['SIC', 'Bitwise MAP', 'NeuroWave AxisNet', 'DeepSIC (Option B)', 'DNN-MLP 2x64 (spec)'].map((name) => {
                  const d = pick(name);
                  if (!d) return null;
                  return (
                    <tr key={name} className="border-t nw-line">
                      <td className="py-1.5 pr-3 font-medium">{name}</td>
                      <td className="py-1.5 pr-3 font-mono">{d.ber1[lastIdx].toExponential(2)}</td>
                      <td className="py-1.5 font-mono">{d.ber2[lastIdx].toExponential(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="text-[11px] nw-ink2 mt-2 font-mono">{ber.provenance} · {ber.source_file}</p>
          </div>
        ) : <p className="text-sm nw-ink2">Loading cached study results…</p>}
        <p className="text-xs nw-ink2 mt-3">
          With the max-min-distance power split (α₁*=0.9844) SIC is already optimal and AxisNet matches the
          bit-wise MAP bound. At the specification example α₁=0.8, SIC has an error floor and the learned
          detector removes it — reproduce both in the Studio by switching presets.
        </p>
      </section>

      <div className="grid md:grid-cols-3 gap-3">
        <div className="nw-surface rounded-lg p-4">
          <FlaskConical className="nw-accent mb-2" size={20} />
          <p className="font-medium">Design on the canvas</p>
          <p className="text-xs nw-ink2 mt-1">Build the two-user chain node by node. Parameters validated by the engine before anything runs.</p>
          <GhostButton onClick={() => lab.navigate('studio')}><ArrowRight size={14} /> Open Studio</GhostButton>
        </div>
        <div className="nw-surface rounded-lg p-4">
          <Play className="nw-accent mb-2" size={20} />
          <p className="font-medium">Run &amp; inspect signals</p>
          <p className="text-xs nw-ink2 mt-1">Execute a seeded simulation, then walk the constellation, waveform and SIC steps sample by sample.</p>
          <GhostButton onClick={() => lab.navigate('signal')}><ArrowRight size={14} /> Signal Visualization</GhostButton>
        </div>
        <div className="nw-surface rounded-lg p-4">
          <Gauge className="nw-accent mb-2" size={20} />
          <p className="font-medium">Compare detectors</p>
          <p className="text-xs nw-ink2 mt-1">BER vs SNR for SIC, joint ML, MAP and every trained network — from cached studies and live sweeps.</p>
          <GhostButton onClick={() => lab.navigate('performance')}><ArrowRight size={14} /> Performance</GhostButton>
        </div>
      </div>

      {lab.run ? (
        <section className="nw-surface rounded-lg p-4">
          <SectionTitle>Last live run</SectionTitle>
          <p className="text-sm">
            SNR {lab.run.snr_db} dB · {lab.run.n_symbols.toLocaleString()} symbols · seed {lab.run.seed} ·{' '}
            {Object.values(lab.run.detectors).map((d) => `${d.name} BER ${d.user1.ber.toExponential(2)}/${d.user2.ber.toExponential(2)}`).join(' · ')}
          </p>
          <div className="mt-3 flex gap-2">
            <PrimaryButton onClick={() => lab.navigate('signal')}>Inspect signals</PrimaryButton>
            <GhostButton onClick={() => lab.navigate('sic')}>Walk through SIC</GhostButton>
          </div>
        </section>
      ) : null}

      {lab.systemInfo ? (
        <section className="nw-surface rounded-lg p-4">
          <SectionTitle>Platform scope &amp; honesty notes</SectionTitle>
          <ul className="text-xs nw-ink2 space-y-1 list-disc pl-5">
            {lab.systemInfo.unsupported.map((s) => <li key={s}>{s}</li>)}
            <li>Receiver-observable quantities are labelled separately from simulation diagnostics (ground truth) everywhere.</li>
          </ul>
          <p className="mt-3"><Badge tone="accent">Single-user local laboratory — no accounts</Badge></p>
        </section>
      ) : null}
    </div>
  );
}
