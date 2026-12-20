// NOMA System Designer workspace: the full physical-layer parameter form
// (users, power split with live separability feedback, channel/CSI, run
// limits). Edits the shared LabContext config; the backend validates.

import { AlertTriangle, Play } from 'lucide-react';
import { useLab } from '../context/LabContext';
import { Badge, Eq, Field, GhostButton, HelpButton, NumField, PrimaryButton, SectionTitle, SelectField, SliderField } from '../components/ui';
import type { SimulationConfig } from '../types';

export default function Designer() {
  const lab = useLab();
  const cfg = lab.config;
  const v = lab.validation;
  const orders = [4, 16, 64, 256];
  const fmtE = (x: number) => x.toExponential(2);

  return (
    <div className="p-4 md:p-6 max-w-7xl mx-auto space-y-5">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <div>
          <h1 className="text-xl font-semibold">NOMA System Designer</h1>
          <p className="text-sm nw-ink2 mt-0.5">Physical-layer configuration — the same object the Studio canvas edits.</p>
        </div>
        <div className="flex gap-1.5 flex-wrap">
          {lab.scenarios.map((s) => (
            <GhostButton key={s.key} onClick={() => lab.applyScenario(s.key)} title={s.description}>{s.key}</GhostButton>
          ))}
        </div>
      </div>

      <div className="nw-surface rounded-lg border-l-4 !border-l-amber-500 p-3 flex gap-2 text-sm" style={{ borderLeftColor: '#d97706' }}>
        <AlertTriangle size={16} className="shrink-0 mt-0.5 text-amber-600" />
        <p>
          <strong>Two users only.</strong> The engine implements exactly a two-user downlink
          (<span className="font-mono">x = √(α₁P)s₁ + √(α₂P)s₂</span>). Multi-user superposition with N&gt;2
          users is <em>not supported</em> and is not faked here. Square QAM orders {orders.join(', ')} only.
        </p>
      </div>

      <div className="grid lg:grid-cols-2 gap-4">
        <section className="nw-surface rounded-lg p-4 space-y-4">
          <SectionTitle right={<HelpButton topic="noma-model" />}>Users &amp; modulation</SectionTitle>
          <Eq>x = √(α₁P)·s₁ + √(α₂P)·s₂, α₁+α₂=1, E|s₁|²=E|s₂|²=1; yₖ = hₖx + nₖ</Eq>
          <div className="grid grid-cols-2 gap-3">
            <SelectField label="User 1 (weak) modulation" helpTopic="qam" value={String(cfg.m1)}
              onChange={(x) => lab.updateConfig({ m1: Number(x) })}
              options={orders.map((o) => ({ value: String(o), label: o === 4 ? 'QPSK' : `${o}-QAM` }))} />
            <SelectField label="User 2 (strong) modulation" helpTopic="qam" value={String(cfg.m2)}
              onChange={(x) => lab.updateConfig({ m2: Number(x) })}
              options={orders.map((o) => ({ value: String(o), label: o === 4 ? 'QPSK' : `${o}-QAM` }))} />
          </div>
          <SliderField label="Average channel E|h₁|²" helpTopic="channel" value={cfg.var_h1}
            onChange={(x) => lab.updateConfig({ var_h1: x })} min={0.05} max={4} step={0.05} format={(x) => x.toFixed(2)}
            hint="Average strength only — instantaneous |h| still fluctuates per symbol." />
          <SliderField label="Average channel E|h₂|²" helpTopic="channel" value={cfg.var_h2}
            onChange={(x) => lab.updateConfig({ var_h2: x })} min={0.05} max={4} step={0.05} format={(x) => x.toFixed(2)} />
        </section>

        <section className="nw-surface rounded-lg p-4 space-y-4">
          <SectionTitle right={<HelpButton topic="power-allocation" />}>Power allocation</SectionTitle>
          <Eq>separable ⇔ α₁/α₂ &gt; (L₂−1)²(M₁−1)/(M₂−1); uniform grid ⇔ α₁/α₂ = L₂²(M₁−1)/(M₂−1)</Eq>
          <SliderField label="α₁ — User-1 share" value={cfg.alpha1}
            onChange={(x) => lab.updateConfig({ alpha1: x })} min={0.5} max={0.999} step={0.0001} format={(x) => x.toFixed(4)} />
          <div className="grid grid-cols-2 gap-3">
            <NumField label="α₁ exact" value={cfg.alpha1} step={0.0001}
              onChange={(x) => lab.updateConfig({ alpha1: Math.min(0.9999, Math.max(0.0001, x)) })} />
            <NumField label="Total power P" value={cfg.total_power} step={0.1}
              onChange={(x) => lab.updateConfig({ total_power: Math.max(0.001, x) })} />
          </div>
          {v ? (
            <div className="text-sm space-y-1.5">
              <p>α₂ = <span className="font-mono">{v.allocation.alpha2.toFixed(4)}</span> (derived)</p>
              <p>SIC separability threshold α₁ &gt; <span className="font-mono">{v.allocation.separability_alpha1.toFixed(4)}</span></p>
              <p>Uniform-grid (max-min) α₁* = <span className="font-mono">{v.allocation.uniform_grid_alpha1.toFixed(4)}</span></p>
              <p>Guard margin <span className="font-mono">{v.allocation.sic_guard_margin.toFixed(4)}</span> →{' '}
                <Badge tone={v.allocation.sic_separable ? 'ok' : 'err'}>
                  {v.allocation.sic_separable ? 'SIC-separable' : 'Not separable — SIC error floor'}
                </Badge></p>
              <p className="nw-ink2 text-xs">Composite min distance {fmtE(v.allocation.composite_min_distance)} · U1 scaled d<sub>min</sub> {fmtE(v.allocation.user1_min_distance_scaled)} · U2 scaled d<sub>min</sub> {fmtE(v.allocation.user2_min_distance_scaled)}</p>
            </div>
          ) : <p className="text-sm nw-ink2">Validating…</p>}
          {v?.warnings.map((w) => (
            <p key={w.code} className={`text-xs ${w.level === 'error' ? 'text-red-600 dark:text-red-300' : 'text-amber-700 dark:text-amber-300'}`}>{w.message}</p>
          ))}
        </section>

        <section className="nw-surface rounded-lg p-4 space-y-4">
          <SectionTitle right={<HelpButton topic="channel" />}>Channel, noise &amp; CSI</SectionTitle>
          <Eq>SNR = 10·log₁₀(P/σ²); n ~ CN(0,σ²), σ²/2 per rail; z = y/ĥ</Eq>
          <SelectField label="Fading model" value={cfg.fading}
            onChange={(x) => lab.updateConfig({ fading: x as SimulationConfig['fading'] })}
            options={[{ value: 'rayleigh', label: 'Rayleigh (train/eval default)' }, { value: 'rician', label: 'Rician' }, { value: 'awgn', label: 'AWGN only — constant h' }]} />
          {cfg.fading === 'rician' && (
            <NumField label="Rician K-factor (dB)" value={cfg.rician_k_db} step={1}
              onChange={(x) => lab.updateConfig({ rician_k_db: x })} />
          )}
          <div className="grid grid-cols-2 gap-3">
            <NumField label="Frame length" value={cfg.frame_len} step={1}
              onChange={(x) => lab.updateConfig({ frame_len: Math.max(1, Math.round(x) || 1) })}
              hint="1 = per-symbol fading" />
            <SelectField label="CSI" helpTopic="csi" value={cfg.csi}
              onChange={(x) => lab.updateConfig({ csi: x as SimulationConfig['csi'] })}
              options={[{ value: 'perfect', label: 'Perfect CSI' }, { value: 'ls', label: 'LS estimates' }]} />
          </div>
          {cfg.csi === 'ls' && (
            <NumField label="Pilots per frame" value={cfg.n_pilots} step={1}
              onChange={(x) => lab.updateConfig({ n_pilots: Math.max(1, Math.round(x) || 1) })} />
          )}
          <Field label="SNR convention" helpTopic="snr">
            <p className="text-xs nw-ink2">Complex-symbol SNR 10·log₁₀(P/σ²) (= E<sub>s</sub>/N₀ here), <strong>not</strong> E<sub>b</sub>/N₀. Instantaneous received SNR is |h|²/σ².</p>
          </Field>
        </section>

        <section className="nw-surface rounded-lg p-4 space-y-4">
          <SectionTitle>Execution</SectionTitle>
          <div className="grid grid-cols-3 gap-3">
            <NumField label="SNR (dB)" value={lab.runParams.snr_db} step={1}
              onChange={(x) => lab.setRunParams({ snr_db: x })} />
            <NumField label="Symbols" value={lab.runParams.n_symbols} step={1000}
              onChange={(x) => lab.setRunParams({ n_symbols: Math.max(100, Math.min(200000, Math.round(x) || 20000)) })}
              hint="Interactive cap 200k" />
            <NumField label="Seed" value={lab.runParams.seed} step={1}
              onChange={(x) => lab.setRunParams({ seed: Math.round(x) || 0 })} />
          </div>
          <p className="text-xs nw-ink2">Detectors for the run: <span className="font-mono">{lab.detectors.join(', ') || 'none'}</span> (configure in the Studio). Sweeps over many SNR points run as background jobs from Performance/Experiments.</p>
          <div className="flex gap-2">
            <PrimaryButton disabled={lab.running} onClick={async () => {
              const r = await lab.doRun({ ...lab.runParams, detectors: lab.detectors.length ? lab.detectors : ['sic'] });
              if (r) lab.navigate('signal');
            }}><Play size={14} /> {lab.running ? 'Running…' : 'Run & inspect signals'}</PrimaryButton>
            <GhostButton onClick={() => lab.navigate('studio')}>Open in Studio</GhostButton>
          </div>
          {lab.runError ? <p className="text-xs text-red-600 dark:text-red-300">{lab.runError}</p> : null}
          {v ? (
            <p className="text-[11px] nw-ink2 font-mono">
              E|s₁|²={v.constellation.m1.mean_energy_exact.toFixed(6)} · E|s₂|²={v.constellation.m2.mean_energy_exact.toFixed(6)} (exact, backend-verified)
            </p>
          ) : null}
        </section>
      </div>
    </div>
  );
}
