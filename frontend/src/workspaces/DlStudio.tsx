import { useEffect, useState } from 'react';
import { api } from '../api/client';
import PlotlyChart from '../components/PlotlyChart';
import { Badge, EmptyState, HelpButton, PrimaryButton, SectionTitle } from '../components/ui';
import { useLab } from '../context/LabContext';
import type { ModelDetail, ModelSummary } from '../types';

export default function DlStudio() {
  const lab = useLab();
  const [models, setModels] = useState<ModelSummary[]>(lab.models);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<ModelDetail | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.models().then(setModels).catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!selected) return;
    const m = models.find((x) => x.id === selected);
    if (!m) return;
    setErr(null);
    api.modelDetail(m.scenario, m.name).then(setDetail).catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, [selected]); // eslint-disable-line

  const hist = detail?.meta?.history;
  const histTraces: any[] = [];
  if (hist?.epoch) {
    histTraces.push({ type: 'scatter', mode: 'lines+markers', name: 'train loss', x: hist.epoch, y: hist.train_loss });
    histTraces.push({ type: 'scatter', mode: 'lines+markers', name: 'val loss', x: hist.epoch, y: hist.val_loss });
    histTraces.push({ type: 'scatter', mode: 'lines', name: 'val BER U1', x: hist.epoch, y: hist.val_ber1 });
    histTraces.push({ type: 'scatter', mode: 'lines', name: 'val BER U2', x: hist.epoch, y: hist.val_ber2 });
  } else if (hist?.stage1 && hist?.stage2) {
    histTraces.push({ type: 'scatter', mode: 'lines+markers', name: 'stage1 val loss', x: hist.stage1.epoch, y: hist.stage1.val_loss });
    histTraces.push({ type: 'scatter', mode: 'lines+markers', name: 'stage2 val loss', x: hist.stage2.epoch, y: hist.stage2.val_loss });
    histTraces.push({ type: 'scatter', mode: 'lines', name: 'stage1 val SER', x: hist.stage1.epoch, y: hist.stage1.val_ser1 });
    histTraces.push({ type: 'scatter', mode: 'lines', name: 'stage2 val SER', x: hist.stage2.epoch, y: hist.stage2.val_ser2 });
  }

  const compat = (() => {
    if (!detail) return null;
    const tf = detail.trained_for as any;
    const c = lab.config;
    const diffs: string[] = [];
    if (tf.m1 !== c.m1 || tf.m2 !== c.m2) diffs.push(`orders ${tf.m1}/${tf.m2}-QAM vs current ${c.m1}/${c.m2}-QAM`);
    if (tf.alpha1 !== undefined && Math.abs(tf.alpha1 - c.alpha1) > 1e-6) diffs.push(`alpha1 ${Number(tf.alpha1).toFixed(4)} vs current ${c.alpha1.toFixed(4)}`);
    return diffs;
  })();

  return (
    <div className="p-4 md:p-6 max-w-7xl mx-auto">
      <div className="flex items-center justify-between flex-wrap gap-2 mb-4">
        <h1 className="text-xl font-semibold">Deep Learning Studio</h1>
        <HelpButton topic="dl-detector" label="How these detectors work" />
      </div>
      <p className="text-sm nw-ink2 mb-4">
        Architectures are read from the <strong>actually loaded checkpoints</strong> in <span className="font-mono">models/</span> —
        layers, tensor shapes and weight statistics are measured, never sketched from documentation.
      </p>

      <div className="flex flex-col lg:flex-row gap-4 items-start">
        <aside className="w-full lg:w-80 shrink-0 space-y-1.5 max-h-[70vh] overflow-y-auto pr-1" aria-label="Model registry">
          {models.map((m) => (
            <button key={m.id} type="button" onClick={() => setSelected(m.id)}
              className={`w-full text-left rounded-lg border px-3 py-2 text-sm ${selected === m.id ? 'border-teal-600 bg-[var(--surface-2)]' : 'nw-line nw-surface'}`}>
              <span className="font-medium block">{m.display_name}</span>
              <span className="text-[11px] nw-ink2 font-mono block">{m.scenario}/{m.name} · {m.kind} · {m.n_params?.toLocaleString() ?? '?'} params</span>
              <span className="text-[11px] nw-ink2 block truncate">{m.description}</span>
            </button>
          ))}
          {models.length === 0 ? <p className="text-sm nw-ink2">No checkpoints found. Train one from the Training Center.</p> : null}
        </aside>

        <div className="flex-1 min-w-0 w-full space-y-4">
          {err ? <p className="text-sm text-red-600 dark:text-red-300">{err}</p> : null}
          {!detail && !err ? (
            <EmptyState title="Select a checkpoint to inspect">
              Layer tables, parameter counts, weight statistics, training history and held-out test BERs come from the checkpoint file itself.
            </EmptyState>
          ) : null}
          {detail ? (
            <>
              <section className="nw-surface rounded-lg p-4">
                <SectionTitle right={<>
                  <Badge tone="accent">{detail.kind}</Badge>{' '}
                  <Badge tone="neutral">{detail.n_params_total.toLocaleString()} params</Badge>
                </>}>{detail.display_name}</SectionTitle>
                <p className="text-sm nw-ink2">{String(detail.architecture?.kind_detail ?? detail.description ?? '')}</p>
                <div className="grid md:grid-cols-2 gap-x-6 gap-y-1 text-sm mt-3 font-mono text-xs">
                  <p>scenario/name: {detail.scenario}/{detail.name}</p>
                  <p>trained_for: {detail.trained_for.m1}/{detail.trained_for.m2}-QAM, α₁={(detail.trained_for.alpha1 as number)?.toFixed?.(4) ?? '—'}</p>
                  <p>model_kwargs: {JSON.stringify(detail.model_kwargs)}</p>
                  <p>MACs/symbol: {JSON.stringify(detail.macs_per_symbol)}</p>
                  <p>n_samples: {detail.n_samples?.toLocaleString() ?? '—'} · SNR train: {detail.meta?.snr_train_db?.join('–') ?? '—'} dB · CSI: {detail.meta?.csi ?? '—'} · seed {detail.meta?.seed ?? '—'}</p>
                  <p>train: epochs {detail.meta?.train_config?.epochs} · batch {detail.meta?.train_config?.batch_size} · lr {detail.meta?.train_config?.lr}</p>
                </div>
                {compat && compat.length > 0 ? (
                  <p className="text-sm text-amber-700 dark:text-amber-300 mt-2">Not compatible with the current Designer config ({compat.join('; ')}). The backend will refuse to run it under a mismatched configuration.</p>
                ) : <p className="text-sm text-green-700 dark:text-green-300 mt-2">Compatible with the current Designer configuration.</p>}
                <div className="flex gap-2 mt-3">
                  <PrimaryButton onClick={async () => {
                    lab.setDetectors([detail.id]);
                    await lab.doRun({ ...lab.runParams, detectors: [detail.id] });
                    lab.navigate('signal');
                  }}>Evaluate on current config</PrimaryButton>
                  <button type="button" className="text-sm nw-accent hover:underline self-center" onClick={() => lab.navigate('training')}>Train a new detector</button>
                </div>
              </section>

              <section className="nw-surface rounded-lg p-4">
                <SectionTitle>Architecture (loaded model)</SectionTitle>
                <div className="overflow-x-auto max-h-80 overflow-y-auto">
                  <table className="w-full text-xs">
                    <thead><tr className="text-left nw-ink2"><th className="py-1 pr-3">Module</th><th className="py-1 pr-3">Type</th><th className="py-1 pr-3">Parameters (shapes)</th><th className="py-1">Count</th></tr></thead>
                    <tbody>
                      {detail.layers.map((l) => (
                        <tr key={l.module} className="border-t nw-line align-top">
                          <td className="py-1.5 pr-3 font-mono">{l.module}</td>
                          <td className="py-1.5 pr-3">{l.type}</td>
                          <td className="py-1.5 pr-3 font-mono">{l.parameters.map((p) => `${p.name.split('.').pop()} ${JSON.stringify(p.shape)}`).join(' · ') || '—'}</td>
                          <td className="py-1.5 font-mono">{l.n_params.toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="text-[11px] nw-ink2 mt-2">{detail.activation_stats_note}</p>
              </section>

              {histTraces.length > 0 ? (
                <section className="nw-surface rounded-lg p-3">
                  <SectionTitle>Training history (recorded)</SectionTitle>
                  <PlotlyChart data={histTraces} layout={{ xaxis: { title: 'epoch' }, yaxis: { title: 'value' } }} />
                </section>
              ) : null}

              <section className="nw-surface rounded-lg p-4">
                <SectionTitle>Held-out test metrics (recorded at training)</SectionTitle>
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead><tr className="text-left nw-ink2 text-xs"><th className="py-1 pr-3">Detector</th><th className="py-1 pr-3">Test BER U1</th><th className="py-1">Test BER U2</th></tr></thead>
                    <tbody>
                      {Object.entries(detail.meta?.test_metrics ?? {}).map(([name, m]: any) => (
                        <tr key={name} className="border-t nw-line">
                          <td className="py-1.5 pr-3">{name}</td>
                          <td className="py-1.5 pr-3 font-mono">{m.ber1.toExponential(3)}</td>
                          <td className="py-1.5 font-mono">{m.ber2.toExponential(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="nw-surface rounded-lg p-4">
                <SectionTitle>Weight statistics (measured tensors)</SectionTitle>
                <div className="overflow-x-auto max-h-96 overflow-y-auto">
                  <table className="w-full text-xs">
                    <thead><tr className="text-left nw-ink2"><th className="py-1 pr-3">Tensor</th><th className="py-1 pr-3">Shape</th><th className="py-1 pr-3">Mean</th><th className="py-1 pr-3">Std</th><th className="py-1 pr-3">Min</th><th className="py-1">Max</th></tr></thead>
                    <tbody>
                      {detail.tensor_stats.map((t) => (
                        <tr key={t.name} className="border-t nw-line">
                          <td className="py-1 pr-3 font-mono">{t.name}</td>
                          <td className="py-1 pr-3 font-mono">{JSON.stringify(t.shape)}</td>
                          <td className="py-1 pr-3 font-mono">{t.mean.toFixed(4)}</td>
                          <td className="py-1 pr-3 font-mono">{t.std.toFixed(4)}</td>
                          <td className="py-1 pr-3 font-mono">{t.min.toFixed(3)}</td>
                          <td className="py-1 font-mono">{t.max.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {detail.buffers.length > 0 ? (
                  <p className="text-[11px] nw-ink2 mt-2 font-mono">Buffers: {detail.buffers.map((b) => `${b.name} ${JSON.stringify(b.shape)} (${b.dtype})`).join(' · ')}</p>
                ) : null}
              </section>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
