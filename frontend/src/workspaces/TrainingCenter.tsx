import { useEffect, useMemo, useRef, useState } from 'react';
import { Ban, Play } from 'lucide-react';
import { api } from '../api/client';
import PlotlyChart from '../components/PlotlyChart';
import { Badge, Field, GhostButton, HelpButton, NumField, PrimaryButton, SectionTitle, SelectField } from '../components/ui';
import { useLab } from '../context/LabContext';
import type { JobEvent, JobView } from '../types';

export default function TrainingCenter() {
  const lab = useLab();
  const [scenario, setScenario] = useState('main');
  const [model, setModel] = useState('axisnet');
  const [epochs, setEpochs] = useState(20);
  const [lr, setLr] = useState(0.002);
  const [batch, setBatch] = useState(2048);
  const [nSamples, setNSamples] = useState(1000000);
  const [seed, setSeed] = useState(0);
  const [quick, setQuick] = useState(false);
  const [job, setJob] = useState<JobView | null>(null);
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  const variants = lab.systemInfo?.supported.model_variants ?? {};
  const epochEvents = useMemo(() => events.filter((e) => e.type === 'epoch'), [events]);

  const traces = useMemo(() => {
    const out: any[] = [];
    const plain = epochEvents.filter((e) => e.stage === undefined);
    if (plain.length) {
      out.push(
        { type: 'scatter', mode: 'lines+markers', name: 'train loss', x: plain.map((e) => e.epoch), y: plain.map((e) => e.train_loss) },
        { type: 'scatter', mode: 'lines+markers', name: 'val loss', x: plain.map((e) => e.epoch), y: plain.map((e) => e.val_loss) },
        { type: 'scatter', mode: 'lines', name: 'val BER U1', x: plain.map((e) => e.epoch), y: plain.map((e) => e.val_ber1) },
        { type: 'scatter', mode: 'lines', name: 'val BER U2', x: plain.map((e) => e.epoch), y: plain.map((e) => e.val_ber2) },
      );
    }
    for (const stage of [1, 2]) {
      const rows = epochEvents.filter((e) => e.stage === stage);
      if (rows.length) {
        out.push(
          { type: 'scatter', mode: 'lines+markers', name: `stage${stage} train`, x: rows.map((e) => e.epoch), y: rows.map((e) => e.train_loss) },
          { type: 'scatter', mode: 'lines+markers', name: `stage${stage} val`, x: rows.map((e) => e.epoch), y: rows.map((e) => e.val_loss) },
        );
      }
    }
    return out;
  }, [epochEvents]);

  useEffect(() => () => { esRef.current?.close(); }, []);

  async function pollOnce(id: string) {
    try {
      const v = await api.getJob(id, events.length);
      if (v.events?.length) setEvents((prev) => [...prev, ...v.events!]);
      setJob((prev) => (prev ? { ...prev, status: v.status, error: v.error, result_path: v.result_path, progress: v.progress } : v));
      return v.status;
    } catch { return null; }
  }

  async function start() {
    setErr(null); setEvents([]); setJob(null);
    try {
      const created = await api.submitTraining({
        scenario, model, epochs: quick ? 2 : epochs, lr, batch_size: batch,
        n_samples: quick ? 60000 : nSamples, seed, threads: 4, quick,
      });
      setJob(created);
      lab.setLastJob({ id: created.id, kind: 'training', status: created.status });
      // SSE primary, polling fallback
      const es = new EventSource(`/api/jobs/${created.id}/events`);
      esRef.current = es;
      es.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data.type === 'end') {
            es.close();
            lab.refreshModels();
            api.getJob(created.id).then((v) => { setJob(v); lab.setLastJob({ id: v.id, kind: 'training', status: v.status }); }).catch(() => undefined);
          } else {
            setEvents((prev) => [...prev, data]);
          }
        } catch { /* heartbeat comments never reach onmessage */ }
      };
      es.onerror = () => { es.close(); };
      const timer = window.setInterval(async () => {
        const st = await pollOnce(created.id);
        if (st && ['completed', 'failed', 'cancelled'].includes(st)) {
          window.clearInterval(timer);
          lab.refreshModels();
          lab.setLastJob({ id: created.id, kind: 'training', status: st });
        }
      }, 2000);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function cancel() {
    if (!job) return;
    await api.cancelJob(job.id).catch(() => undefined);
  }

  const running = job && ['queued', 'running'].includes(job.status);

  return (
    <div className="p-4 md:p-6 space-y-4 max-w-7xl mx-auto">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h1 className="text-xl font-semibold">Model Training Center</h1>
        <HelpButton topic="training" label="Training protocol" />
      </div>

      <div className="grid lg:grid-cols-3 gap-4 items-start">
        <section className="nw-surface rounded-lg p-4 space-y-3">
          <SectionTitle>New training job</SectionTitle>
          <SelectField label="Scenario (system config)" value={scenario} onChange={setScenario}
            options={(lab.scenarios.length ? lab.scenarios : [{ key: 'main', description: '' }]).map((s: any) => ({ value: s.key, label: s.key }))} />
          <SelectField label="Detector variant" value={model} onChange={setModel}
            options={Object.entries(variants).map(([k, v]: any) => ({ value: k, label: v.display_name }))}
            hint={variants[model]?.description} />
          <div className="grid grid-cols-2 gap-3">
            <NumField label="Epochs" value={epochs} step={1} onChange={(v) => setEpochs(Math.max(1, Math.round(v) || 1))} />
            <NumField label="Learning rate" value={lr} step={0.0005} onChange={setLr} />
            <NumField label="Batch size" value={batch} step={256} onChange={(v) => setBatch(Math.max(32, Math.round(v) || 2048))} />
            <NumField label="Samples" value={nSamples} step={50000} onChange={(v) => setNSamples(Math.max(10000, Math.round(v) || 1000000))} />
            <NumField label="Seed" value={seed} step={1} onChange={(v) => setSeed(Math.round(v) || 0)} />
          </div>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={quick} onChange={(e) => setQuick(e.target.checked)} />
            Quick smoke run (60k samples, 2 epochs, models/quick/)
          </label>
          <div className="flex gap-2 flex-wrap">
            <PrimaryButton onClick={start} disabled={!!running}><Play size={14} /> Start training</PrimaryButton>
            <GhostButton onClick={cancel} disabled={!running}><Ban size={14} /> Cancel (between epochs)</GhostButton>
          </div>
          <div className="flex gap-2">
            <GhostButton disabled title="Pause is not supported by the training engine (fit loop has no pause) — shown disabled rather than faked">Pause — unsupported</GhostButton>
            <GhostButton disabled title="Resume is not supported by the training engine">Resume — unsupported</GhostButton>
          </div>
          {err ? <p className="text-sm text-red-600 dark:text-red-300">{err}</p> : null}
          <p className="text-[11px] nw-ink2">Optimiser Adam + cosine decay + early stopping on validation loss (engine defaults per variant). Checkpoints are written by the engine to models/&lt;scenario&gt;/&lt;name&gt;.pt with full history metadata. GPU metrics are unavailable on this CPU-only host and are not shown.</p>
        </section>

        <section className="nw-surface rounded-lg p-4 lg:col-span-2 space-y-3">
          <SectionTitle right={job ? <Badge tone={job.status === 'completed' ? 'ok' : job.status === 'failed' ? 'err' : running ? 'accent' : 'neutral'}>{job.status}</Badge> : undefined}>
            Job progress (live)
          </SectionTitle>
          {!job ? <p className="text-sm nw-ink2">No job started in this session. Training runs in a background thread; the API stays responsive.</p> : (
            <>
              <p className="text-xs font-mono nw-ink2">job {job.id.slice(0, 12)}… · kind {job.kind}
                {job.result_path ? ` · artifact ${job.result_path.split(/[\\/]/).pop()}` : ''}</p>
              {job.error ? <p className="text-sm text-red-600 dark:text-red-300">{job.error}</p> : null}
              {epochEvents.length > 0 ? (
                <PlotlyChart data={traces} layout={{ xaxis: { title: 'epoch' }, yaxis: { title: 'value' } }} />
              ) : <p className="text-sm nw-ink2">Waiting for the first epoch event (dataset generation may take a minute on first run)…</p>}
              <div className="max-h-44 overflow-y-auto font-mono text-[11px] nw-ink2 space-y-0.5" aria-label="Job log">
                {events.filter((e) => e.type === 'log' || e.type === 'error').slice(-30).map((e, i) => (
                  <p key={i}>{String(e.message ?? '')}</p>
                ))}
              </div>
              {job.status === 'completed' ? (
                <p className="text-sm">Checkpoint saved — inspect it in the <button className="nw-accent hover:underline" onClick={() => lab.navigate('dlstudio')}>DL Studio</button> or evaluate it from the Studio DL node.</p>
              ) : null}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
