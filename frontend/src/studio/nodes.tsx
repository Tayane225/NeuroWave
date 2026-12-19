import { Handle, Position, type NodeProps } from '@xyflow/react';
import {
  Activity, Antenna, BarChart3, Bot, Copy, Crosshair, Eraser, Eye, Gauge, Layers,
  Radio, RadioTower, Scissors, Signal, User, Waves,
} from 'lucide-react';
import { useLab } from '../context/LabContext';
import type { SimulationConfig } from '../types';
import { kindMeta } from './workflow';

const ICONS: Record<string, React.ReactNode> = {
  'src-u1': <User size={15} />, 'src-u2': <User size={15} />,
  'bitgen-u1': <Signal size={15} />, 'bitgen-u2': <Signal size={15} />,
  'mod-u1': <Waves size={15} />, 'mod-u2': <Waves size={15} />,
  power: <Gauge size={15} />, superposition: <Layers size={15} />,
  tx: <RadioTower size={15} />,
  'channel-u1': <Antenna size={15} />, 'channel-u2': <Antenna size={15} />,
  csi: <Eye size={15} />,
  'rx-u1': <Radio size={15} />, 'rx-u2': <Radio size={15} />,
  direct: <Crosshair size={15} />, sic: <Scissors size={15} />,
  reconstruct: <Copy size={15} />, cancel: <Eraser size={15} />,
  'decode-u2': <Scissors size={15} />, dl: <Bot size={15} />,
  ber: <Activity size={15} />, analyzer: <BarChart3 size={15} />,
};

function paramsFor(kind: string, cfg: SimulationConfig, detectorId?: string): string[] {
  const bits = (m: number) => Math.log2(m);
  switch (kind) {
    case 'mod-u1': return [`${cfg.m1}-QAM · ${bits(cfg.m1)} bits`, 'Gray mapping'];
    case 'mod-u2': return [`${cfg.m2}-QAM · ${bits(cfg.m2)} bits`, 'Gray mapping'];
    case 'power': return [`α₁=${cfg.alpha1.toFixed(4)}  α₂=${(1 - cfg.alpha1).toFixed(4)}`, `P=${cfg.total_power} W`];
    case 'channel-u1': return [`E|h₁|²=${cfg.var_h1}`, `${cfg.fading} · CSI ${cfg.csi}`];
    case 'channel-u2': return [`E|h₂|²=${cfg.var_h2}`, `${cfg.fading} · CSI ${cfg.csi}`];
    case 'csi': return [cfg.csi === 'perfect' ? 'h_est = h (perfect)' : `LS · ${cfg.n_pilots} pilot(s)`];
    case 'dl': return [detectorId ?? 'no checkpoint selected'];
    case 'sic': return ['hard SIC', '√α-scaled slicing'];
    case 'tx': return [`P = ${cfg.total_power}`];
    default: return [];
  }
}

/** Single parameterized custom node: icon, title, live parameter summary, enable state. */
export function NwNode({ data, selected }: NodeProps) {
  const { config } = useLab();
  const d = data as unknown as { kind: string; enabled: boolean; detectorId?: string };
  const meta = kindMeta(d.kind);
  const params = paramsFor(d.kind, config, d.detectorId);
  return (
    <div
      className={`nw-surface rounded-lg px-3 py-2.5 shadow-sm transition-opacity ${d.enabled ? '' : 'opacity-55'} ${selected ? 'ring-2 ring-teal-500' : ''}`}
      title={meta.description}
    >
      {d.kind !== 'src-u1' && d.kind !== 'src-u2' && (
        <Handle type="target" position={Position.Left} isConnectable />
      )}
      <div className="flex items-start gap-2">
        <span className="nw-accent mt-0.5 shrink-0">{ICONS[d.kind] ?? <Signal size={15} />}</span>
        <div className="min-w-0">
          <p className="text-[13px] font-semibold leading-tight truncate">{meta.title}</p>
          {params.map((p) => (
            <p key={p} className="text-[11px] nw-ink2 font-mono leading-snug truncate">{p}</p>
          ))}
        </div>
        <span
          className={`ml-auto mt-1 h-2 w-2 shrink-0 rounded-full ${d.enabled ? 'bg-green-500' : 'bg-zinc-400'}`}
          aria-label={d.enabled ? 'enabled' : 'disabled'}
        />
      </div>
      <Handle type="source" position={Position.Right} isConnectable />
    </div>
  );
}
