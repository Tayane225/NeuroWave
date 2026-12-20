// Shared presentational primitives (fields, sliders, buttons, badges, stat
// cards, equations) used by every workspace so controls look and behave
// consistently. Purely presentational: no data fetching or computation here.

import React from 'react';
import { HelpCircle } from 'lucide-react';
import { useLab } from '../context/LabContext';

export function SectionTitle({ children, right }: { children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 mb-3">
      <h2 className="text-base font-semibold tracking-tight">{children}</h2>
      {right}
    </div>
  );
}

export function HelpButton({ topic, label }: { topic: string; label?: string }) {
  const { openHelp } = useLab();
  return (
    <button type="button" onClick={() => openHelp(topic)} aria-label={label ?? 'Explain this'}
      className="inline-flex items-center gap-1 text-xs nw-accent hover:underline">
      <HelpCircle size={13} /> {label ?? 'Explain'}
    </button>
  );
}

export function Field({ label, helpTopic, children, hint }: {
  label: string; helpTopic?: string; children: React.ReactNode; hint?: string;
}) {
  return (
    <label className="block">
      <span className="flex items-center justify-between text-xs font-medium mb-1">
        <span>{label}</span>
        {helpTopic ? <HelpButton topic={helpTopic} label="" /> : null}
      </span>
      {children}
      {hint ? <span className="block text-[11px] nw-ink2 mt-1">{hint}</span> : null}
    </label>
  );
}

export function NumField({ label, value, onChange, step, min, max, helpTopic, hint }: {
  label: string; value: number; onChange: (v: number) => void;
  step?: number; min?: number; max?: number; helpTopic?: string; hint?: string;
}) {
  return (
    <Field label={label} helpTopic={helpTopic} hint={hint}>
      <input type="number" value={value} step={step ?? 'any'} min={min} max={max}
        onChange={(e) => onChange(Number(e.target.value))} />
    </Field>
  );
}

export function SliderField({ label, value, onChange, min, max, step, format, helpTopic, hint }: {
  label: string; value: number; onChange: (v: number) => void;
  min: number; max: number; step: number; format?: (v: number) => string;
  helpTopic?: string; hint?: string;
}) {
  return (
    <Field label={label} helpTopic={helpTopic} hint={hint}>
      <div className="flex items-center gap-2">
        <input type="range" className="flex-1" value={value} min={min} max={max} step={step}
          onChange={(e) => onChange(Number(e.target.value))} aria-label={label} />
        <span className="font-mono text-xs w-20 text-right">{format ? format(value) : value}</span>
      </div>
    </Field>
  );
}

export function SelectField({ label, value, onChange, options, helpTopic, hint }: {
  label: string; value: string; onChange: (v: string) => void;
  options: { value: string; label: string }[]; helpTopic?: string; hint?: string;
}) {
  return (
    <Field label={label} helpTopic={helpTopic} hint={hint}>
      <select value={value} onChange={(e) => onChange(e.target.value)} aria-label={label}>
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </Field>
  );
}

export function Badge({ children, tone = 'neutral' }: { children: React.ReactNode; tone?: 'ok' | 'warn' | 'err' | 'neutral' | 'accent' }) {
  const cls = {
    ok: 'border-green-600/40 text-green-700 dark:text-green-300',
    warn: 'border-amber-600/40 text-amber-700 dark:text-amber-300',
    err: 'border-red-600/40 text-red-700 dark:text-red-300',
    neutral: 'nw-line nw-ink2',
    accent: 'border-teal-600/40 nw-accent',
  }[tone];
  return <span className={`inline-block border rounded px-1.5 py-0.5 text-[11px] font-medium ${cls}`}>{children}</span>;
}

export function PrimaryButton({ children, onClick, disabled, title }: {
  children: React.ReactNode; onClick?: () => void; disabled?: boolean; title?: string;
}) {
  return (
    <button type="button" onClick={onClick} disabled={disabled} title={title}
      className="inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium text-white bg-teal-700 hover:bg-teal-600 disabled:opacity-40 disabled:cursor-not-allowed dark:bg-teal-600 dark:hover:bg-teal-500">
      {children}
    </button>
  );
}

export function GhostButton({ children, onClick, disabled, title }: {
  children: React.ReactNode; onClick?: () => void; disabled?: boolean; title?: string;
}) {
  return (
    <button type="button" onClick={onClick} disabled={disabled} title={title}
      className="inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm nw-line border hover:opacity-80 disabled:opacity-40 disabled:cursor-not-allowed">
      {children}
    </button>
  );
}

export function EmptyState({ title, children, action }: { title: string; children?: React.ReactNode; action?: React.ReactNode }) {
  return (
    <div className="nw-surface rounded-lg p-8 text-center">
      <p className="font-medium">{title}</p>
      {children ? <div className="nw-ink2 text-sm mt-2 max-w-xl mx-auto">{children}</div> : null}
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}

export function Provenance({ text }: { text?: string | null }) {
  if (!text) return null;
  return <p className="text-[11px] nw-ink2 mt-2 font-mono break-words">{text}</p>;
}

export function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="nw-surface rounded-lg p-4">
      <p className="text-[11px] uppercase tracking-wide nw-ink2">{label}</p>
      <p className="text-xl font-semibold mt-1 font-mono">{value}</p>
      {sub ? <p className="text-xs nw-ink2 mt-1">{sub}</p> : null}
    </div>
  );
}

export function Eq({ children }: { children: React.ReactNode }) {
  return (
    <div className="nw-surface2 rounded-md px-3 py-2 font-mono text-[13px] overflow-x-auto whitespace-nowrap">
      {children}
    </div>
  );
}
