// Documentation & Learning Center: backend-served topics at three
// explanation levels (beginner/intermediate/advanced), also reachable via
// the contextual Explain buttons in other workspaces.

import { useEffect, useState } from 'react';
import { BookOpen } from 'lucide-react';
import { api } from '../api/client';
import { Badge, SectionTitle } from '../components/ui';
import { useLab } from '../context/LabContext';
import type { LearnItem, LearnLevel } from '../types';

export default function Docs() {
  const lab = useLab();
  const [index, setIndex] = useState<{ id: string; title: string }[]>([]);
  const [activeId, setActiveId] = useState<string>('noma-model');
  const [item, setItem] = useState<LearnItem | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.docsIndex().then(setIndex).catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, []);

  useEffect(() => {
    if (lab.helpTopic) setActiveId(lab.helpTopic);
  }, [lab.helpTopic]);

  useEffect(() => {
    api.docsItem(activeId).then(setItem).catch((e) => {
      setErr(e instanceof Error ? e.message : String(e));
      setItem(null);
    });
  }, [activeId]);

  const levels: LearnLevel[] = ['beginner', 'intermediate', 'advanced'];

  return (
    <div className="p-4 md:p-6 max-w-7xl mx-auto">
      <div className="flex items-center justify-between flex-wrap gap-2 mb-4">
        <h1 className="text-xl font-semibold flex items-center gap-2"><BookOpen size={20} className="nw-accent" /> Documentation &amp; Learning Center</h1>
        <label className="text-xs flex items-center gap-2">Explanation level
          <select className="!w-auto" value={lab.learnLevel} onChange={(e) => lab.setLearnLevel(e.target.value as LearnLevel)} aria-label="Explanation level">
            {levels.map((l) => <option key={l} value={l}>{l}</option>)}
          </select>
        </label>
      </div>
      <p className="text-sm nw-ink2 mb-4 max-w-3xl">
        Explanations describe the <em>actual implementation</em> in this repository (equations and conventions match the code),
        served by the backend knowledge service. Current configuration: α₁={lab.config.alpha1.toFixed(4)}, {lab.config.m1}/{lab.config.m2}-QAM, {lab.config.fading}, CSI {lab.config.csi}.
      </p>
      {err ? <p className="text-sm text-red-600 dark:text-red-300 mb-3">{err}</p> : null}

      <div className="flex flex-col lg:flex-row gap-4 items-start">
        <aside className="w-full lg:w-72 shrink-0 nw-surface rounded-lg p-2 space-y-1 max-h-[70vh] overflow-y-auto" aria-label="Topics">
          {index.map((t) => (
            <button key={t.id} type="button" onClick={() => setActiveId(t.id)}
              className={`w-full text-left rounded px-2.5 py-2 text-sm ${activeId === t.id ? 'nw-surface2 font-medium' : 'hover:bg-[var(--surface-2)]'}`}>
              {t.title}
            </button>
          ))}
          {index.length === 0 ? <p className="text-sm nw-ink2 p-2">Loading topics…</p> : null}
        </aside>

        <section className="flex-1 min-w-0 w-full nw-surface rounded-lg p-5">
          {item ? (
            <>
              <SectionTitle right={<Badge tone="accent">{activeId}</Badge>}>{item.title}</SectionTitle>
              <div className="flex gap-1.5 mb-4" role="tablist" aria-label="Explanation level">
                {levels.map((l) => (
                  <button key={l} role="tab" aria-selected={lab.learnLevel === l} onClick={() => lab.setLearnLevel(l)}
                    className={`rounded-md px-2.5 py-1.5 text-xs border ${lab.learnLevel === l ? 'bg-teal-700 text-white border-teal-700 dark:bg-teal-600' : 'nw-line'}`}>
                    {l}
                  </button>
                ))}
              </div>
              <p className="text-[15px] leading-relaxed">{item[lab.learnLevel]}</p>
              <div className="mt-6 space-y-3">
                {levels.filter((l) => l !== lab.learnLevel).map((l) => (
                  <div key={l} className="border-t nw-line pt-3">
                    <p className="text-[11px] uppercase tracking-wide nw-ink2 mb-1">{l}</p>
                    <p className="text-sm nw-ink2 leading-relaxed">{item[l]}</p>
                  </div>
                ))}
              </div>
            </>
          ) : <p className="text-sm nw-ink2">Loading…</p>}
        </section>
      </div>
    </div>
  );
}
