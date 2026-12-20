// Application shell: sidebar navigation (12 workspaces), header status
// (backend connectivity, background job pill, theme toggle) and view routing.
// All workspace content is rendered inside LabProvider state; this file only
// composes the frame and switches the active workspace.

import type { ReactNode } from 'react';
import {
  Antenna, BarChart3, BookOpen, Bot, FileText, FolderKanban, GraduationCap,
  LayoutDashboard, Moon, Network, Scissors, SlidersHorizontal, Sun, Waves,
} from 'lucide-react';
import { LabProvider, useLab } from './context/LabContext';
import { Badge } from './components/ui';
import type { WorkspaceId } from './types';
import Overview from './workspaces/Overview';
import Studio from './studio/Studio';
import Designer from './workspaces/Designer';
import SignalViz from './workspaces/SignalViz';
import ChannelLab from './workspaces/ChannelLab';
import SicViz from './workspaces/SicViz';
import DlStudio from './workspaces/DlStudio';
import TrainingCenter from './workspaces/TrainingCenter';
import Performance from './workspaces/Performance';
import Experiments from './workspaces/Experiments';
import Reports from './workspaces/Reports';
import Docs from './workspaces/Docs';

const NAV: { id: WorkspaceId; label: string; icon: ReactNode; phase?: string }[] = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={17} /> },
  { id: 'studio', label: 'Simulation Studio', icon: <Network size={17} /> },
  { id: 'designer', label: 'NOMA Designer', icon: <SlidersHorizontal size={17} /> },
  { id: 'signal', label: 'Signal Visualization', icon: <Waves size={17} /> },
  { id: 'channel', label: 'Channel Laboratory', icon: <Antenna size={17} /> },
  { id: 'sic', label: 'SIC Visualization', icon: <Scissors size={17} /> },
  { id: 'dlstudio', label: 'Deep Learning Studio', icon: <Bot size={17} /> },
  { id: 'training', label: 'Training Center', icon: <GraduationCap size={17} /> },
  { id: 'performance', label: 'Performance Analysis', icon: <BarChart3 size={17} /> },
  { id: 'experiments', label: 'Experiment Manager', icon: <FolderKanban size={17} /> },
  { id: 'reports', label: 'Reports & Export', icon: <FileText size={17} /> },
  { id: 'docs', label: 'Documentation & Learning', icon: <BookOpen size={17} /> },
];

const VIEWS: Record<WorkspaceId, ReactNode> = {
  overview: <Overview />,
  studio: <Studio />,
  designer: <Designer />,
  signal: <SignalViz />,
  channel: <ChannelLab />,
  sic: <SicViz />,
  dlstudio: <DlStudio />,
  training: <TrainingCenter />,
  performance: <Performance />,
  experiments: <Experiments />,
  reports: <Reports />,
  docs: <Docs />,
};

function Shell() {
  const lab = useLab();
  const active = NAV.find((n) => n.id === lab.workspace);
  return (
    <div className="flex h-screen overflow-hidden">
      <aside className="w-14 lg:w-60 shrink-0 border-r nw-line nw-surface flex flex-col" aria-label="Primary">
        <div className="px-3 py-3 border-b nw-line">
          <p className="font-semibold tracking-tight text-sm lg:text-base truncate">
            <span className="nw-accent font-mono">Neuro</span>Wave
          </p>
          <p className="text-[10px] nw-ink2 hidden lg:block leading-tight">Interactive Wireless Intelligence Laboratory</p>
        </div>
        <nav className="flex-1 overflow-y-auto p-1.5 space-y-0.5" aria-label="Workspaces">
          {NAV.map((n) => (
            <button key={n.id} type="button" onClick={() => lab.navigate(n.id)}
              aria-current={lab.workspace === n.id ? 'page' : undefined}
              title={n.label}
              className={`w-full flex items-center gap-2.5 rounded-md px-2.5 py-2 text-sm text-left ${lab.workspace === n.id ? 'nw-surface2 font-medium' : 'nw-ink2 hover:bg-[var(--surface-2)]'}`}>
              <span className="shrink-0">{n.icon}</span>
              <span className="hidden lg:inline truncate">{n.label}</span>
            </button>
          ))}
        </nav>
        <div className="p-2 border-t nw-line hidden lg:block">
          <p className="text-[10px] nw-ink2 leading-snug">
            {lab.systemInfo ? `Engine v${lab.systemInfo.engine_version} · ` : ''}α₁={lab.config.alpha1.toFixed(4)} · {lab.config.m1}/{lab.config.m2}-QAM
          </p>
        </div>
      </aside>

      <div className="flex-1 min-w-0 flex flex-col">
        <header className="h-12 shrink-0 border-b nw-line nw-surface flex items-center gap-3 px-3">
          <span className="text-sm font-medium truncate">{active?.label}</span>
          <span className="ml-auto flex items-center gap-2">
            {lab.lastJob ? <Badge tone="accent">{lab.lastJob.kind}: {lab.lastJob.status}</Badge> : null}
            <Badge tone={lab.backendOk === null ? 'neutral' : lab.backendOk ? 'ok' : 'err'}>
              {lab.backendOk === null ? 'backend …' : lab.backendOk ? 'backend connected' : 'backend offline'}
            </Badge>
            <button type="button" onClick={lab.toggleTheme}
              aria-label={lab.theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              className="rounded-md border nw-line p-1.5 hover:opacity-80">
              {lab.theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
            </button>
          </span>
        </header>
        <main className="flex-1 min-h-0 overflow-y-auto">
          {VIEWS[lab.workspace]}
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <LabProvider>
      <Shell />
    </LabProvider>
  );
}
