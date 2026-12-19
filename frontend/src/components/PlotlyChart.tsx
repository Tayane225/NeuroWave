import { useEffect, useRef } from 'react';

// Lazy-loaded Plotly (plotly.js-dist-min is ~3.5 MB; keep it out of the initial bundle).
let plotlyPromise: Promise<any> | null = null;
function loadPlotly() {
  if (!plotlyPromise) {
    plotlyPromise = import('plotly.js-dist-min').then((m) => m.default ?? m);
  }
  return plotlyPromise;
}

interface Props {
  data: any[];
  layout?: Record<string, any>;
  className?: string;
  onClickPoint?: (pointIndex: number) => void;
  revision?: number | string;
}

/** Presentational Plotly wrapper. All data must come from the backend. */
export default function PlotlyChart({ data, layout, className, onClickPoint, revision }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const clickRef = useRef(onClickPoint);
  clickRef.current = onClickPoint;

  useEffect(() => {
    let mounted = true;
    loadPlotly().then((Plotly) => {
      if (!mounted || !ref.current) return;
      const dark = document.documentElement.classList.contains('dark');
      const font = { color: dark ? '#c9d6e2' : '#334155', family: 'Inter, system-ui, sans-serif', size: 11 };
      const fullLayout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font,
        margin: { t: 36, r: 16, b: 44, l: 52 },
        colorway: ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'],
        xaxis: { gridcolor: '#33415533', zerolinecolor: '#33415555' },
        yaxis: { gridcolor: '#33415533', zerolinecolor: '#33415555' },
        legend: { orientation: 'h', y: -0.14, x: 0 },
        ...layout,
      };
      Plotly.react(ref.current, data, fullLayout, {
        responsive: layout?.autosize === false ? false : true,
        displaylogo: false,
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      });
      if (clickRef.current) {
        const el: any = ref.current;
        const handler = (ev: any) => {
          const pts = ev?.points;
          if (pts && pts[0] && typeof pts[0].pointIndex === 'number') clickRef.current?.(pts[0].pointIndex);
        };
        el.removeAllListeners?.('plotly_click');
        el.on('plotly_click', handler);
      }
    });
    return () => { mounted = false; };
    // layout objects are rebuilt each render by callers; revision keys rerenders explicitly
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [JSON.stringify(data), JSON.stringify(layout ?? {}), revision]);

  return <div ref={ref} className={className ?? 'w-full'} style={{ minHeight: 280 }} />;
}

export const cplxXY = (pts: [number, number][] | undefined) => ({
  x: (pts ?? []).map((p) => p[0]),
  y: (pts ?? []).map((p) => p[1]),
});
