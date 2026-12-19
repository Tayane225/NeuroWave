// Pure workflow-graph logic: node catalogue, validation, detector derivation.
// Kept framework-free so it is unit-testable (see workflow.test.ts).

export interface NodeKindMeta {
  kind: string;
  title: string;
  group: 'Transmitter' | 'Channel' | 'Receiver' | 'Analysis';
  description: string;
}

export const NODE_KINDS: NodeKindMeta[] = [
  { kind: 'src-u1', title: 'Source — User 1', group: 'Transmitter', description: 'Information source of the weak user.' },
  { kind: 'src-u2', title: 'Source — User 2', group: 'Transmitter', description: 'Information source of the strong user.' },
  { kind: 'bitgen-u1', title: 'Bit Generator — U1', group: 'Transmitter', description: 'Uniform random bits for User 1.' },
  { kind: 'bitgen-u2', title: 'Bit Generator — U2', group: 'Transmitter', description: 'Uniform random bits for User 2.' },
  { kind: 'mod-u1', title: 'Modulator — User 1', group: 'Transmitter', description: 'Gray-coded square QAM (engine default 64-QAM).' },
  { kind: 'mod-u2', title: 'Modulator — User 2', group: 'Transmitter', description: 'Gray-coded square QAM (engine default 256-QAM).' },
  { kind: 'power', title: 'Power Allocation', group: 'Transmitter', description: 'Splits total power: alpha1 + alpha2 = 1.' },
  { kind: 'superposition', title: 'NOMA Superposition', group: 'Transmitter', description: 'x = sqrt(alpha1 P) s1 + sqrt(alpha2 P) s2.' },
  { kind: 'tx', title: 'Transmitter / Base Station', group: 'Transmitter', description: 'Broadcasts the superimposed signal.' },
  { kind: 'channel-u1', title: 'Channel — User 1', group: 'Channel', description: 'Fading + AWGN of link 1 (shared fading model).' },
  { kind: 'channel-u2', title: 'Channel — User 2', group: 'Channel', description: 'Fading + AWGN of link 2 (shared fading model).' },
  { kind: 'csi', title: 'Channel Estimation / CSI', group: 'Channel', description: 'Receiver channel estimate h_est (perfect or LS).' },
  { kind: 'rx-u1', title: 'Receiver — User 1', group: 'Receiver', description: 'Observes y1 with CSI h1_est.' },
  { kind: 'rx-u2', title: 'Receiver — User 2', group: 'Receiver', description: 'Observes y2 with CSI h2_est.' },
  { kind: 'direct', title: 'Direct Detection', group: 'Receiver', description: 'Weak user slices its scaled observation directly.' },
  { kind: 'sic', title: 'SIC Decoder (stage 1)', group: 'Receiver', description: 'Strong receiver decodes User 1 first: Q64((y2/h2)/sqrt(alpha1 P)).' },
  { kind: 'reconstruct', title: 'Symbol Reconstruction', group: 'Receiver', description: 'Rebuilds sqrt(alpha1 P) * s1_hat * h2 for cancellation.' },
  { kind: 'cancel', title: 'Interference Cancellation', group: 'Receiver', description: 'Subtracts the reconstruction: r2 = y2 - sqrt(alpha1 P) h2 s1_hat.' },
  { kind: 'decode-u2', title: 'User-2 Decoder', group: 'Receiver', description: 'Slices the residual: Q256((r2/h2)/sqrt(alpha2 P)).' },
  { kind: 'dl', title: 'Deep Learning Detector', group: 'Receiver', description: 'Loaded PyTorch checkpoint (AxisNet / MLP / DeepSIC).' },
  { kind: 'ber', title: 'BER Calculator', group: 'Analysis', description: 'Counts bit (and symbol) errors per detector and user.' },
  { kind: 'analyzer', title: 'Performance Analyzer', group: 'Analysis', description: 'Summarises measured BER/SER with confidence intervals.' },
];

export const kindMeta = (kind: string): NodeKindMeta =>
  NODE_KINDS.find((k) => k.kind === kind) ?? { kind, title: kind, group: 'Transmitter', description: '' };

/** Stages the engine's two-user chain cannot execute without. */
export const REQUIRED_KINDS = [
  'src-u1', 'mod-u1', 'src-u2', 'mod-u2', 'power', 'superposition', 'tx',
  'channel-u1', 'rx-u1', 'direct', 'channel-u2', 'rx-u2', 'sic', 'decode-u2', 'ber',
];

export interface GraphLike {
  nodes: { id: string; data: { kind: string; enabled: boolean; detectorId?: string } }[];
  edges: { source: string; target: string }[];
}

export interface GraphValidation {
  valid: boolean;
  errors: string[];
  warnings: string[];
}

function reachable(graph: GraphLike, from: string): Set<string> {
  const adj = new Map<string, string[]>();
  for (const e of graph.edges) {
    if (!adj.has(e.source)) adj.set(e.source, []);
    adj.get(e.source)!.push(e.target);
  }
  const seen = new Set<string>([from]);
  const stack = [from];
  while (stack.length) {
    const cur = stack.pop()!;
    for (const nxt of adj.get(cur) ?? []) {
      if (!seen.has(nxt)) { seen.add(nxt); stack.push(nxt); }
    }
  }
  return seen;
}

export function validateWorkflow(graph: GraphLike): GraphValidation {
  const errors: string[] = [];
  const warnings: string[] = [];
  const kinds = new Map<string, string[]>();
  const idSet = new Set<string>();
  for (const n of graph.nodes) {
    idSet.add(n.id);
    const list = kinds.get(n.data.kind) ?? [];
    list.push(n.id);
    kinds.set(n.data.kind, list);
  }
  for (const req of REQUIRED_KINDS) {
    if (!kinds.has(req)) errors.push(`Missing required stage: ${kindMeta(req).title}. The engine executes a fixed two-user chain.`);
  }
  for (const [kind, ids] of kinds) {
    if (ids.length > 1) {
      errors.push(`Duplicate stage "${kindMeta(kind).title}" (${ids.length} nodes). The engine has one such stage per link — remove the extras.`);
    }
  }
  for (const e of graph.edges) {
    if (!idSet.has(e.source) || !idSet.has(e.target)) errors.push(`Edge references a missing node (${e.source} → ${e.target}).`);
  }
  const first = (kind: string) => kinds.get(kind)?.[0];
  const berId = first('ber');
  if (berId) {
    for (const srcKind of ['src-u1', 'src-u2']) {
      const srcId = first(srcKind);
      if (srcId && !reachable(graph, srcId).has(berId)) {
        errors.push(`No connected path from ${kindMeta(srcKind).title} to the BER Calculator.`);
      }
    }
    const decodeId = first('decode-u2');
    if (decodeId && !reachable(graph, decodeId).has(berId)) {
      errors.push('User-2 Decoder is not connected to the BER Calculator.');
    }
  }
  const sic = graph.nodes.find((n) => n.data.kind === 'sic');
  if (sic && !sic.data.enabled) {
    warnings.push('SIC node is disabled: classical SIC will be excluded from runs (a DL detector node may still cover Receiver 2).');
  }
  const dl = graph.nodes.find((n) => n.data.kind === 'dl');
  if (dl?.data.enabled && !dl.data.detectorId) {
    warnings.push('Deep Learning Detector is enabled but no checkpoint is selected.');
  }
  return { valid: errors.length === 0, errors, warnings };
}

/** Detector ids implied by enabled detector nodes (classical extras are added by the run bar). */
export function detectorsFromWorkflow(graph: GraphLike): string[] {
  const out: string[] = [];
  for (const n of graph.nodes) {
    if (!n.data.enabled) continue;
    if (n.data.kind === 'sic') out.push('sic');
    if (n.data.kind === 'dl' && n.data.detectorId) out.push(n.data.detectorId);
  }
  return [...new Set(out)];
}
