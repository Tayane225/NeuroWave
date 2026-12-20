// Unit tests for the pure workflow-graph logic (validation, detector
// derivation) in ./workflow — no rendering, runs in plain Vitest/node.

import { describe, expect, it } from 'vitest';
import { defaultWorkflow } from './defaultWorkflow';
import { detectorsFromWorkflow, validateWorkflow, type GraphLike } from './workflow';

describe('default NOMA workflow', () => {
  it('is valid and connected', () => {
    const v = validateWorkflow(defaultWorkflow() as unknown as GraphLike);
    expect(v.errors).toEqual([]);
  });

  it('derives the SIC detector (DL disabled by default)', () => {
    expect(detectorsFromWorkflow(defaultWorkflow() as unknown as GraphLike)).toEqual(['sic']);
  });
});

describe('validateWorkflow', () => {
  it('flags missing required stages', () => {
    const g = defaultWorkflow() as unknown as GraphLike;
    const broken: GraphLike = { nodes: g.nodes.filter((n) => n.data.kind !== 'power'), edges: g.edges };
    const v = validateWorkflow(broken);
    expect(v.valid).toBe(false);
    expect(v.errors.join(' ')).toContain('Power Allocation');
  });

  it('flags duplicates of singleton stages', () => {
    const g = defaultWorkflow() as unknown as GraphLike;
    const dup: GraphLike = {
      nodes: [...g.nodes, { id: 'power-2', data: { kind: 'power', enabled: true } }],
      edges: g.edges,
    };
    expect(validateWorkflow(dup).errors.join(' ')).toContain('Duplicate');
  });

  it('flags a severed path to the BER calculator', () => {
    const g = defaultWorkflow() as unknown as GraphLike;
    const cut: GraphLike = {
      nodes: g.nodes,
      edges: g.edges.filter((e) => !(e.source === 'tx' || e.target === 'ber')),
    };
    const v = validateWorkflow(cut);
    expect(v.valid).toBe(false);
    expect(v.errors.join(' ')).toContain('BER Calculator');
  });

  it('derives DL detector only when enabled with a checkpoint', () => {
    const base = defaultWorkflow() as unknown as GraphLike;
    const withDl: GraphLike = {
      nodes: base.nodes.map((n) => n.data.kind === 'dl'
        ? { ...n, data: { ...n.data, enabled: true, detectorId: 'dl:main/axisnet' } }
        : n),
      edges: base.edges,
    };
    expect(detectorsFromWorkflow(withDl)).toEqual(['sic', 'dl:main/axisnet']);
    const dlNoCheckpoint: GraphLike = {
      nodes: base.nodes.map((n) => n.data.kind === 'dl' ? { ...n, data: { ...n.data, enabled: true } } : n),
      edges: base.edges,
    };
    expect(detectorsFromWorkflow(dlNoCheckpoint)).toEqual(['sic']);
    expect(validateWorkflow(dlNoCheckpoint).warnings.join(' ')).toContain('no checkpoint');
  });

  it('warns when SIC is disabled', () => {
    const g = defaultWorkflow() as unknown as GraphLike;
    const off: GraphLike = {
      nodes: g.nodes.map((n) => n.data.kind === 'sic' ? { ...n, data: { ...n.data, enabled: false } } : n),
      edges: g.edges,
    };
    expect(detectorsFromWorkflow(off)).toEqual([]);
    expect(validateWorkflow(off).warnings.join(' ')).toContain('SIC node is disabled');
  });
});
