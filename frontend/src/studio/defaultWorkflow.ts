import type { WorkflowGraph } from '../types';

/** Predefined, fully connected two-user downlink NOMA architecture (engine `main` preset). */
export function defaultWorkflow(): WorkflowGraph {
  const n = (id: string, kind: string, x: number, y: number, extra: Record<string, unknown> = {}) => ({
    id, type: 'nw', position: { x, y }, data: { kind, enabled: true, ...extra },
  });
  const nodes = [
    n('src-u1', 'src-u1', 10, 60),
    n('src-u2', 'src-u2', 10, 300),
    n('mod-u1', 'mod-u1', 215, 60),
    n('mod-u2', 'mod-u2', 215, 300),
    n('power', 'power', 420, 180),
    n('superposition', 'superposition', 600, 180),
    n('tx', 'tx', 780, 180),
    n('channel-u1', 'channel-u1', 960, 30),
    n('channel-u2', 'channel-u2', 960, 330),
    n('csi', 'csi', 1140, 330),
    n('rx-u1', 'rx-u1', 1140, 30),
    n('rx-u2', 'rx-u2', 1310, 330),
    n('direct', 'direct', 1310, 30),
    n('sic', 'sic', 1480, 250),
    n('reconstruct', 'reconstruct', 1480, 380),
    n('cancel', 'cancel', 1660, 380),
    n('decode-u2', 'decode-u2', 1660, 250),
    n('dl', 'dl', 1480, 510, { enabled: false, detectorId: undefined }),
    n('ber', 'ber', 1840, 180),
    n('analyzer', 'analyzer', 1840, 330),
  ];
  const e = (id: string, source: string, target: string) => ({ id, source, target });
  const edges = [
    e('e1', 'src-u1', 'mod-u1'), e('e2', 'src-u2', 'mod-u2'),
    e('e3', 'mod-u1', 'power'), e('e4', 'mod-u2', 'power'),
    e('e5', 'power', 'superposition'), e('e6', 'superposition', 'tx'),
    e('e7', 'tx', 'channel-u1'), e('e8', 'tx', 'channel-u2'),
    e('e9', 'channel-u2', 'csi'), e('e10', 'csi', 'rx-u2'),
    e('e11', 'channel-u1', 'rx-u1'),
    e('e12', 'rx-u1', 'direct'), e('e13', 'direct', 'ber'),
    e('e14', 'rx-u2', 'sic'), e('e15', 'sic', 'reconstruct'),
    e('e16', 'reconstruct', 'cancel'), e('e17', 'cancel', 'decode-u2'),
    e('e18', 'decode-u2', 'ber'),
    e('e19', 'rx-u2', 'dl'), e('e20', 'dl', 'ber'),
    e('e21', 'ber', 'analyzer'),
  ];
  return { nodes: nodes as WorkflowGraph['nodes'], edges };
}
