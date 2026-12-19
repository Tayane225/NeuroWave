// Mirrors backend/app/schemas.py and engine_service payloads. The frontend renders
// backend numbers; it never computes detection/BER/SER itself.

export type Cplx = [number, number];

export interface SimulationConfig {
  m1: number;
  m2: number;
  alpha1: number;
  total_power: number;
  var_h1: number;
  var_h2: number;
  fading: 'rayleigh' | 'rician' | 'awgn';
  rician_k_db: number;
  frame_len: number;
  csi: 'perfect' | 'ls';
  n_pilots: number;
  label: string;
}

export interface AllocationReport {
  alpha1: number;
  alpha2: number;
  separability_alpha1: number;
  uniform_grid_alpha1: number;
  sic_guard_margin: number;
  sic_separable: boolean;
  composite_min_distance: number;
  user1_min_distance_scaled: number;
  user2_min_distance_scaled: number;
}

export interface ValidationWarning {
  code: string;
  level: 'error' | 'info' | 'warn';
  message: string;
}

export interface ConstellationInfo {
  order: number;
  name: string;
  bits_per_symbol: number;
  axis_levels: number[];
  thresholds: number[];
  mean_energy_exact: number;
  min_distance: number;
}

export interface ValidationResult {
  valid: boolean;
  config: SimulationConfig;
  allocation: AllocationReport;
  warnings: ValidationWarning[];
  constellation: { m1: ConstellationInfo; m2: ConstellationInfo };
  composite_axis_levels: number[];
  notes: string[];
}

export interface DetectorMetrics {
  ber: number;
  ser: number;
  bit_errors: number;
  symbol_errors: number;
  trials_bits: number;
  n_symbols: number;
  ber_ci95: [number, number];
  low_confidence: boolean;
}

export interface SicBlock {
  z: Cplx[];
  s1_hat: Cplx[];
  residual: Cplx[];
  s2_hat: Cplx[];
}

export interface RunResult {
  config: SimulationConfig;
  snr_db: number;
  seed: number;
  n_symbols: number;
  sample_indices: number[];
  allocation: AllocationReport;
  detectors: Record<string, { name: string; user1: DetectorMetrics; user2: DetectorMetrics }>;
  detections: Record<string, { bits1_hat_rx1: number[][]; bits2_hat_rx2: number[][] }>;
  field_classes: Record<string, string>;
  series: {
    s1: Cplx[]; s2: Cplx[]; x: Cplx[]; y1: Cplx[]; y2: Cplx[]; z1: Cplx[]; z2: Cplx[];
    h1: Cplx[]; h2: Cplx[]; h1_est: Cplx[]; h2_est: Cplx[];
    noise1_true: Cplx[]; noise2_true: Cplx[];
    snr_eff1_db: number[]; snr_eff2_db: number[];
    sinr1_stage1_rx1_db: number[]; sinr1_stage1_rx2_db: number[];
    sic_rx1: SicBlock; sic_rx2: SicBlock;
    s1_correct_at_rx2: boolean[];
    bits1: number[][]; bits2: number[][];
    label1: number[]; label2: number[];
  };
  provenance: string;
}

export interface ScenarioInfo {
  key: string;
  description: string;
  config: SimulationConfig;
  snr_eval_db: number[];
  snr_train_db: number[];
  validation?: ValidationResult;
}

export interface SystemInfo {
  engine_version: string;
  supported: {
    square_qam_orders: number[];
    fadings: string[];
    csi_modes: string[];
    users: number;
    classical_detectors: Record<string, string>;
    model_variants: Record<string, { kind: string; display_name: string; description: string }>;
  };
  limits: { max_interactive_symbols: number };
  unsupported: string[];
}

export interface ModelSummary {
  id: string;
  scenario: string;
  name: string;
  display_name: string;
  kind: string;
  model_variant: string;
  description: string;
  n_params: number | null;
  n_samples: number | null;
  snr_train_db: number[] | null;
  csi: string | null;
  seed: number | null;
  epochs: number | string;
  test_metrics: Record<string, { ber1: number; ber2: number }>;
  has_checkpoint: boolean;
  trained_for: Partial<SimulationConfig>;
}

export interface ModelLayer {
  module: string;
  type: string;
  parameters: { name: string; shape: number[]; numel: number }[];
  n_params: number;
}

export interface ModelDetail extends ModelSummary {
  model_kwargs: Record<string, unknown>;
  meta: Record<string, any>;
  layers: ModelLayer[];
  tensor_stats: { name: string; shape: number[]; numel: number; mean: number; std: number; min: number; max: number }[];
  buffers: { name: string; shape: number[]; dtype: string }[];
  n_params_total: number;
  macs_per_symbol: Record<string, unknown>;
  architecture: Record<string, unknown>;
  activation_stats_note: string;
}

export interface Experiment {
  id: string;
  project_id: number;
  name: string;
  description: string;
  status: string;
  config: SimulationConfig;
  workflow: WorkflowGraph | null;
  scenario_key: string | null;
  seed: number;
  software_version: string;
  result_path: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface WorkflowNodeData {
  kind: string;
  enabled: boolean;
  detectorId?: string;
  label?: string;
}

export interface WorkflowNode {
  id: string;
  type?: string;
  position: { x: number; y: number };
  data: WorkflowNodeData;
}

export interface WorkflowEdge {
  id: string;
  source: string;
  target: string;
}

export interface WorkflowGraph {
  nodes: WorkflowNode[];
  edges: WorkflowEdge[];
}

export interface JobView {
  id: string;
  kind: string;
  experiment_id: string | null;
  status: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  progress: Record<string, any>;
  error: string | null;
  result_path: string | null;
  events?: JobEvent[];
  n_events: number;
  can_cancel: boolean;
}

export interface JobEvent {
  t: number;
  type: string;
  [key: string]: any;
}

export interface CachedBer {
  scenario: string;
  source_file: string;
  provenance: string;
  result: {
    snr_db: number[];
    config: SimulationConfig;
    detectors: Record<string, { ber1: number[]; ber2: number[]; err1: number[]; err2: number[] }>;
    n_symbols: number[];
    theory?: Record<string, { snr_db: number[]; ber1: number[]; ber2: number[] }>;
  };
}

export type LearnLevel = 'beginner' | 'intermediate' | 'advanced';

export interface LearnItem {
  id: string;
  title: string;
  beginner: string;
  intermediate: string;
  advanced: string;
}

export type WorkspaceId =
  | 'overview' | 'studio' | 'designer' | 'signal' | 'channel' | 'sic'
  | 'dlstudio' | 'training' | 'performance' | 'experiments' | 'reports' | 'docs';

export const DEFAULT_CONFIG: SimulationConfig = {
  m1: 64, m2: 256, alpha1: 0.98443508514924, total_power: 1.0,
  var_h1: 1.0, var_h2: 1.0, fading: 'rayleigh', rician_k_db: 10.0,
  frame_len: 1, csi: 'perfect', n_pilots: 1, label: '64/256-QAM, alpha1=0.9844',
};
