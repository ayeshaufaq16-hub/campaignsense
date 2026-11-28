export type Confidence = "high" | "medium" | "low";

export interface Finding {
  title: string;
  claim: string;
  action: string;
  confidence: Confidence;
  evidence: string[];
  status: "verified" | "removed";
  problems?: string[];
  confidence_note?: string;
}

export interface Anomaly {
  date: string;
  campaign: string;
  ad_set: string;
  metric: string;
  value: number;
  expected: number;
  pct_change: number | null;
  direction: "spike" | "drop";
  score: number;
  related_metrics?: string[];
}

export interface DriverFactor {
  factor: string;
  importance: number;
  share_pct: number;
}

export interface DriverLevel {
  factor: string;
  level: string;
  mean_shap_cvr_pts: number;
  rows: number;
}

export interface Drivers {
  status: "ok" | "insufficient_data";
  message?: string;
  holdout_r2?: number;
  base_cvr_pct?: number;
  factors?: DriverFactor[];
  levels?: DriverLevel[];
  confidence?: Confidence;
}

export interface DayPoint {
  date: string;
  spend: number;
  conversions: number;
  revenue: number;
  cpa: number;
  roas: number;
  ctr_pct: number;
}

export interface Report {
  writer: string;
  summary: string;
  findings: Finding[];
  removed_findings: Finding[];
  grounding: {
    numeric_and_entity_claims: number;
    supported: number;
    grounding_rate_before_validator: number | null;
    findings_in: number;
    findings_kept: number;
  };
  evidence: Record<string, { tool: string; args: Record<string, unknown>; result: unknown }>;
  llm_error?: string;
}

export interface Analysis {
  source_format: string;
  warnings: string[];
  rows: number;
  timeseries: DayPoint[];
  anomalies: Anomaly[];
  drivers: Drivers;
  report: Report;
}
