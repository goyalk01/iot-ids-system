export interface Alert {
  id?: number;
  timestamp: string;
  source_ip: string;
  destination_ip: string;
  source_port: number;
  destination_port: number;
  attack_type: string;
  detection_method: string;
  severity: string;
  confidence_score: number;
  description: string;
  alert_level?: string;
  route?: string;
  decision_state?: string;
}

export interface AlertStats {
  total: number;
  by_severity: Record<string, number>;
  by_type: Record<string, number>;
  by_method: Record<string, number>;
}

export interface TrafficData {
  packets_processed: number;
  flows_emitted: number;
  capture_running: boolean;
}

export interface SystemStatsData {
  cpu_percent: number;
  memory_percent: number;
  uptime_s: number;
  platform: string;
  python_version: string;
}

export interface ModelInfoData {
  model_loaded: boolean;
  model_type: string;
  model_mode?: string;
  model_path: string;
  confidence_threshold: number;
}

export interface MonitoringMetrics {
  events: number;
  unknown_rate: number;
  attack_rate: number;
  confidence_mean: number;
  confidence_p10: number;
  confidence_p90: number;
  confidence_kl?: number;
  confidence_psi?: number;
  fpr: number;
  fnr: number;
  drift_alerts: string[];
}
