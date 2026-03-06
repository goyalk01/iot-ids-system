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
  model_path: string;
  confidence_threshold: number;
}
