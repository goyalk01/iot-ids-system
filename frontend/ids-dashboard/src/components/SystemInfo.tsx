import type { MonitoringMetrics, SystemStatsData, ModelInfoData } from '@/types';

interface SystemInfoProps {
  systemStats: SystemStatsData | null;
  modelInfo: ModelInfoData | null;
  monitoring: MonitoringMetrics | null;
}

export function SystemInfo({ systemStats, modelInfo, monitoring }: SystemInfoProps) {
  return (
    <div className="bg-ids-surface border border-ids-border rounded-xl p-6">
      <h2 className="text-lg font-semibold mb-4">System Information</h2>
      <div className="space-y-4">
        {/* CPU / Memory */}
        <div>
          <div className="flex justify-between text-sm mb-1">
            <span className="text-slate-400">CPU Usage</span>
            <span className="text-cyan-400">
              {systemStats?.cpu_percent?.toFixed(1) ?? '—'}%
            </span>
          </div>
          <div className="w-full bg-slate-700 rounded-full h-2">
            <div
              className="bg-cyan-400 h-2 rounded-full transition-all"
              style={{ width: `${systemStats?.cpu_percent ?? 0}%` }}
            />
          </div>
        </div>

        <div>
          <div className="flex justify-between text-sm mb-1">
            <span className="text-slate-400">Memory Usage</span>
            <span className="text-purple-400">
              {systemStats?.memory_percent?.toFixed(1) ?? '—'}%
            </span>
          </div>
          <div className="w-full bg-slate-700 rounded-full h-2">
            <div
              className="bg-purple-400 h-2 rounded-full transition-all"
              style={{ width: `${systemStats?.memory_percent ?? 0}%` }}
            />
          </div>
        </div>

        <InfoRow
          label="Uptime"
          value={formatUptime(systemStats?.uptime_s ?? 0)}
        />
        <InfoRow
          label="Platform"
          value={systemStats?.platform ?? '—'}
        />
        <InfoRow
          label="Python"
          value={systemStats?.python_version ?? '—'}
        />

        {/* ML Model info */}
        <div className="mt-4 pt-4 border-t border-ids-border">
          <h3 className="text-sm font-semibold text-slate-300 mb-3">ML Model</h3>
          <InfoRow
            label="Status"
            value={
              <span className={modelInfo?.model_loaded ? 'text-green-400' : 'text-red-400'}>
                {modelInfo?.model_loaded ? 'Loaded' : 'Not Loaded'}
              </span>
            }
          />
          <InfoRow
            label="Type"
            value={modelInfo?.model_type || '—'}
          />
          <InfoRow
            label="Mode"
            value={modelInfo?.model_mode || 'single-stage'}
          />
          <InfoRow
            label="Confidence Threshold"
            value={modelInfo?.confidence_threshold
              ? `${(modelInfo.confidence_threshold * 100).toFixed(0)}%`
              : '—'}
          />
        </div>

        <div className="mt-4 pt-4 border-t border-ids-border">
          <h3 className="text-sm font-semibold text-slate-300 mb-3">Monitoring</h3>
          <InfoRow
            label="Unknown Rate"
            value={monitoring?.unknown_rate != null ? `${(monitoring.unknown_rate * 100).toFixed(1)}%` : '—'}
          />
          <InfoRow
            label="FPR / FNR"
            value={monitoring?.fpr != null && monitoring?.fnr != null
              ? `${(monitoring.fpr * 100).toFixed(1)}% / ${(monitoring.fnr * 100).toFixed(1)}%`
              : '—'}
          />
          <InfoRow
            label="Drift Alerts"
            value={monitoring?.drift_alerts ? String(monitoring.drift_alerts.length) : '—'}
          />
        </div>
      </div>
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between items-center py-1.5">
      <span className="text-slate-400 text-sm">{label}</span>
      <span className="text-sm font-mono">{value}</span>
    </div>
  );
}

function formatUptime(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(0)}s`;
  if (seconds < 3600) return `${(seconds / 60).toFixed(0)}m`;
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  return `${h}h ${m}m`;
}
