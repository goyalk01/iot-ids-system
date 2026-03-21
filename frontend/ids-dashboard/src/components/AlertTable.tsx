import type { Alert } from '@/types';

const SEVERITY_STYLES: Record<string, string> = {
  critical: 'bg-red-500/20 text-red-400 border-red-500/30 animate-pulse-critical',
  high: 'bg-orange-500/20 text-orange-400 border-orange-500/30',
  medium: 'bg-yellow-500/20 text-yellow-400 border-yellow-500/30',
  low: 'bg-green-500/20 text-green-400 border-green-500/30',
};

const METHOD_STYLES: Record<string, string> = {
  ml: 'bg-purple-500/20 text-purple-400',
  snort: 'bg-blue-500/20 text-blue-400',
};

interface AlertTableProps {
  alerts: Alert[];
}

export function AlertTable({ alerts }: AlertTableProps) {
  if (alerts.length === 0) {
    return (
      <div className="text-center py-12 text-slate-500">
        <p className="text-lg">No alerts detected</p>
        <p className="text-sm mt-1">System is monitoring network traffic…</p>
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-ids-border text-slate-400">
            <th className="text-left py-3 px-2">Time</th>
            <th className="text-left py-3 px-2">Severity</th>
            <th className="text-left py-3 px-2">Attack Type</th>
            <th className="text-left py-3 px-2">Method</th>
            <th className="text-left py-3 px-2">Source</th>
            <th className="text-left py-3 px-2">Destination</th>
            <th className="text-left py-3 px-2">Confidence</th>
          </tr>
        </thead>
        <tbody>
          {alerts.map((alert, idx) => (
            <tr
              key={alert.id ?? idx}
              className="border-b border-ids-border/50 hover:bg-white/5 transition-colors"
            >
              <td className="py-2 px-2 text-slate-400 font-mono text-xs">
                {formatTimestamp(alert.timestamp)}
              </td>
              <td className="py-2 px-2">
                <span className={`px-2 py-0.5 rounded-full text-xs font-medium border ${
                  SEVERITY_STYLES[alert.severity] || SEVERITY_STYLES.medium
                }`}>
                  {(alert.severity ?? 'medium').toUpperCase()}
                </span>
              </td>
              <td className="py-2 px-2 font-medium">
                {alert.attack_type ?? 'Unknown'}
              </td>
              <td className="py-2 px-2">
                <span className={`px-2 py-0.5 rounded text-xs ${
                  METHOD_STYLES[alert.detection_method] || 'bg-slate-500/20 text-slate-400'
                }`}>
                  {(alert.detection_method ?? 'unknown').toUpperCase()}
                </span>
              </td>
              <td className="py-2 px-2 font-mono text-xs">
                {alert.source_ip}:{alert.source_port}
              </td>
              <td className="py-2 px-2 font-mono text-xs">
                {alert.destination_ip}:{alert.destination_port}
              </td>
              <td className="py-2 px-2">
                <div className="flex items-center gap-2">
                  <div className="w-16 bg-slate-700 rounded-full h-1.5">
                    <div
                      className="h-1.5 rounded-full bg-cyan-400"
                      style={{ width: `${alert.confidence_score * 100}%` }}
                    />
                  </div>
                  <span className="text-xs text-slate-400">
                    {(alert.confidence_score * 100).toFixed(0)}%
                  </span>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function formatTimestamp(ts: string): string {
  try {
    const d = new Date(ts);
    return d.toLocaleTimeString('en-US', { hour12: false });
  } catch {
    return ts;
  }
}
