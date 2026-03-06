import type { TrafficData } from '@/types';

interface TrafficSummaryProps {
  traffic: TrafficData | null;
}

export function TrafficSummary({ traffic }: TrafficSummaryProps) {
  return (
    <div className="bg-ids-surface border border-ids-border rounded-xl p-6">
      <h2 className="text-lg font-semibold mb-4">Network Traffic</h2>
      <div className="space-y-4">
        <InfoRow
          label="Capture Status"
          value={
            <span className={`flex items-center gap-2 ${
              traffic?.capture_running ? 'text-green-400' : 'text-red-400'
            }`}>
              <span className={`w-2 h-2 rounded-full ${
                traffic?.capture_running ? 'bg-green-400' : 'bg-red-400'
              }`} />
              {traffic?.capture_running ? 'Running' : 'Stopped'}
            </span>
          }
        />
        <InfoRow
          label="Packets Processed"
          value={
            <span className="text-blue-400 font-mono">
              {(traffic?.packets_processed ?? 0).toLocaleString()}
            </span>
          }
        />
        <InfoRow
          label="Flows Analysed"
          value={
            <span className="text-purple-400 font-mono">
              {(traffic?.flows_emitted ?? 0).toLocaleString()}
            </span>
          }
        />
        <InfoRow
          label="Avg Packets/Flow"
          value={
            <span className="text-cyan-400 font-mono">
              {traffic && traffic.flows_emitted > 0
                ? (traffic.packets_processed / traffic.flows_emitted).toFixed(1)
                : '—'}
            </span>
          }
        />
      </div>
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between items-center py-2 border-b border-ids-border/50">
      <span className="text-slate-400 text-sm">{label}</span>
      <span className="text-sm">{value}</span>
    </div>
  );
}
