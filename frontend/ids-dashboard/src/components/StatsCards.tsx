import type { AlertStats, TrafficData } from '@/types';

interface StatsCardsProps {
  stats: AlertStats | null;
  traffic: TrafficData | null;
}

export function StatsCards({ stats, traffic }: StatsCardsProps) {
  const cards = [
    {
      label: 'Total Alerts',
      value: stats?.total ?? 0,
      colour: 'text-cyan-400',
      bg: 'bg-cyan-500/10',
      icon: '🚨',
    },
    {
      label: 'Critical',
      value: stats?.by_severity?.critical ?? 0,
      colour: 'text-red-400',
      bg: 'bg-red-500/10',
      icon: '🔴',
    },
    {
      label: 'High',
      value: stats?.by_severity?.high ?? 0,
      colour: 'text-orange-400',
      bg: 'bg-orange-500/10',
      icon: '🟠',
    },
    {
      label: 'Packets Processed',
      value: traffic?.packets_processed ?? 0,
      colour: 'text-blue-400',
      bg: 'bg-blue-500/10',
      icon: '📦',
    },
    {
      label: 'Flows Analysed',
      value: traffic?.flows_emitted ?? 0,
      colour: 'text-purple-400',
      bg: 'bg-purple-500/10',
      icon: '🔁',
    },
    {
      label: 'Detection Methods',
      value: Object.keys(stats?.by_method ?? {}).length,
      colour: 'text-green-400',
      bg: 'bg-green-500/10',
      icon: '🔍',
    },
  ];

  return (
    <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
      {cards.map((card) => (
        <div
          key={card.label}
          className={`${card.bg} border border-ids-border rounded-xl p-4`}
        >
          <div className="flex items-center gap-2 mb-2">
            <span>{card.icon}</span>
            <span className="text-xs text-slate-400 uppercase tracking-wide">
              {card.label}
            </span>
          </div>
          <div className={`text-2xl font-bold ${card.colour}`}>
            {card.value.toLocaleString()}
          </div>
        </div>
      ))}
    </div>
  );
}
