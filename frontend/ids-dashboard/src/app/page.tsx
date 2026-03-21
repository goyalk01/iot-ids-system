'use client';

import { useEffect, useState, useCallback } from 'react';
import { AlertTable } from '@/components/AlertTable';
import { StatsCards } from '@/components/StatsCards';
import { SeverityChart } from '@/components/SeverityChart';
import { AttackTypeChart } from '@/components/AttackTypeChart';
import { TrafficSummary } from '@/components/TrafficSummary';
import { SystemInfo } from '@/components/SystemInfo';
import type { Alert, AlertStats, TrafficData, SystemStatsData, ModelInfoData, MonitoringMetrics } from '@/types';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const API_TOKEN = process.env.NEXT_PUBLIC_API_TOKEN || '';

export default function Dashboard() {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [stats, setStats] = useState<AlertStats | null>(null);
  const [traffic, setTraffic] = useState<TrafficData | null>(null);
  const [systemStats, setSystemStats] = useState<SystemStatsData | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoData | null>(null);
  const [monitoring, setMonitoring] = useState<MonitoringMetrics | null>(null);
  const [connected, setConnected] = useState(false);
  const [lastUpdate, setLastUpdate] = useState<string>('');

  const authHeaders = API_TOKEN ? { 'x-api-token': API_TOKEN } : undefined;

  const fetchData = useCallback(async () => {
    try {
      const [alertsRes, statsRes, trafficRes, sysRes, modelRes, monitorRes] = await Promise.all([
        fetch(`${API_BASE}/api/alerts?limit=50`, { headers: authHeaders }).catch(() => null),
        fetch(`${API_BASE}/api/alerts/stats`, { headers: authHeaders }).catch(() => null),
        fetch(`${API_BASE}/api/traffic/summary`, { headers: authHeaders }).catch(() => null),
        fetch(`${API_BASE}/api/system/stats`, { headers: authHeaders }).catch(() => null),
        fetch(`${API_BASE}/api/model/info`, { headers: authHeaders }).catch(() => null),
        fetch(`${API_BASE}/api/monitoring/metrics`, { headers: authHeaders }).catch(() => null),
      ]);

      // Safely parse JSON responses with error handling
      if (alertsRes?.ok) {
        try { setAlerts(await alertsRes.json()); } catch { /* malformed JSON */ }
      }
      if (statsRes?.ok) {
        try { setStats(await statsRes.json()); } catch { /* malformed JSON */ }
      }
      if (trafficRes?.ok) {
        try { setTraffic(await trafficRes.json()); } catch { /* malformed JSON */ }
      }
      if (sysRes?.ok) {
        try { setSystemStats(await sysRes.json()); } catch { /* malformed JSON */ }
      }
      if (modelRes?.ok) {
        try { setModelInfo(await modelRes.json()); } catch { /* malformed JSON */ }
      }
      if (monitorRes?.ok) {
        try { setMonitoring(await monitorRes.json()); } catch { /* malformed JSON */ }
      }

      setConnected(true);
      setLastUpdate(new Date().toLocaleTimeString());
    } catch {
      setConnected(false);
    }
  }, []);

  // Polling
  useEffect(() => {
    fetchData();
    const interval = setInterval(fetchData, 3000);
    return () => clearInterval(interval);
  }, [fetchData]);

  // WebSocket for real-time alerts with reconnection
  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimeout: NodeJS.Timeout | null = null;
    let reconnectAttempts = 0;
    const maxReconnectAttempts = 5;

    const connect = () => {
      try {
        // Fix: Use regex to properly convert http(s) to ws(s)
        const wsUrl = API_BASE.replace(/^http/, 'ws') + '/ws/alerts';
        const protocols = API_TOKEN ? [`token.${API_TOKEN}`] : undefined;
        ws = protocols ? new WebSocket(wsUrl, protocols) : new WebSocket(wsUrl);

        ws.onmessage = (event) => {
          try {
            const alert: Alert = JSON.parse(event.data);
            setAlerts((prev) => [alert, ...prev].slice(0, 100));
          } catch {
            // Malformed JSON from WebSocket - ignore
          }
        };

        ws.onopen = () => {
          setConnected(true);
          reconnectAttempts = 0; // Reset on successful connection
        };

        ws.onclose = () => {
          setConnected(false);
          // Attempt reconnection with exponential backoff
          if (reconnectAttempts < maxReconnectAttempts) {
            const delay = Math.min(1000 * Math.pow(2, reconnectAttempts), 30000);
            reconnectTimeout = setTimeout(() => {
              reconnectAttempts++;
              connect();
            }, delay);
          }
        };

        ws.onerror = () => {
          // Error will trigger onclose, which handles reconnection
        };
      } catch {
        // WebSocket not available
      }
    };

    connect();

    return () => {
      if (reconnectTimeout) clearTimeout(reconnectTimeout);
      ws?.close();
    };
  }, []);

  return (
    <div className="min-h-screen p-6">
      {/* Header */}
      <header className="mb-8">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold tracking-tight">
              🛡️ IoT Intrusion Detection System
            </h1>
            <p className="text-slate-400 mt-1">
              Real-time network monitoring &amp; threat detection
            </p>
          </div>
          <div className="flex items-center gap-4">
            <div className="text-sm text-slate-400">
              Last update: {lastUpdate || '—'}
            </div>
            <div className={`flex items-center gap-2 px-3 py-1 rounded-full text-sm ${
              connected
                ? 'bg-green-500/20 text-green-400'
                : 'bg-red-500/20 text-red-400'
            }`}>
              <span className={`w-2 h-2 rounded-full ${
                connected ? 'bg-green-400' : 'bg-red-400'
              }`} />
              {connected ? 'Connected' : 'Disconnected'}
            </div>
          </div>
        </div>
      </header>

      {/* Stats cards row */}
      <section className="mb-8">
        <StatsCards stats={stats} traffic={traffic} />
      </section>

      {/* Charts row */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
        <div className="bg-ids-surface border border-ids-border rounded-xl p-6">
          <h2 className="text-lg font-semibold mb-4">Alerts by Severity</h2>
          <SeverityChart stats={stats} />
        </div>
        <div className="bg-ids-surface border border-ids-border rounded-xl p-6">
          <h2 className="text-lg font-semibold mb-4">Attack Types</h2>
          <AttackTypeChart stats={stats} />
        </div>
      </section>

      {/* Traffic + System info row */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
        <TrafficSummary traffic={traffic} />
        <SystemInfo systemStats={systemStats} modelInfo={modelInfo} monitoring={monitoring} />
      </section>

      {/* Alert table */}
      <section className="bg-ids-surface border border-ids-border rounded-xl p-6">
        <h2 className="text-lg font-semibold mb-4">
          Live Alerts ({alerts.length})
        </h2>
        <AlertTable alerts={alerts} />
      </section>
    </div>
  );
}
