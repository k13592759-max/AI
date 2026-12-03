import { Cpu, HardDrive, RefreshCw } from "lucide-react";
import type { SystemInfo } from "../services/api";

interface SystemPanelProps {
  info: SystemInfo | null;
  onRefresh: () => void;
}

export function SystemPanel({ info, onRefresh }: SystemPanelProps) {
  return (
    <section className="hud-panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Cpu size={16} /> System Telemetry
        </h2>
        <button type="button" className="btn btn-sm" onClick={onRefresh} title="Refresh metrics">
          <RefreshCw size={13} />
        </button>
      </div>

      {!info ? (
        <div style={{ color: "var(--text-muted)", fontSize: "0.84rem" }}>
          Waiting for telemetry...
        </div>
      ) : (
        <>
          <div className="telemetry-grid">
            <div className="metric-card">
              <div className="metric-label">CPU Load</div>
              <div className="metric-value">
                {info.cpu_percent.toFixed(0)}% ({info.cpu_cores_logical}T)
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">System RAM</div>
              <div className="metric-value">
                {info.ram_used_gb}/{info.ram_total_gb} GB
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">GPU (RTX 2050)</div>
              <div className="metric-value">
                {info.gpu
                  ? `${info.gpu.vram_used_mb}/${info.gpu.vram_total_mb} MB`
                  : "Probe N/A"}
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">JARVIS RSS</div>
              <div className="metric-value">{info.backend_rss_mb} MB</div>
            </div>
          </div>

          <div
            style={{
              marginTop: 10,
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              fontSize: "0.75rem",
              color: "var(--text-secondary)",
              fontFamily: "var(--font-mono)",
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <HardDrive size={12} /> Python {info.python_version}
            </span>
            <span>{info.gpu ? `${info.gpu.temp_c}°C` : info.os}</span>
          </div>
        </>
      )}
    </section>
  );
}
