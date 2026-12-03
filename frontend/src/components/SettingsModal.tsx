import { useState } from "react";
import { CheckCircle2, RefreshCw, ShieldCheck, X } from "lucide-react";
import type {
  AIProviderName,
  AudioDevice,
  ConnectionTestResult,
  JarvisSettings,
  ModelInfo,
} from "../services/api";

interface SettingsModalProps {
  open: boolean;
  settings: JarvisSettings | null;
  models: ModelInfo[];
  audioDevices: AudioDevice[];
  onClose: () => void;
  onSave: (updates: Partial<JarvisSettings>) => Promise<void>;
  onSelectProvider: (provider: AIProviderName) => Promise<void>;
  onRefreshModels: () => Promise<void>;
  onTestConnection: (model?: string, provider?: AIProviderName) => Promise<ConnectionTestResult>;
}

export function SettingsModal({
  open,
  settings,
  models,
  audioDevices,
  onClose,
  onSave,
  onSelectProvider,
  onRefreshModels,
  onTestConnection,
}: SettingsModalProps) {
  const [modelSearch, setModelSearch] = useState("");
  const [freeOnly, setFreeOnly] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<ConnectionTestResult | null>(null);
  const [saving, setSaving] = useState(false);

  if (!open || !settings) return null;

  const inputDevices = audioDevices.filter((d) => d.max_input_channels > 0);
  const outputDevices = audioDevices.filter((d) => d.max_output_channels > 0);
  const activeProvStatus = settings.providers?.[settings.active_provider];

  const filteredModels = models.filter((m) => {
    if (freeOnly && !m.is_free) return false;
    const q = modelSearch.trim().toLowerCase();
    return !q || m.id.toLowerCase().includes(q) || m.name.toLowerCase().includes(q);
  });

  const handleTest = async () => {
    setTesting(true);
    try {
      const res = await onTestConnection(settings.active_model, settings.active_provider);
      setTestResult(res);
    } catch (err) {
      setTestResult({
        ok: false,
        provider: settings.active_provider,
        model: settings.active_model,
        model_verified: false,
        latency_ms: 0,
        message: err instanceof Error ? err.message : "Test failed",
        available_model_count: 0,
      });
    } finally {
      setTesting(false);
    }
  };

  const updateField = async (patch: Partial<JarvisSettings>) => {
    setSaving(true);
    try {
      await onSave(patch);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="panel-header">
          <h2 className="panel-title">JARVIS Configuration</h2>
          <button type="button" className="btn btn-sm" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        {/* Security & Provider Key Status */}
        <div
          style={{
            padding: "10px 12px",
            borderRadius: 10,
            background: "rgba(4, 12, 26, 0.8)",
            border: "1px solid var(--border-hud)",
            marginBottom: 14,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: "0.84rem" }}>
              <ShieldCheck size={16} color={activeProvStatus?.configured ? "#10b981" : "#f59e0b"} />
              Active Provider Key (.env): <strong>{activeProvStatus?.status ?? settings.api_key_status}</strong>
            </span>
            <button type="button" className="btn btn-sm btn-primary" onClick={handleTest} disabled={testing}>
              {testing ? "Testing..." : "Test Connection"}
            </button>
          </div>
          <div style={{ marginTop: 6, display: "flex", flexWrap: "wrap", gap: 12, fontSize: "0.75rem", color: "var(--text-secondary)", fontFamily: "var(--font-mono)" }}>
            <span>OpenRouter: {settings.providers?.openrouter?.status ?? "Unknown"}</span>
            <span>Google AI Studio: {settings.providers?.gemini?.status ?? "Unknown"}</span>
          </div>
          {testResult && (
            <div
              style={{
                marginTop: 8,
                fontSize: "0.8rem",
                color: testResult.ok ? "#34d399" : "#fda4af",
                display: "flex",
                alignItems: "center",
                gap: 6,
              }}
            >
              <CheckCircle2 size={14} /> {testResult.message}
            </div>
          )}
        </div>

        {/* AI Provider Selection */}
        <div className="setting-row">
          <label className="setting-label">AI Provider</label>
          <select
            className="hud-select"
            value={settings.active_provider}
            disabled={saving}
            onChange={(e) => {
              setTestResult(null);
              void onSelectProvider(e.target.value as AIProviderName);
            }}
          >
            <option value="openrouter">OpenRouter (openrouter.ai)</option>
            <option value="gemini">Google AI Studio (Gemini SDK)</option>
          </select>
        </div>

        {/* AI Model Selection */}
        <div className="setting-row">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <label className="setting-label">
              {settings.active_provider === "gemini" ? "Gemini Model" : "OpenRouter Model"}
            </label>
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              {settings.active_provider === "openrouter" && (
                <label style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                  <input
                    type="checkbox"
                    checked={freeOnly}
                    onChange={(e) => setFreeOnly(e.target.checked)}
                  />{" "}
                  Free models only
                </label>
              )}
              <button type="button" className="btn btn-sm" onClick={onRefreshModels}>
                <RefreshCw size={12} /> Refresh Catalog
              </button>
            </div>
          </div>
          <input
            className="hud-input"
            placeholder="Filter models (e.g. gpt-4o-mini, gemini, llama, qwen)..."
            value={modelSearch}
            onChange={(e) => setModelSearch(e.target.value)}
          />
          <select
            className="hud-select"
            value={settings.active_model}
            disabled={saving}
            onChange={(e) => updateField({ active_model: e.target.value })}
          >
            {!filteredModels.some((m) => m.id === settings.active_model) && (
              <option value={settings.active_model}>{settings.active_model}</option>
            )}
            {filteredModels.slice(0, 120).map((m) => (
              <option key={m.id} value={m.id}>
                {m.id} {m.is_free ? "(free)" : ""}
              </option>
            ))}
          </select>
        </div>

        {/* Speech Language & Speed */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <div className="setting-row">
            <label className="setting-label">Speech Recognition Language</label>
            <select
              className="hud-select"
              value={settings.stt_language}
              onChange={(e) =>
                updateField({ stt_language: e.target.value as "auto" | "en" | "hi" })
              }
            >
              <option value="auto">Auto (English + Hindi)</option>
              <option value="en">English</option>
              <option value="hi">Hindi</option>
            </select>
          </div>

          <div className="setting-row">
            <label className="setting-label">
              Voice Speed ({settings.tts_speed.toFixed(2)}x)
            </label>
            <input
              type="range"
              min="0.7"
              max="1.4"
              step="0.05"
              value={settings.tts_speed}
              onChange={(e) => updateField({ tts_speed: Number(e.target.value) })}
            />
          </div>
        </div>

        {/* Voice Output Engine & Neural Voices */}
        <div className="setting-row">
          <label className="setting-label">Voice Output Engine</label>
          <select
            className="hud-select"
            value={settings.tts_engine}
            onChange={(e) =>
              updateField({ tts_engine: e.target.value as "auto" | "edge" | "piper" })
            }
          >
            <option value="auto">Auto — Neural HD + Offline Piper Fallback (Recommended)</option>
            <option value="edge">Neural HD Only (Edge Neural Voices)</option>
            <option value="piper">100% Offline Only (Piper ONNX)</option>
          </select>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <div className="setting-row">
            <label className="setting-label">Neural HD English Voice</label>
            <select
              className="hud-select"
              value={settings.neural_voice_en}
              onChange={(e) => updateField({ neural_voice_en: e.target.value })}
            >
              <option value="en-GB-RyanNeural">en-GB-RyanNeural (British Male)</option>
              <option value="en-IN-PrabhatNeural">en-IN-PrabhatNeural (Indian Male)</option>
              <option value="en-IN-NeerjaNeural">en-IN-NeerjaNeural (Indian Female)</option>
              <option value="en-US-GuyNeural">en-US-GuyNeural (US Male)</option>
              <option value="en-US-JennyNeural">en-US-JennyNeural (US Female)</option>
            </select>
          </div>
          <div className="setting-row">
            <label className="setting-label">Neural HD Hindi Voice</label>
            <select
              className="hud-select"
              value={settings.neural_voice_hi}
              onChange={(e) => updateField({ neural_voice_hi: e.target.value })}
            >
              <option value="hi-IN-MadhurNeural">hi-IN-MadhurNeural (Hindi Male)</option>
              <option value="hi-IN-SwaraNeural">hi-IN-SwaraNeural (Hindi Female)</option>
            </select>
          </div>
        </div>

        {/* Piper Offline Voices */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <div className="setting-row">
            <label className="setting-label">Piper English Voice</label>
            <select
              className="hud-select"
              value={settings.tts_voice_en}
              onChange={(e) => updateField({ tts_voice_en: e.target.value })}
            >
              {Array.from(
                new Set([
                  settings.tts_voice_en,
                  ...settings.piper_local_voices.filter((v) => v.startsWith("en_")),
                ]),
              ).map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </div>
          <div className="setting-row">
            <label className="setting-label">Piper Hindi Voice</label>
            <select
              className="hud-select"
              value={settings.tts_voice_hi}
              onChange={(e) => updateField({ tts_voice_hi: e.target.value })}
            >
              {Array.from(
                new Set([
                  settings.tts_voice_hi,
                  ...settings.piper_local_voices.filter((v) => v.startsWith("hi_")),
                ]),
              ).map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Wake-Word & Audio Devices */}
        <div className="setting-row">
          <label className="setting-label">
            Wake Word Sensitivity ({settings.wakeword_threshold.toFixed(2)})
          </label>
          <input
            type="range"
            min="0.2"
            max="0.9"
            step="0.05"
            value={settings.wakeword_threshold}
            onChange={(e) => updateField({ wakeword_threshold: Number(e.target.value) })}
          />
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <div className="setting-row">
            <label className="setting-label">Microphone Input</label>
            <select
              className="hud-select"
              value={settings.input_device ?? -1}
              onChange={(e) => updateField({ input_device: Number(e.target.value) })}
            >
              <option value={-1}>OS Default Microphone</option>
              {inputDevices.map((d) => (
                <option key={d.index} value={d.index}>
                  [{d.index}] {d.name} ({d.hostapi})
                </option>
              ))}
            </select>
          </div>
          <div className="setting-row">
            <label className="setting-label">Speaker Output</label>
            <select
              className="hud-select"
              value={settings.output_device ?? -1}
              onChange={(e) => updateField({ output_device: Number(e.target.value) })}
            >
              <option value={-1}>OS Default Speaker</option>
              {outputDevices.map((d) => (
                <option key={d.index} value={d.index}>
                  [{d.index}] {d.name} ({d.hostapi})
                </option>
              ))}
            </select>
          </div>
        </div>

        <label
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            fontSize: "0.84rem",
            color: "var(--text-secondary)",
            marginTop: 6,
            cursor: "pointer",
          }}
        >
          <input
            type="checkbox"
            checked={settings.barge_in_enabled}
            onChange={(e) => updateField({ barge_in_enabled: e.target.checked })}
          />
          Enable voice barge-in while speaking (recommended for headphones)
        </label>
      </div>
    </div>
  );
}
