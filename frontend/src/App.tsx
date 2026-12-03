import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Download,
  Mic,
  MicOff,
  Radio,
  Settings as SettingsIcon,
  Square,
  Volume2,
  Zap,
} from "lucide-react";
import { ConversationPanel } from "./components/ConversationPanel";
import { JarvisOrb } from "./components/JarvisOrb";
import { SettingsModal } from "./components/SettingsModal";
import { SystemPanel } from "./components/SystemPanel";
import { TaskPanel } from "./components/TaskPanel";
import { useJarvisSocket } from "./hooks/useJarvisSocket";
import {
  jarvisApi,
  type AIProviderName,
  type AssistantStateName,
  type ChatMessageRecord,
  type ConnectionTestResult,
  type JarvisSettings,
  type ModelInfo,
  type SystemInfo,
  type TaskItem,
} from "./services/api";

function stateTone(state: AssistantStateName): "cyan" | "emerald" | "amber" | "rose" | "slate" {
  switch (state) {
    case "executing":
      return "emerald";
    case "processing":
    case "thinking":
      return "amber";
    case "error":
      return "rose";
    case "offline":
      return "slate";
    default:
      return "cyan";
  }
}

export function App() {
  const [messages, setMessages] = useState<ChatMessageRecord[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [tasks, setTasks] = useState<TaskItem[]>([]);
  const [settings, setSettings] = useState<JarvisSettings | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sending, setSending] = useState(false);
  const [uiError, setUiError] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [downloadingModels, setDownloadingModels] = useState(false);

  const handleNewMessage = useCallback((msg: ChatMessageRecord) => {
    setMessages((prev) => (prev.some((m) => m.id === msg.id) ? prev : [...prev, msg]));
  }, []);

  const handleCleared = useCallback(() => {
    setMessages([]);
  }, []);

  const { connected, snapshot, audioLevel, streamDraft } = useJarvisSocket(
    handleNewMessage,
    handleCleared,
  );

  const refreshSystem = useCallback(async () => {
    try {
      const info = await jarvisApi.getSystemInfo();
      setSystemInfo(info);
    } catch {
      // Keep previous telemetry when backend is restarting
    }
  }, []);

  const refreshModels = useCallback(async (force = false, provider?: AIProviderName) => {
    try {
      const res = await jarvisApi.getModels({ provider, refresh: force });
      setModels(res.models);
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Failed to load models");
    }
  }, []);

  const loadInitial = useCallback(async () => {
    try {
      const [hist, taskRes, cfg, sys] = await Promise.all([
        jarvisApi.getChatHistory(),
        jarvisApi.listTasks(),
        jarvisApi.getSettings(),
        jarvisApi.getSystemInfo(),
      ]);
      setMessages(hist.messages);
      setTasks(taskRes.tasks);
      setSettings(cfg);
      setSystemInfo(sys);
      setUiError(null);
      await refreshModels(false, cfg.active_provider);
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Backend initialization error");
    }
  }, [refreshModels]);

  useEffect(() => {
    if (connected) {
      void loadInitial();
    }
  }, [connected, loadInitial]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void refreshSystem();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [refreshSystem]);

  const handleSendChat = async (text: string) => {
    setSending(true);
    setUiError(null);
    setStatusNotice(null);
    try {
      await jarvisApi.sendChat(
        text,
        settings?.stt_language ?? "auto",
        settings?.speak_text_replies ?? false,
      );
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Failed to generate reply");
    } finally {
      setSending(false);
    }
  };

  const handleTestConnection = async (
    model?: string,
    provider?: AIProviderName,
  ): Promise<ConnectionTestResult> => {
    setUiError(null);
    const res = await jarvisApi.testConnection(model, provider);
    if (res.ok) {
      setStatusNotice(res.message);
    } else {
      setUiError(res.message);
    }
    return res;
  };

  const handleToggleWakeword = async () => {
    setUiError(null);
    try {
      if (snapshot.wakeword_active) {
        await jarvisApi.stopWakeword();
      } else {
        await jarvisApi.startWakeword();
      }
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Wake-word toggle failed");
    }
  };

  const handleListenOnce = async () => {
    setUiError(null);
    try {
      await jarvisApi.listenOnce();
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Microphone listen failed");
    }
  };

  const handleStopSpeaking = async () => {
    try {
      await jarvisApi.stopSpeaking();
    } catch {
      // Ignore
    }
  };

  const handleDownloadModels = async () => {
    setDownloadingModels(true);
    setUiError(null);
    try {
      await jarvisApi.downloadVoiceModels();
      await refreshSystem();
      setStatusNotice("Offline voice models verified and ready.");
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Voice model download failed");
    } finally {
      setDownloadingModels(false);
    }
  };

  const handleUpdateSettings = async (patch: Partial<JarvisSettings>) => {
    const updated = await jarvisApi.updateSettings(patch);
    setSettings(updated);
  };

  const handleSelectProvider = async (provider: AIProviderName) => {
    setUiError(null);
    try {
      const res = await jarvisApi.selectProvider(provider);
      const refreshedSettings = await jarvisApi.getSettings();
      setSettings(refreshedSettings);
      await refreshModels(false, res.active_provider);
      setStatusNotice(`Switched AI provider to ${provider === "gemini" ? "Google AI Studio" : "OpenRouter"} (${res.active_model})`);
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Failed to switch AI provider");
    }
  };

  const handleSelectModel = async (modelId: string) => {
    setUiError(null);
    try {
      await jarvisApi.selectModel(modelId);
      setSettings((prev) => (prev ? { ...prev, active_model: modelId } : prev));
      setStatusNotice(`Switched model to ${modelId}`);
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Failed to switch model");
    }
  };

  const handleCreateTask = async (title: string, priority: "low" | "normal" | "high") => {
    const res = await jarvisApi.createTask(title, priority);
    setTasks((prev) => [res.task, ...prev]);
  };

  const handleToggleTask = async (task: TaskItem) => {
    const nextStatus = task.status === "done" ? "todo" : "done";
    const res = await jarvisApi.updateTask(task.id, { status: nextStatus });
    setTasks((prev) => prev.map((t) => (t.id === task.id ? res.task : t)));
  };

  const handleDeleteTask = async (id: string) => {
    await jarvisApi.deleteTask(id);
    setTasks((prev) => prev.filter((t) => t.id !== id));
  };

  const activeError = uiError || snapshot.error;
  const activeProvider: AIProviderName =
    snapshot.active_provider || settings?.active_provider || "openrouter";
  const activeModel = snapshot.active_model || settings?.active_model || "openai/gpt-4o-mini";
  const activeKeyConfigured =
    settings?.providers?.[activeProvider]?.configured ?? settings?.api_key_configured ?? false;
  const allVoiceReady = snapshot.wakeword_ready && snapshot.stt_ready && snapshot.tts_ready;

  return (
    <div className="hud-shell">
      {/* Top HUD Bar */}
      <header className="hud-topbar">
        <div className="brand-group">
          <div>
            <h1 className="brand-title">J.A.R.V.I.S</h1>
            <div className="brand-sub">PERSONAL AI OPERATING ASSISTANT // OFFLINE VOICE + OPENROUTER / GEMINI</div>
          </div>
        </div>

        <div className="topbar-controls">
          <span className="status-pill" data-tone={connected ? "emerald" : "rose"}>
            <Radio size={12} /> {connected ? "LINK ONLINE" : "RECONNECTING"}
          </span>
          <span className="status-pill" data-tone={stateTone(snapshot.state)}>
            <Activity size={12} /> {snapshot.state.toUpperCase()}
          </span>

          <select
            className="hud-select"
            style={{ padding: "6px 10px", fontSize: "0.82rem" }}
            value={activeProvider}
            onChange={(e) => void handleSelectProvider(e.target.value as AIProviderName)}
            title="Select AI Provider"
          >
            <option value="openrouter">OpenRouter</option>
            <option value="gemini">Google AI Studio</option>
          </select>

          <select
            className="hud-select"
            style={{ maxWidth: 220, padding: "6px 10px", fontSize: "0.82rem" }}
            value={activeModel}
            onChange={(e) => handleSelectModel(e.target.value)}
            title="Select AI Model"
          >
            {!models.some((m) => m.id === activeModel) && (
              <option value={activeModel}>{activeModel}</option>
            )}
            {models.slice(0, 60).map((m) => (
              <option key={m.id} value={m.id}>
                {m.id}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void handleTestConnection(activeModel, activeProvider)}
          >
            <Zap size={14} /> Test API
          </button>

          <button type="button" className="btn btn-sm" onClick={() => setSettingsOpen(true)}>
            <SettingsIcon size={14} /> Settings
          </button>
        </div>
      </header>

      {/* Banners */}
      {settings && !activeKeyConfigured && (
        <div className="error-banner" style={{ borderColor: "rgba(245, 158, 11, 0.55)", background: "rgba(245, 158, 11, 0.12)", color: "#fde68a" }}>
          <span>
            <strong>
              {activeProvider === "gemini" ? "Google AI Studio" : "OpenRouter"} API key not configured:
            </strong>{" "}
            Add your{" "}
            <code>{activeProvider === "gemini" ? "GEMINI_API_KEY" : "OPENROUTER_API_KEY"}</code> in{" "}
            <code>jarvis/.env</code> and restart the backend to enable live AI replies.
          </span>
          <button type="button" className="btn btn-sm" onClick={() => setSettingsOpen(true)}>
            Check Status
          </button>
        </div>
      )}

      {activeError && (
        <div className="error-banner">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <AlertTriangle size={16} /> {activeError}
          </span>
          <button type="button" className="btn btn-sm" onClick={() => setUiError(null)}>
            Dismiss
          </button>
        </div>
      )}

      {statusNotice && !activeError && (
        <div
          className="error-banner"
          style={{
            borderColor: "rgba(16, 185, 129, 0.45)",
            background: "rgba(16, 185, 129, 0.1)",
            color: "#a7f3d0",
          }}
        >
          <span>{statusNotice}</span>
          <button type="button" className="btn btn-sm" onClick={() => setStatusNotice(null)}>
            Dismiss
          </button>
        </div>
      )}

      {/* Main 3-Column HUD */}
      <main className="hud-grid">
        {/* Left Column: Orb + Voice Deck + System Info */}
        <div className="hud-col">
          <section className="hud-panel">
            <JarvisOrb
              state={snapshot.state}
              audioLevel={audioLevel}
              detail={snapshot.detail}
            />

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 12 }}>
              <button
                type="button"
                className={`btn ${snapshot.wakeword_active ? "btn-primary" : ""}`}
                onClick={() => void handleToggleWakeword()}
              >
                {snapshot.wakeword_active ? <Mic size={15} /> : <MicOff size={15} />}
                {snapshot.wakeword_active ? "Wake Word ON" : "Arm Hey JARVIS"}
              </button>

              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleListenOnce()}
              >
                <Mic size={15} /> Listen Now
              </button>
            </div>

            <button
              type="button"
              className="btn btn-danger"
              style={{ width: "100%", marginTop: 8 }}
              onClick={() => void handleStopSpeaking()}
              disabled={snapshot.state !== "speaking" && snapshot.state !== "listening"}
            >
              <Square size={14} /> Interrupt / Stop Audio
            </button>

            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: 6,
                marginTop: 12,
                justifyContent: "center",
              }}
            >
              <span className="status-pill" data-tone={snapshot.wakeword_ready ? "emerald" : "amber"}>
                WakeWord {snapshot.wakeword_ready ? "OK" : "Missing"}
              </span>
              <span className="status-pill" data-tone={snapshot.stt_ready ? "emerald" : "amber"}>
                Whisper {snapshot.stt_ready ? "OK" : "Missing"}
              </span>
              <span className="status-pill" data-tone={snapshot.tts_ready ? "emerald" : "amber"}>
                Piper {snapshot.tts_ready ? "OK" : "Missing"}
              </span>
            </div>

            {connected && !allVoiceReady && (
              <button
                type="button"
                className="btn btn-sm"
                style={{ width: "100%", marginTop: 10 }}
                disabled={downloadingModels}
                onClick={() => void handleDownloadModels()}
              >
                <Download size={14} />{" "}
                {downloadingModels ? "Downloading Models..." : "Download Missing Voice Models"}
              </button>
            )}
          </section>

          <SystemPanel info={systemInfo} onRefresh={() => void refreshSystem()} />
        </div>

        {/* Center Column: Conversation Panel */}
        <div className="hud-col">
          <ConversationPanel
            messages={messages}
            streamingContent={streamDraft?.content ?? null}
            streamingModel={streamDraft?.model ?? null}
            sending={sending}
            speakReplies={settings?.speak_text_replies ?? false}
            onToggleSpeakReplies={(next) => void handleUpdateSettings({ speak_text_replies: next })}
            onSend={handleSendChat}
            onSpeakMessage={async (text) => {
              await jarvisApi.speakText(text, settings?.stt_language ?? "auto");
            }}
            onClear={async () => {
              await jarvisApi.clearChatHistory();
              setMessages([]);
            }}
          />
        </div>

        {/* Right Column: Tasks + Quick Actions */}
        <div className="hud-col hud-col-right">
          <TaskPanel
            tasks={tasks}
            onCreate={handleCreateTask}
            onToggle={handleToggleTask}
            onDelete={handleDeleteTask}
          />

          <section className="hud-panel">
            <div className="panel-header">
              <h2 className="panel-title">
                <Zap size={16} /> Quick Actions
              </h2>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <button
                type="button"
                className="btn"
                onClick={() => void handleTestConnection(activeModel, activeProvider)}
              >
                <Zap size={14} /> Verify {activeProvider === "gemini" ? "Gemini" : "OpenRouter"} API
              </button>
              <button
                type="button"
                className="btn"
                onClick={() =>
                  void jarvisApi.speakText(
                    "All core systems are online. Ready for your command.",
                    "en",
                  )
                }
              >
                <Volume2 size={14} /> Voice Check (English)
              </button>
              <button
                type="button"
                className="btn"
                onClick={() =>
                  void jarvisApi.speakText("नमस्ते, जार्विस ऑनलाइन है और आपकी सहायता के लिए तैयार है।", "hi")
                }
              >
                <Volume2 size={14} /> Voice Check (Hindi)
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => void handleListenOnce()}
              >
                <Mic size={14} /> Trigger Voice Query
              </button>
            </div>
          </section>
        </div>
      </main>

      <SettingsModal
        open={settingsOpen}
        settings={settings}
        models={models}
        audioDevices={systemInfo?.audio_devices ?? []}
        onClose={() => setSettingsOpen(false)}
        onSave={handleUpdateSettings}
        onSelectProvider={handleSelectProvider}
        onRefreshModels={() => refreshModels(true, activeProvider)}
        onTestConnection={handleTestConnection}
      />
    </div>
  );
}
export default App;
