export type AssistantStateName =
  | "idle"
  | "listening"
  | "processing"
  | "thinking"
  | "speaking"
  | "executing"
  | "offline"
  | "error";

export type AIProviderName = "openrouter" | "gemini";

export interface ProviderStatus {
  configured: boolean;
  status: string;
  label: string;
}

export interface StateSnapshot {
  state: AssistantStateName;
  detail: string;
  error: string | null;
  audio_level: number;
  wakeword_active: boolean;
  active_provider: AIProviderName;
  active_model: string;
  stt_ready: boolean;
  tts_ready: boolean;
  wakeword_ready: boolean;
  updated_at: string;
}

export interface ChatMessageRecord {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  language: string;
  model: string;
  source: string;
  created_at: string;
}

export interface ModelInfo {
  id: string;
  name: string;
  context_length: number | null;
  pricing_prompt: string | null;
  pricing_completion: string | null;
  is_free: boolean;
}

export interface AudioDevice {
  index: number;
  name: string;
  hostapi: string;
  max_input_channels: number;
  max_output_channels: number;
  is_default_input: boolean;
  is_default_output: boolean;
}

export interface SystemInfo {
  os: string;
  architecture: string;
  python_version: string;
  cpu_percent: number;
  cpu_cores_logical: number;
  ram_total_gb: number;
  ram_used_gb: number;
  ram_available_gb: number;
  ram_percent: number;
  backend_rss_mb: number;
  gpu: {
    name: string;
    vram_used_mb: number;
    vram_total_mb: number;
    temp_c: number;
    utilization_percent: number;
  } | null;
  audio_devices: AudioDevice[];
  voice_models: {
    wakeword_ready: boolean;
    stt_ready: boolean;
    tts_ready: boolean;
  };
  piper_local_voices: string[];
}

export interface TaskItem {
  id: string;
  title: string;
  notes: string;
  status: "todo" | "in_progress" | "done";
  priority: "low" | "normal" | "high";
  due_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface JarvisSettings {
  active_provider: AIProviderName;
  api_key_configured: boolean;
  api_key_status: string;
  providers: Record<string, ProviderStatus>;
  openrouter_base_url: string;
  active_model: string;
  piper_local_voices: string[];
  wakeword_active: boolean;
  wakeword_threshold: number;
  stt_language: "auto" | "en" | "hi";
  tts_engine: "auto" | "edge" | "piper";
  tts_voice_en: string;
  tts_voice_hi: string;
  neural_voice_en: string;
  neural_voice_hi: string;
  tts_speed: number;
  speak_text_replies: boolean;
  barge_in_enabled: boolean;
  input_device: number | null;
  output_device: number | null;
}

export interface ConnectionTestResult {
  ok: boolean;
  provider: string;
  model: string;
  model_verified: boolean;
  latency_ms: number;
  message: string;
  available_model_count: number;
}

const configuredBackendOrigin = (import.meta.env.VITE_JARVIS_API_BASE_URL ?? "")
  .trim()
  .replace(/\/+$/, "");

function backendApiUrl(path: string): string {
  if (!configuredBackendOrigin) return path;
  return new URL(path, `${configuredBackendOrigin}/`).toString();
}

export function getJarvisWebSocketUrl(): string {
  if (!configuredBackendOrigin) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws`;
  }

  const backend = new URL(configuredBackendOrigin);
  const proto = backend.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${backend.host}/ws`;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(backendApiUrl(path), {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  const text = await res.text();
  let data: Record<string, unknown> = {};
  if (text) {
    try {
      data = JSON.parse(text) as Record<string, unknown>;
    } catch {
      data = { detail: text };
    }
  }
  if (!res.ok) {
    const fallback =
      res.status >= 500
        ? `Backend server unavailable or restarting (HTTP ${res.status}).`
        : `HTTP ${res.status}`;
    const detail = typeof data.detail === "string" && data.detail.trim() ? data.detail : fallback;
    throw new Error(detail);
  }
  return data as T;
}

export const jarvisApi = {
  getHealth: () =>
    apiFetch<{
      status: string;
      active_provider: AIProviderName;
      active_model: string;
      api_key_configured: boolean;
      api_key_status: string;
      providers: Record<string, ProviderStatus>;
      state: StateSnapshot;
    }>("/api/health"),

  getSystemInfo: () => apiFetch<SystemInfo>("/api/system/info"),

  getModels: (params?: {
    provider?: AIProviderName;
    refresh?: boolean;
    freeOnly?: boolean;
    search?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.provider) qs.set("provider", params.provider);
    if (params?.refresh) qs.set("refresh", "true");
    if (params?.freeOnly) qs.set("free_only", "true");
    if (params?.search) qs.set("search", params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<{
      provider: AIProviderName;
      active_model: string;
      total: number;
      models: ModelInfo[];
    }>(`/api/ai/models${suffix}`);
  },

  selectProvider: (provider: AIProviderName, model?: string) =>
    apiFetch<{ active_provider: AIProviderName; active_model: string }>("/api/ai/provider", {
      method: "POST",
      body: JSON.stringify({ provider, ...(model ? { model } : {}) }),
    }),

  selectModel: (model: string) =>
    apiFetch<{ active_provider: AIProviderName; active_model: string }>("/api/ai/model", {
      method: "POST",
      body: JSON.stringify({ model }),
    }),

  testConnection: (model?: string, provider?: AIProviderName) => {
    const qs = new URLSearchParams();
    if (provider) qs.set("provider", provider);
    if (model) qs.set("model", model);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<ConnectionTestResult>(`/api/ai/test-connection${suffix}`, {
      method: "POST",
    });
  },

  getChatHistory: () =>
    apiFetch<{ session_id: string; messages: ChatMessageRecord[] }>("/api/chat/history"),

  clearChatHistory: () => apiFetch<{ deleted: number }>("/api/chat/history", { method: "DELETE" }),

  sendChat: (message: string, language: "auto" | "en" | "hi" = "auto", speak?: boolean) =>
    apiFetch<{ user: ChatMessageRecord; assistant: ChatMessageRecord }>("/api/chat", {
      method: "POST",
      body: JSON.stringify({ message, language, speak }),
    }),

  startWakeword: () => apiFetch<{ wakeword_active: boolean }>("/api/voice/wakeword/start", { method: "POST" }),
  stopWakeword: () => apiFetch<{ wakeword_active: boolean }>("/api/voice/wakeword/stop", { method: "POST" }),
  listenOnce: () => apiFetch<{ listening_triggered: boolean }>("/api/voice/listen", { method: "POST" }),
  stopSpeaking: () => apiFetch<{ stopped: boolean }>("/api/voice/stop-speaking", { method: "POST" }),
  speakText: (text: string, language: "auto" | "en" | "hi" = "auto") =>
    apiFetch<{ speaking: boolean }>("/api/voice/speak", {
      method: "POST",
      body: JSON.stringify({ text, language }),
    }),
  downloadVoiceModels: () =>
    apiFetch<{ ok: boolean }>("/api/voice/download-models", { method: "POST" }),

  listTasks: () => apiFetch<{ tasks: TaskItem[] }>("/api/tasks"),
  createTask: (title: string, priority: "low" | "normal" | "high" = "normal") =>
    apiFetch<{ task: TaskItem }>("/api/tasks", {
      method: "POST",
      body: JSON.stringify({ title, priority }),
    }),
  updateTask: (id: string, updates: Partial<Pick<TaskItem, "title" | "status" | "priority">>) =>
    apiFetch<{ task: TaskItem }>(`/api/tasks/${id}`, {
      method: "PATCH",
      body: JSON.stringify(updates),
    }),
  deleteTask: (id: string) => apiFetch<{ deleted: boolean }>(`/api/tasks/${id}`, { method: "DELETE" }),

  getSettings: () => apiFetch<JarvisSettings>("/api/settings"),
  updateSettings: (updates: Partial<JarvisSettings>) =>
    apiFetch<JarvisSettings>("/api/settings", {
      method: "PATCH",
      body: JSON.stringify(updates),
    }),
};
