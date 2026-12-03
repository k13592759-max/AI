import { useEffect, useRef, useState } from "react";
import { getJarvisWebSocketUrl, type ChatMessageRecord, type StateSnapshot } from "../services/api";

interface StreamingDraft {
  streamId: string;
  content: string;
  model: string;
}

const OFFLINE_SNAPSHOT: StateSnapshot = {
  state: "offline",
  detail: "Connecting to JARVIS backend...",
  error: null,
  audio_level: 0,
  wakeword_active: false,
  active_provider: "openrouter",
  active_model: "",
  stt_ready: false,
  tts_ready: false,
  wakeword_ready: false,
  updated_at: new Date().toISOString(),
};

export function useJarvisSocket(
  onNewMessage: (msg: ChatMessageRecord) => void,
  onCleared: () => void,
) {
  const [connected, setConnected] = useState(false);
  const [snapshot, setSnapshot] = useState<StateSnapshot>(OFFLINE_SNAPSHOT);
  const [audioLevel, setAudioLevel] = useState(0);
  const [streamDraft, setStreamDraft] = useState<StreamingDraft | null>(null);

  const onMessageRef = useRef(onNewMessage);
  const onClearedRef = useRef(onCleared);
  onMessageRef.current = onNewMessage;
  onClearedRef.current = onCleared;

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | undefined;

    const connect = () => {
      if (!active) return;
      ws = new WebSocket(getJarvisWebSocketUrl());

      ws.onopen = () => {
        if (!active) return;
        setConnected(true);
      };

      ws.onmessage = (event) => {
        if (!active) return;
        try {
          const msg = JSON.parse(event.data) as {
            type: string;
            payload: Record<string, unknown>;
          };
          if (msg.type === "state") {
            const next = msg.payload as unknown as StateSnapshot;
            setSnapshot(next);
            setAudioLevel(next.audio_level ?? 0);
          } else if (msg.type === "audio_level") {
            const lvl = Number(msg.payload.level ?? 0);
            setAudioLevel(Number.isFinite(lvl) ? lvl : 0);
          } else if (msg.type === "chat_delta") {
            const streamId = String(msg.payload.stream_id ?? "stream");
            const delta = String(msg.payload.delta ?? "");
            const model = String(msg.payload.model ?? "");
            setStreamDraft((prev) =>
              prev && prev.streamId === streamId
                ? { streamId, content: prev.content + delta, model }
                : { streamId, content: delta, model },
            );
          } else if (msg.type === "chat_message") {
            const record = msg.payload as unknown as ChatMessageRecord;
            if (record.role === "assistant") {
              setStreamDraft(null);
            }
            onMessageRef.current(record);
          } else if (msg.type === "chat_cleared") {
            setStreamDraft(null);
            onClearedRef.current();
          }
        } catch {
          // Ignore malformed frame
        }
      };

      ws.onclose = () => {
        if (!active) return;
        setConnected(false);
        setSnapshot((prev) => ({
          ...prev,
          state: "offline",
          detail: "Backend disconnected — retrying...",
          audio_level: 0,
        }));
        reconnectTimer = window.setTimeout(connect, 2000);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();
    return () => {
      active = false;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  return { connected, snapshot, audioLevel, streamDraft };
}
