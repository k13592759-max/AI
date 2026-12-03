import { useEffect, useRef, useState } from "react";
import { Send, Trash2, Volume2 } from "lucide-react";
import type { ChatMessageRecord } from "../services/api";

interface ConversationPanelProps {
  messages: ChatMessageRecord[];
  streamingContent: string | null;
  streamingModel: string | null;
  sending: boolean;
  speakReplies: boolean;
  onToggleSpeakReplies: (next: boolean) => void;
  onSend: (text: string) => Promise<void>;
  onSpeakMessage: (text: string) => Promise<void>;
  onClear: () => Promise<void>;
}

export function ConversationPanel({
  messages,
  streamingContent,
  streamingModel,
  sending,
  speakReplies,
  onToggleSpeakReplies,
  onSend,
  onSpeakMessage,
  onClear,
}: ConversationPanelProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamingContent]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;
    setInput("");
    await onSend(trimmed);
  };

  return (
    <section className="hud-panel chat-panel">
      <div className="panel-header">
        <h2 className="panel-title">Neural Dialogue Stream</h2>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              fontSize: "0.78rem",
              color: "var(--text-secondary)",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={speakReplies}
              onChange={(e) => onToggleSpeakReplies(e.target.checked)}
            />
            Speak replies
          </label>
          <button
            type="button"
            className="btn btn-sm"
            onClick={onClear}
            title="Clear conversation history"
          >
            <Trash2 size={14} /> Clear
          </button>
        </div>
      </div>

      <div className="chat-messages">
        {messages.length === 0 && !streamingContent && (
          <div
            style={{
              margin: "auto",
              textAlign: "center",
              maxWidth: 420,
              color: "var(--text-secondary)",
              fontSize: "0.9rem",
              lineHeight: 1.6,
            }}
          >
            <div
              style={{
                fontFamily: "var(--font-display)",
                fontSize: "1.15rem",
                color: "var(--cyan)",
                marginBottom: 6,
                letterSpacing: "0.08em",
              }}
            >
              SYSTEM STANDBY
            </div>
            Click <strong>Listen Now</strong>, arm <strong>Hey JARVIS</strong> wake word, or type
            in English or Hindi below to start.
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} className={`chat-bubble ${msg.role}`}>
            <div>{msg.content}</div>
            <div className="chat-meta">
              <span>
                {msg.role === "user" ? `YOU • ${msg.source.toUpperCase()}` : msg.model || "JARVIS"}
              </span>
              {msg.role === "assistant" && (
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ padding: "2px 7px", fontSize: "0.7rem" }}
                  onClick={() => onSpeakMessage(msg.content)}
                  title="Speak response via Piper TTS"
                >
                  <Volume2 size={12} /> Speak
                </button>
              )}
            </div>
          </div>
        ))}

        {streamingContent && (
          <div className="chat-bubble assistant">
            <div>{streamingContent}</div>
            <div className="chat-meta">
              <span>{streamingModel || "JARVIS"} • STREAMING...</span>
            </div>
          </div>
        )}
        <div ref={endRef} />
      </div>

      <form className="chat-composer" onSubmit={handleSubmit}>
        <input
          className="hud-input"
          style={{ flex: 1 }}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Message JARVIS in English or Hindi (e.g., Hey JARVIS, how are you?)..."
          disabled={sending}
        />
        <button type="submit" className="btn btn-primary" disabled={sending || !input.trim()}>
          <Send size={15} /> {sending ? "Sending" : "Send"}
        </button>
      </form>
    </section>
  );
}
