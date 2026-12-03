import { motion } from "framer-motion";
import type { AssistantStateName } from "../services/api";

interface JarvisOrbProps {
  state: AssistantStateName;
  audioLevel: number;
  detail: string;
}

const STATE_COLORS: Record<AssistantStateName, { primary: string; glow: string }> = {
  idle: { primary: "#00e5ff", glow: "rgba(0, 229, 255, 0.28)" },
  listening: { primary: "#22d3ee", glow: "rgba(34, 211, 238, 0.55)" },
  processing: { primary: "#f59e0b", glow: "rgba(245, 158, 11, 0.45)" },
  thinking: { primary: "#38bdf8", glow: "rgba(56, 189, 248, 0.5)" },
  speaking: { primary: "#00f0ff", glow: "rgba(0, 240, 255, 0.65)" },
  executing: { primary: "#10b981", glow: "rgba(16, 185, 129, 0.5)" },
  offline: { primary: "#64748b", glow: "rgba(100, 116, 139, 0.18)" },
  error: { primary: "#f43f5e", glow: "rgba(244, 63, 94, 0.5)" },
};

export function JarvisOrb({ state, audioLevel, detail }: JarvisOrbProps) {
  const palette = STATE_COLORS[state] ?? STATE_COLORS.idle;
  const activePulse =
    state === "listening" || state === "speaking" ? 1 + audioLevel * 0.24 : 1;
  const spinDuration =
    state === "thinking" || state === "processing"
      ? 2.4
      : state === "listening" || state === "speaking"
        ? 6
        : 18;

  return (
    <div className="orb-stage">
      <div
        style={{
          position: "relative",
          width: 196,
          height: 196,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        {/* Outer rotating segmented HUD ring */}
        <motion.svg
          viewBox="0 0 200 200"
          style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
          animate={{ rotate: state === "offline" ? 0 : 360 }}
          transition={{ repeat: Infinity, duration: spinDuration, ease: "linear" }}
        >
          <circle
            cx="100"
            cy="100"
            r="90"
            fill="none"
            stroke={palette.primary}
            strokeOpacity="0.35"
            strokeWidth="2"
            strokeDasharray="18 10 6 10"
          />
          <circle
            cx="100"
            cy="100"
            r="78"
            fill="none"
            stroke={palette.primary}
            strokeOpacity="0.6"
            strokeWidth="1.5"
            strokeDasharray="44 22"
          />
        </motion.svg>

        {/* Counter-rotating inner tactical ring */}
        <motion.svg
          viewBox="0 0 200 200"
          style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
          animate={{ rotate: state === "offline" ? 0 : -360 }}
          transition={{ repeat: Infinity, duration: spinDuration * 1.4, ease: "linear" }}
        >
          <circle
            cx="100"
            cy="100"
            r="63"
            fill="none"
            stroke={palette.primary}
            strokeOpacity="0.45"
            strokeWidth="2.5"
            strokeDasharray="12 16"
          />
        </motion.svg>

        {/* Audio-reactive glowing core */}
        <motion.div
          animate={{
            scale: activePulse,
            boxShadow: `0 0 ${26 + audioLevel * 38}px ${palette.glow}, inset 0 0 18px ${palette.glow}`,
          }}
          transition={{ type: "spring", stiffness: 260, damping: 20 }}
          style={{
            width: 88,
            height: 88,
            borderRadius: "999px",
            border: `2px solid ${palette.primary}`,
            background: `radial-gradient(circle, ${palette.glow} 0%, rgba(4, 12, 26, 0.92) 72%)`,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
          }}
        >
          <span
            style={{
              fontFamily: "var(--font-display)",
              fontWeight: 700,
              fontSize: "0.95rem",
              letterSpacing: "0.14em",
              color: "#ffffff",
            }}
          >
            JARVIS
          </span>
          <span
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "0.62rem",
              color: palette.primary,
              textTransform: "uppercase",
              marginTop: 2,
            }}
          >
            {state}
          </span>
        </motion.div>
      </div>
      <div className="orb-caption">{detail}</div>
    </div>
  );
}
