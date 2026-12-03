import { useState } from "react";
import { CheckCircle2, Circle, ListTodo, Plus, Trash2 } from "lucide-react";
import type { TaskItem } from "../services/api";

interface TaskPanelProps {
  tasks: TaskItem[];
  onCreate: (title: string, priority: "low" | "normal" | "high") => Promise<void>;
  onToggle: (task: TaskItem) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}

export function TaskPanel({ tasks, onCreate, onToggle, onDelete }: TaskPanelProps) {
  const [title, setTitle] = useState("");
  const [priority, setPriority] = useState<"low" | "normal" | "high">("normal");

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = title.trim();
    if (!trimmed) return;
    setTitle("");
    await onCreate(trimmed, priority);
  };

  return (
    <section className="hud-panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <ListTodo size={16} /> Mission Tasks
        </h2>
        <span className="status-pill">{tasks.filter((t) => t.status !== "done").length} open</span>
      </div>

      <form
        onSubmit={handleAdd}
        style={{ display: "flex", gap: 6, marginBottom: 10 }}
      >
        <input
          className="hud-input"
          style={{ flex: 1, minWidth: 0, padding: "6px 10px", fontSize: "0.82rem" }}
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="Add task..."
        />
        <select
          className="hud-select"
          style={{ padding: "6px 8px", fontSize: "0.78rem" }}
          value={priority}
          onChange={(e) => setPriority(e.target.value as "low" | "normal" | "high")}
        >
          <option value="low">Low</option>
          <option value="normal">Normal</option>
          <option value="high">High</option>
        </select>
        <button type="submit" className="btn btn-primary btn-sm" disabled={!title.trim()}>
          <Plus size={14} />
        </button>
      </form>

      <div className="task-list">
        {tasks.length === 0 ? (
          <div style={{ color: "var(--text-muted)", fontSize: "0.82rem" }}>
            No tasks queued yet.
          </div>
        ) : (
          tasks.map((task) => (
            <div key={task.id} className={`task-item ${task.status === "done" ? "done" : ""}`}>
              <button
                type="button"
                className="btn btn-sm"
                style={{ border: "none", background: "transparent", padding: 2 }}
                onClick={() => onToggle(task)}
                title="Toggle task status"
              >
                {task.status === "done" ? (
                  <CheckCircle2 size={16} color="#10b981" />
                ) : (
                  <Circle size={16} color="#38bdf8" />
                )}
              </button>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div
                  className="task-title"
                  style={{
                    fontSize: "0.84rem",
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                  }}
                >
                  {task.title}
                </div>
                <div
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: "0.66rem",
                    color: task.priority === "high" ? "#fbbf24" : "var(--text-muted)",
                    textTransform: "uppercase",
                  }}
                >
                  {task.priority}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                style={{ border: "none", background: "transparent", padding: 3 }}
                onClick={() => onDelete(task.id)}
                title="Delete task"
              >
                <Trash2 size={14} color="#94a3b8" />
              </button>
            </div>
          ))
        )}
      </div>
    </section>
  );
}
