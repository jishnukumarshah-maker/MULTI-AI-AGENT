import React, { useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function App() {
  const [topic, setTopic] = useState(
    "How Apache Kafka and Snowflake power real-time analytics pipelines"
  );
  const [threadId, setThreadId] = useState(null);
  const [status, setStatus] = useState("idle");
  const [logs, setLogs] = useState([]);
  const [draft, setDraft] = useState("");
  const [feedback, setFeedback] = useState("");
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState("");

  async function consumeSSE(endpoint, bodyPayload) {
    setStatus("running");
    setError("");

    try {
      const response = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyPayload),
      });

      if (!response.ok) {
        throw new Error(`Server responded with ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          const lines = block.split("\n");
          const eventLine = lines.find((l) => l.startsWith("event: "));
          const dataLine = lines.find((l) => l.startsWith("data: "));
          if (!eventLine || !dataLine) continue;

          const eventName = eventLine.replace("event: ", "").trim();
          const payload = JSON.parse(dataLine.replace("data: ", ""));

          if (eventName === "node_update") {
            setLogs((prev) => [...prev, payload]);
          } else if (eventName === "guardrail_blocked") {
            setError(`Guardrail Blocked Request: ${payload.reason}`);
            setMetrics(payload.metrics);
            setStatus("blocked");
          } else if (eventName === "interrupt") {
            setThreadId(payload.thread_id);
            setDraft(payload.draft);
            setMetrics(payload.metrics);
            setStatus("interrupted");
          } else if (eventName === "complete") {
            setDraft(payload.draft);
            setMetrics(payload.metrics);
            setStatus("complete");
          }
        }
      }
    } catch (err) {
      setError(err.message || "Failed to connect to backend.");
      setStatus("idle");
    }
  }

  const handleStart = (e) => {
    e.preventDefault();
    setLogs([]);
    setDraft("");
    setMetrics(null);
    consumeSSE("/api/run", { topic });
  };

  const handleDecision = (decisionText) => {
    setFeedback("");
    consumeSSE("/api/resume", {
      thread_id: threadId,
      decision: decisionText,
    });
  };

  return (
    <div style={{ maxWidth: 860, margin: "40px auto", fontFamily: "system-ui, sans-serif", padding: "0 16px" }}>
      <h2>Multi-Agent Research & Content Pipeline</h2>

      <form onSubmit={handleStart} style={{ display: "flex", gap: 8, marginBottom: 24 }}>
        <input
          value={topic}
          onChange={(e) => setTopic(e.target.value)}
          placeholder="Enter a technical topic..."
          style={{ flex: 1, padding: "10px 12px", fontSize: 15, borderRadius: 6, border: "1px solid #ccc" }}
        />
        <button
          type="submit"
          disabled={status === "running"}
          style={{ padding: "10px 18px", fontSize: 15, borderRadius: 6, background: "#111", color: "#fff", border: "none", cursor: "pointer" }}
        >
          {status === "running" ? "Running..." : "Run Pipeline"}
        </button>
      </form>

      {error && (
        <div style={{ marginBottom: 16, padding: 12, background: "#fdecea", color: "#b71c1c", borderRadius: 6, fontWeight: 500 }}>
          {error}
        </div>
      )}

      {logs.length > 0 && (
        <div style={{ marginBottom: 24, padding: 14, background: "#f7f8fa", borderRadius: 8 }}>
          <h4 style={{ margin: "0 0 10px" }}>Agent & Guardrail Execution Trace</h4>
          {logs.map((log, i) => (
            <div key={i} style={{ fontSize: 14, padding: "4px 0", borderBottom: "1px solid #eaecef" }}>
              <strong>[{log.node}]</strong> {log.summary}
              {log.sub_questions && (
                <div style={{ color: "#555", marginLeft: 12 }}>
                  Sub-questions: {log.sub_questions.join(" | ")}
                </div>
              )}
              {log.score !== null && log.score !== undefined && (
                <span style={{ marginLeft: 8, color: "#0a7" }}>(Critic: {log.score}/10)</span>
              )}
              {log.faithfulness !== null && log.faithfulness !== undefined && (
                <span style={{ marginLeft: 8, color: "#05c" }}>(Faithfulness: {Math.round(log.faithfulness * 100)}%)</span>
              )}
            </div>
          ))}
        </div>
      )}

      {draft && (
        <div style={{ marginBottom: 24, padding: 18, border: "1px solid #ddd", borderRadius: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
            <div>
              <strong>Generated Technical Summary</strong>
              {metrics?.pii_redacted && (
                <span style={{ marginLeft: 8, fontSize: 12, padding: "2px 8px", borderRadius: 12, background: "#e3f2fd", color: "#0d47a1" }}>
                  PII/Secrets Scrubbed
                </span>
              )}
            </div>
            <span style={{ fontSize: 13, padding: "2px 8px", borderRadius: 12, background: status === "interrupted" ? "#fff3cd" : "#d4edda" }}>
              {status === "interrupted" ? "Paused: Awaiting Human Approval" : "Approved & Complete"}
            </span>
          </div>
          <p style={{ whiteSpace: "pre-wrap", lineHeight: 1.6 }}>{draft}</p>

          {status === "interrupted" && (
            <div style={{ marginTop: 16, paddingTop: 16, borderTop: "1px solid #eee" }}>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  onClick={() => handleDecision("yes")}
                  style={{ padding: "8px 16px", background: "#0a7", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
                >
                  Approve Draft
                </button>
                <input
                  value={feedback}
                  onChange={(e) => setFeedback(e.target.value)}
                  placeholder="Or enter feedback to send back to Writer-Critic..."
                  style={{ flex: 1, padding: "8px 12px", borderRadius: 6, border: "1px solid #ccc" }}
                />
                <button
                  onClick={() => feedback.trim() && handleDecision(feedback)}
                  style={{ padding: "8px 16px", background: "#333", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
                >
                  Request Revision
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {metrics && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 12 }}>
          <MetricCard label="Compute Latency" value={`${metrics.compute_latency_sec}s`} />
          <MetricCard label="Parallel Speedup" value={metrics.parallel_speedup} />
          <MetricCard label="Total Tokens" value={metrics.total_tokens} />
          <MetricCard label="Critic Score" value={`${metrics.initial_score} -> ${metrics.final_score}/10`} />
          <MetricCard
            label="Faithfulness Eval"
            value={`${Math.round((metrics.faithfulness_score || 0) * 100)}% (${metrics.eval_passed ? "PASS" : "WARN"})`}
          />
        </div>
      )}
    </div>
  );
}

function MetricCard({ label, value }) {
  return (
    <div style={{ padding: 14, background: "#f7f8fa", borderRadius: 8, textAlign: "center" }}>
      <div style={{ fontSize: 12, color: "#666", marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 16, fontWeight: 700 }}>{value}</div>
    </div>
  );
}
