"use client";

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import { apiFetch, AskResponse, ChatTurn, CitationItem } from "@/lib/api";
import { MarkdownText } from "@/components/MarkdownText";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  citations?: CitationItem[];
  trace?: AskResponse["pipeline_trace"];
}

interface VisitorChatProps {
  token: string;
  isEmbed?: boolean;
}

/**
 * Public visitor chat interface backed by `/api/ask` and an opaque `ast_...` assistant token.
 * Sends recent turns as `history` for follow-up contextualization and displays System 1 decision traces.
 */
export function VisitorChat({ token, isEmbed = false }: VisitorChatProps) {
  const [orgName, setOrgName] = useState("Loading Assistant…");
  const [statusLabel, setStatusLabel] = useState("Connecting");
  const [statusBad, setStatusBad] = useState(false);
  const [tokenError, setTokenError] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [welcomeMsg, setWelcomeMsg] = useState("");
  const [docFilenames, setDocFilenames] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);

  const endRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    if (!token) {
      setOrgName("Invalid Assistant URL");
      setStatusLabel("Missing Token");
      setStatusBad(true);
      setTokenError("No assistant token was provided in the URL.");
      return;
    }

    apiFetch<{
      organization_name: string;
      active: boolean;
      document_filenames?: string[];
      welcome_message: string;
    }>(
      `/api/assistant/public/${encodeURIComponent(token)}`
    )
      .then((meta) => {
        setOrgName(`${meta.organization_name} Assistant`);
        setStatusLabel("Verified Tenant");
        setStatusBad(false);
        setDocFilenames(meta.document_filenames || []);
        setWelcomeMsg(meta.welcome_message);
        setMessages([
          {
            id: "welcome",
            role: "assistant",
            text: meta.welcome_message,
          },
        ]);
      })
      .catch((err) => {
        setOrgName("Assistant Unavailable");
        setStatusLabel("Invalid / Revoked");
        setStatusBad(true);
        setTokenError(err instanceof Error ? err.message : "Assistant token is invalid or revoked.");
      });
  }, [token]);

  const sampleQuestions = orgName.toLowerCase().includes("nalanda")
    ? [
        [
          "Multi-condition: Fee waiver",
          "Am I eligible for the Merit Fee Waiver if I scored 92% in Class X boards with 88% attendance and already hold a Sports Quota Concession?",
        ],
        [
          "Eligible case: 91% + 89% attendance",
          "Am I eligible for the Merit Fee Waiver if I scored 91% in Class X boards with 89% attendance and no sports quota concession?",
        ],
        [
          "Comparison: School bus",
          "Compare the Zone A Short Route and Zone B Extended Route school bus plans.",
        ],
        [
          "Out-of-scope check",
          "What is the hostel laundry fee and swimming pool membership fee for non-students?",
        ],
      ]
    : orgName.toLowerCase().includes("vidya")
    ? [
        [
          "Multi-condition: Staff leave",
          "Can I take 8 consecutive days of paid casual leave if I have 6 months of tenure as a full-time teacher?",
        ],
        [
          "Multi-condition: GST receipt",
          "Will my INR 900 domestic educational trip meal expense be reimbursed if I lost my GST receipt?",
        ],
        [
          "Comparison: Clubs vs Olympiad",
          "What is the difference between Day Scholar Hobby Clubs and Weekend STEM & Olympiad Camp?",
        ],
        ["Out-of-scope check", "What is Vidya Mandir's NEET coaching batch fee and canteen samosa price?"],
      ]
    : [
        ["What can you help with?", "What can you do for me?"],
        [
          docFilenames[0] ? `Summary: ${docFilenames[0]}` : "Key policies summary",
          docFilenames[0]
            ? `Summarize the key rules and requirements in ${docFilenames[0]}.`
            : "Summarize the key policies and rules in your uploaded documents.",
        ],
        [
          "Eligibility & limits",
          "What eligibility requirements, limits, or approval steps apply?",
        ],
        [
          "Out-of-scope check",
          "What is this organization's office Wi-Fi password or parking fee?",
        ],
      ];

  async function submitQuestion() {
    const trimmed = question.trim();
    if (!trimmed || sending || statusBad) return;

    // Send up to 8 recent turns (excluding transient status/welcome bubbles) for follow-up resolution
    const historyPayload: ChatTurn[] = messages
      .filter((m) => m.id !== "welcome" && !m.id.startsWith("t_") && !m.id.startsWith("e_"))
      .slice(-8)
      .map((m) => ({ role: m.role, content: m.text }));

    const userMsg: ChatMessage = { id: `u_${Date.now()}`, role: "user", text: trimmed };
    const thinkingId = `t_${Date.now()}`;
    setMessages((prev) => [
      ...prev,
      userMsg,
      { id: thinkingId, role: "assistant", text: "Retrieving Qdrant knowledge & executing System 1 decisions…" },
    ]);
    setQuestion("");
    setSending(true);

    try {
      const res = await apiFetch<AskResponse>("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token, question: trimmed, history: historyPayload }),
      });

      setMessages((prev) =>
        prev.map((m) =>
          m.id === thinkingId
            ? {
                id: `a_${Date.now()}`,
                role: "assistant",
                text: res.answer,
                citations: res.citations,
                trace: res.pipeline_trace,
              }
            : m
        )
      );
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : "Unable to process question.";
      setMessages((prev) =>
        prev.map((m) =>
          m.id === thinkingId ? { id: `e_${Date.now()}`, role: "assistant", text: `Error: ${errMsg}` } : m
        )
      );
    } finally {
      setSending(false);
      inputRef.current?.focus();
    }
  }

  function handleFormSubmit(e: FormEvent) {
    e.preventDefault();
    submitQuestion();
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submitQuestion();
    }
  }

  return (
    <div className={`chat-shell ${isEmbed ? "embed-mode" : ""}`}>
      <header className="chat-header">
        <div style={{ display: "flex", alignItems: "center", gap: "0.65rem" }}>
          <div className="brand-mark" aria-hidden="true">
            AI
          </div>
          <div>
            <h1 style={{ fontSize: "1.05rem", margin: 0 }}>{orgName}</h1>
            <div className="muted" style={{ fontSize: "0.78rem" }}>
              Qdrant Hybrid Retrieval · LLM + Parallel System 1 Decisions
            </div>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
          <span className={`badge ${statusBad ? "badge-danger" : "badge-success"}`}>{statusLabel}</span>
          {!statusBad && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setMessages(welcomeMsg ? [{ id: "welcome", role: "assistant", text: welcomeMsg }] : []);
                inputRef.current?.focus();
              }}
            >
              New Chat
            </button>
          )}
        </div>
      </header>

      <main className="chat-messages" aria-live="polite" aria-label="Conversation transcript">
        {tokenError && (
          <div className="alert alert-error" role="alert">
            {tokenError}
          </div>
        )}

        {messages.map((m) => (
          <div key={m.id} className={`msg ${m.role === "user" ? "msg-user" : "msg-assistant"}`}>
            <div className="msg-bubble">
              {m.role === "assistant" ? <MarkdownText content={m.text} /> : m.text}
            </div>

            {m.citations && m.citations.length > 0 && (
              <div className="citations-box">
                <strong>Document References:</strong>
                {m.citations.map((c, idx) => (
                  <div key={`${c.reference}_${idx}`} className="citation-item">
                    <span>
                      <strong>{c.reference}</strong>{" "}
                      <span className="muted">(relevance {c.relevance_score})</span>
                    </span>
                    <span className="muted">{c.excerpt}</span>
                  </div>
                ))}
              </div>
            )}

            {m.trace && (
              <details className="trace-details">
                <summary>
                  System 1 + LLM Decision Trace · {m.trace.question_type} ·{" "}
                  {m.trace.combined_result.parallel_tasks_executed} parallel decisions · {m.trace.latency_ms} ms
                </summary>
                <div className="trace-grid">
                  <div className="decision-row">
                    LLM Understand: {m.trace.llm_understanding_provider} | System 1: {m.trace.system1_engine} | LLM
                    Answer: {m.trace.llm_answer_provider}
                  </div>
                  {Object.keys(m.trace.extracted_facts || {}).length > 0 && (
                    <div className="decision-row">
                      Extracted Facts: {JSON.stringify(m.trace.extracted_facts)}
                    </div>
                  )}
                  {m.trace.parallel_decisions.map((d) => (
                    <div key={d.id} className="decision-row">
                      <div>
                        <strong>
                          [{d.decision_type.toUpperCase()} · {d.role}]{" "}
                        </strong>
                        <span>
                          Result: {String(d.value)} ({Math.round((d.confidence || 0) * 100)}% confidence)
                        </span>
                      </div>
                      <div className="muted">{d.prompt}</div>
                      {d.evidence && <div className="muted">Evidence: {d.evidence}</div>}
                    </div>
                  ))}
                  {m.trace.combined_result.verdict && (
                    <div className="decision-row">
                      Application Logic Combiner Verdict: {m.trace.combined_result.verdict}
                    </div>
                  )}
                </div>
              </details>
            )}
          </div>
        ))}
        <div ref={endRef} />
      </main>

      <section className="suggestions-row" aria-label="Example questions">
        {sampleQuestions.map(([label, prompt]) => (
          <button
            key={label}
            type="button"
            className="chip-btn"
            onClick={() => {
              setQuestion(prompt);
              inputRef.current?.focus();
            }}
          >
            {label}
          </button>
        ))}
      </section>

      <form onSubmit={handleFormSubmit} className="chat-input-bar">
        <label htmlFor="question-input" className="visually-hidden">
          Ask a question
        </label>
        <textarea
          ref={inputRef}
          id="question-input"
          name="question"
          rows={1}
          placeholder="Ask a natural-language question about policies, rules, or eligibility…"
          enterKeyHint="send"
          required
          disabled={statusBad}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
        />
        <button type="submit" className="btn btn-primary" disabled={sending || statusBad}>
          {sending ? "…" : "Ask"}
        </button>
      </form>
    </div>
  );
}
