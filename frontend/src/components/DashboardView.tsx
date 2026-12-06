"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  apiFetch,
  AssistantBundle,
  DocumentItem,
  KnowledgeLimits,
  Organization,
  UsageLogItem,
  UsageSummary,
} from "@/lib/api";
import { ConfirmDialog } from "@/components/ConfirmDialog";

interface DashboardViewProps {
  org: Organization;
  onAnnounce: (msg: string) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Authenticated organization admin workspace for PDF uploads/replacement,
 * shareable assistant URLs/embeds, and tenant-scoped usage metrics.
 */
export function DashboardView({ org, onAnnounce }: DashboardViewProps) {
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [limits, setLimits] = useState<KnowledgeLimits>({
    current_docs: 0,
    max_docs_per_org: 10,
    max_pages_per_pdf: 20,
    max_pdf_size_mb: 10,
  });
  const [assistant, setAssistant] = useState<AssistantBundle | null>(null);
  const [summary, setSummary] = useState<UsageSummary>({
    questions_asked: 0,
    questions_answered: 0,
    unable_to_answer: 0,
    errors: 0,
    avg_latency_ms: 0,
  });
  const [recentLogs, setRecentLogs] = useState<UsageLogItem[]>([]);

  const [alert, setAlert] = useState<{ kind: "error" | "success" | "info"; text: string } | null>(null);
  const [uploading, setUploading] = useState(false);
  const [copiedKey, setCopiedKey] = useState("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const replaceInputRef = useRef<HTMLInputElement | null>(null);
  const replaceDialogRef = useRef<HTMLDialogElement | null>(null);

  const [deleteTarget, setDeleteTarget] = useState<DocumentItem | null>(null);
  const [regenOpen, setRegenOpen] = useState(false);
  const [replaceTarget, setReplaceTarget] = useState<DocumentItem | null>(null);

  const loadAll = useCallback(async () => {
    const [docRes, astRes, usageRes] = await Promise.all([
      apiFetch<{ documents: DocumentItem[]; limits: KnowledgeLimits }>("/api/documents"),
      apiFetch<AssistantBundle>("/api/assistant"),
      apiFetch<{ summary: UsageSummary; recent_questions: UsageLogItem[] }>("/api/usage"),
    ]);
    setDocs(docRes.documents);
    setLimits(docRes.limits);
    setAssistant(astRes);
    setSummary(usageRes.summary);
    setRecentLogs(usageRes.recent_questions);
  }, []);

  useEffect(() => {
    loadAll().catch((err) => {
      setAlert({ kind: "error", text: err instanceof Error ? err.message : "Failed to load dashboard." });
    });
  }, [loadAll]);

  async function handleUpload(e: FormEvent) {
    e.preventDefault();
    setAlert(null);
    const file = fileInputRef.current?.files?.[0];
    if (!file) {
      setAlert({ kind: "error", text: "Please select a PDF file first." });
      return;
    }

    const formData = new FormData();
    formData.append("file", file);
    setUploading(true);
    try {
      const res = await apiFetch<{ message: string }>("/api/documents", {
        method: "POST",
        body: formData,
      });
      if (fileInputRef.current) fileInputRef.current.value = "";
      setAlert({ kind: "success", text: res.message });
      onAnnounce(res.message);
      await loadAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Upload failed.";
      setAlert({ kind: "error", text: msg });
      onAnnounce(msg);
    } finally {
      setUploading(false);
    }
  }

  const handleConfirmDelete = useCallback(async () => {
    const target = deleteTarget;
    setDeleteTarget(null);
    if (!target) return;
    try {
      const res = await apiFetch<{ message: string }>(`/api/documents/${target.id}`, { method: "DELETE" });
      setAlert({ kind: "success", text: res.message });
      onAnnounce(res.message);
      await loadAll();
    } catch (err) {
      setAlert({ kind: "error", text: err instanceof Error ? err.message : "Delete failed." });
    }
  }, [deleteTarget, loadAll, onAnnounce]);

  const handleConfirmRegen = useCallback(async () => {
    setRegenOpen(false);
    try {
      const res = await apiFetch<AssistantBundle>("/api/assistant/regenerate", { method: "POST" });
      setAssistant(res);
      const msg = res.message || "Assistant token regenerated.";
      setAlert({ kind: "success", text: msg });
      onAnnounce(msg);
    } catch (err) {
      setAlert({ kind: "error", text: err instanceof Error ? err.message : "Token regeneration failed." });
    }
  }, [onAnnounce]);

  async function handleReplaceSubmit(e: FormEvent) {
    e.preventDefault();
    if (!replaceTarget) return;
    const file = replaceInputRef.current?.files?.[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);
    formData.append("replace_doc_id", String(replaceTarget.id));

    setUploading(true);
    try {
      const res = await apiFetch<{ message: string }>("/api/documents", {
        method: "POST",
        body: formData,
      });
      replaceDialogRef.current?.close();
      setReplaceTarget(null);
      setAlert({ kind: "success", text: `Document replaced: ${res.message}` });
      await loadAll();
    } catch (err) {
      replaceDialogRef.current?.close();
      setReplaceTarget(null);
      setAlert({ kind: "error", text: err instanceof Error ? err.message : "Replace failed." });
    } finally {
      setUploading(false);
    }
  }

  async function copySnippet(key: string, value: string, label: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      onAnnounce(`${label} copied to clipboard.`);
      setTimeout(() => setCopiedKey(""), 1600);
    } catch {
      setAlert({ kind: "info", text: `Please copy ${label} manually.` });
    }
  }

  return (
    <section aria-labelledby="dash-heading" className="stack-lg">
      <div
        className="card"
        style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "1rem" }}
      >
        <div>
          <span className="badge badge-success">Isolated Tenant Workspace</span>
          <h1 id="dash-heading" style={{ marginTop: "0.35rem", marginBottom: "0.2rem" }}>
            Organization Dashboard
          </h1>
          <p className="muted" style={{ margin: 0 }}>
            {org.name} ({org.email}) · Tenant ID #{org.id}
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
          {assistant && (
            <Link href={`/assistant/${assistant.token}`} target="_blank" className="btn btn-primary">
              Open Visitor Assistant
            </Link>
          )}
          <button
            type="button"
            className="btn"
            onClick={() => {
              loadAll();
              onAnnounce("Dashboard refreshed.");
            }}
          >
            Refresh
          </button>
        </div>
      </div>

      {alert && (
        <div className={`alert alert-${alert.kind}`} role="status">
          {alert.text}
        </div>
      )}

      <section aria-labelledby="usage-heading">
        <h2 id="usage-heading">Usage &amp; Grounding Metrics</h2>
        <div className="grid-4">
          <div className="metric-card">
            <div className="metric-label">Questions Asked</div>
            <div className="metric-value">{summary.questions_asked}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Answered (Grounded)</div>
            <div className="metric-value" style={{ color: "var(--success)" }}>
              {summary.questions_answered}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Unable to Answer / Review</div>
            <div className="metric-value" style={{ color: "var(--warning)" }}>
              {summary.unable_to_answer}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Avg Pipeline Latency</div>
            <div className="metric-value">{summary.avg_latency_ms} ms</div>
          </div>
        </div>
      </section>

      <div className="grid-2">
        <section className="card" aria-labelledby="kb-heading">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}>
            <h2 id="kb-heading" style={{ margin: 0 }}>
              Knowledge Base (PDFs)
            </h2>
            <span
              className={`badge ${
                limits.current_docs >= limits.max_docs_per_org ? "badge-warning" : "badge-primary"
              }`}
            >
              {limits.current_docs} / {limits.max_docs_per_org} PDFs
            </span>
          </div>
          <p className="muted" style={{ fontSize: "0.86rem", marginTop: "0.4rem" }}>
            Mandatory limits: Max <strong>{limits.max_docs_per_org} PDFs</strong> per org · Max{" "}
            <strong>{limits.max_pages_per_pdf} pages</strong> per PDF · Max{" "}
            <strong>{limits.max_pdf_size_mb} MB</strong> per PDF. Indexed in SQLAlchemy + Qdrant.
          </p>

          <form onSubmit={handleUpload} className="dropzone" style={{ marginBottom: "1rem" }}>
            <label htmlFor="pdf-file-input" style={{ display: "block", marginBottom: "0.45rem" }}>
              Select a PDF document to upload and index
            </label>
            <input ref={fileInputRef} type="file" id="pdf-file-input" name="file" accept=".pdf,application/pdf" required />
            <div style={{ marginTop: "0.75rem" }}>
              <button type="submit" className="btn btn-primary btn-sm" disabled={uploading}>
                {uploading ? "Validating & Indexing…" : "Upload & Index PDF"}
              </button>
            </div>
          </form>

          <div className="table-wrap">
            <table>
              <caption>Uploaded documents in this organization&apos;s isolated knowledge base</caption>
              <thead>
                <tr>
                  <th scope="col">Document</th>
                  <th scope="col">Pages</th>
                  <th scope="col">Size</th>
                  <th scope="col">Chunks</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {docs.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="muted">
                      No PDF documents uploaded yet.
                    </td>
                  </tr>
                ) : (
                  docs.map((doc) => (
                    <tr key={doc.id}>
                      <td>
                        <strong>{doc.filename}</strong>
                      </td>
                      <td>{doc.page_count} pg</td>
                      <td>{formatBytes(doc.file_size_bytes)}</td>
                      <td>{doc.chunk_count}</td>
                      <td style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => {
                            setReplaceTarget(doc);
                            if (replaceInputRef.current) replaceInputRef.current.value = "";
                            replaceDialogRef.current?.showModal();
                          }}
                        >
                          Replace
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm"
                          style={{ color: "var(--danger)" }}
                          onClick={() => setDeleteTarget(doc)}
                        >
                          Delete
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card" aria-labelledby="assistant-heading">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}>
            <h2 id="assistant-heading" style={{ margin: 0 }}>
              Organization Assistant &amp; Embeds
            </h2>
            <span className="badge badge-success">Public Visitor Access</span>
          </div>
          <p className="muted" style={{ fontSize: "0.86rem", marginTop: "0.4rem" }}>
            Opaque server-validated token. Visitors can ask questions without logging in, and this token cannot access
            administrative endpoints.
          </p>

          {assistant && (
            <>
              <div className="form-group">
                <label htmlFor="assistant-url-input">Shareable Assistant URL</label>
                <div style={{ display: "flex", gap: "0.5rem" }}>
                  <input type="url" id="assistant-url-input" readOnly value={assistant.assistant_url} />
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => copySnippet("url", assistant.assistant_url, "Assistant URL")}
                  >
                    {copiedKey === "url" ? "Copied!" : "Copy URL"}
                  </button>
                </div>
              </div>

              <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "1rem" }}>
                <button type="button" className="btn btn-sm" onClick={() => setRegenOpen(true)}>
                  Regenerate Token
                </button>
                <Link
                  href={`/external-demo?token=${encodeURIComponent(assistant.token)}`}
                  target="_blank"
                  className="btn btn-sm"
                >
                  Test in External Webpage
                </Link>
              </div>

              <div style={{ marginBottom: "0.9rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <h3 style={{ margin: 0 }}>Option 1: Iframe Embed Code</h3>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => copySnippet("iframe", assistant.iframe_embed_code, "Iframe embed code")}
                  >
                    {copiedKey === "iframe" ? "Copied!" : "Copy Iframe"}
                  </button>
                </div>
                <pre className="code-box" role="region" aria-label="Iframe embed code" tabIndex={0}>
                  <code>{assistant.iframe_embed_code}</code>
                </pre>
              </div>

              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <h3 style={{ margin: 0 }}>Option 2: Floating JS Widget Embed</h3>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => copySnippet("script", assistant.script_embed_code, "Script embed code")}
                  >
                    {copiedKey === "script" ? "Copied!" : "Copy Script"}
                  </button>
                </div>
                <pre className="code-box" role="region" aria-label="JavaScript widget embed code" tabIndex={0}>
                  <code>{assistant.script_embed_code}</code>
                </pre>
              </div>
            </>
          )}
        </section>
      </div>

      <section className="card" aria-labelledby="logs-heading">
        <h2 id="logs-heading">Recent Visitor Questions &amp; Decision Audit</h2>
        <div className="table-wrap">
          <table>
            <caption>Latest 20 queries processed by this organization&apos;s assistant</caption>
            <thead>
              <tr>
                <th scope="col">Question</th>
                <th scope="col">Type</th>
                <th scope="col">Status</th>
                <th scope="col">Citations</th>
                <th scope="col">Latency</th>
              </tr>
            </thead>
            <tbody>
              {recentLogs.length === 0 ? (
                <tr>
                  <td colSpan={5} className="muted">
                    No visitor questions have been asked yet.
                  </td>
                </tr>
              ) : (
                recentLogs.map((log) => (
                  <tr key={log.id}>
                    <td>{log.question}</td>
                    <td>
                      <span className="badge badge-neutral">{log.question_type}</span>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          log.status === "answered"
                            ? "badge-success"
                            : log.status === "conversational"
                            ? "badge-neutral"
                            : log.status === "unable_to_answer"
                            ? "badge-warning"
                            : "badge-danger"
                        }`}
                      >
                        {log.status === "unable_to_answer" ? "human review" : log.status}
                      </span>
                    </td>
                    <td>{log.citations.join(", ") || "—"}</td>
                    <td>{log.latency_ms} ms</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      <ConfirmDialog
        open={deleteTarget !== null}
        title="Delete document?"
        description={
          deleteTarget
            ? `This will permanently remove "${deleteTarget.filename}" (${deleteTarget.page_count} pages, ${deleteTarget.chunk_count} chunks) from SQLAlchemy and Qdrant.`
            : ""
        }
        confirmLabel="Delete PDF"
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />

      <ConfirmDialog
        open={regenOpen}
        title="Regenerate assistant token?"
        description="Generating a new token immediately invalidates the current Assistant URL and all existing website embeds."
        confirmLabel="Regenerate Token"
        onConfirm={handleConfirmRegen}
        onCancel={() => setRegenOpen(false)}
      />

      <dialog ref={replaceDialogRef} {...({ closedby: "any" } as Record<string, string>)} aria-labelledby="replace-title">
        <h1 id="replace-title">Replace PDF Document</h1>
        <p className="muted">
          {replaceTarget
            ? `Upload a new PDF to replace "${replaceTarget.filename}". Vectors in Qdrant will be re-indexed.`
            : ""}
        </p>
        <form onSubmit={handleReplaceSubmit}>
          <div className="form-group">
            <label htmlFor="replace-file-input">Choose replacement PDF</label>
            <input ref={replaceInputRef} type="file" id="replace-file-input" accept=".pdf,application/pdf" required />
          </div>
          <div className="dialog-actions">
            <button
              type="button"
              className="btn"
              onClick={() => {
                replaceDialogRef.current?.close();
                setReplaceTarget(null);
              }}
            >
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={uploading}>
              {uploading ? "Replacing…" : "Replace & Re-index"}
            </button>
          </div>
        </form>
      </dialog>
    </section>
  );
}
