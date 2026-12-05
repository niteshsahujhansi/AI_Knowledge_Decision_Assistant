"use client";

import { FormEvent, Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";

function ExternalDemoInner() {
  const searchParams = useSearchParams();
  const initialToken = searchParams?.get("token") || "";
  const [tokenInput, setTokenInput] = useState(initialToken);
  const [activeToken, setActiveToken] = useState(initialToken);

  useEffect(() => {
    if (!activeToken) return;
    const prev = document.getElementById("dynamic-embed-script");
    if (prev) prev.remove();
    const existingRoot = document.getElementById("akda-embed-widget-root");
    if (existingRoot) existingRoot.remove();

    const s = document.createElement("script");
    s.id = "dynamic-embed-script";
    s.src = "/embed.js";
    s.setAttribute("data-assistant-token", activeToken);
    s.setAttribute("data-base-url", window.location.origin);
    document.body.appendChild(s);

    return () => {
      document.getElementById("dynamic-embed-script")?.remove();
      document.getElementById("akda-embed-widget-root")?.remove();
    };
  }, [activeToken]);

  function handleLoad(e: FormEvent) {
    e.preventDefault();
    setActiveToken(tokenInput.trim());
  }

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <Link href="/external-demo" className="brand">
            <span className="brand-mark" aria-hidden="true">
              EX
            </span>
            <span>External Host Website (Demo)</span>
          </Link>
          <div className="topbar-actions">
            <Link href="/" className="btn btn-sm">
              Back to Organization Dashboard
            </Link>
          </div>
        </div>
      </header>

      <main className="container stack-lg">
        <div className="card">
          <h1>Simulated Third-Party Website</h1>
          <p className="muted">
            This page simulates an external organization portal embedding a tenant&apos;s AI Knowledge &amp; Decision
            Assistant using either an <code>&lt;iframe&gt;</code> or the floating <code>&lt;script&gt;</code> widget.
          </p>

          <form
            onSubmit={handleLoad}
            style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "flex-end" }}
          >
            <div className="form-group" style={{ flex: 1, minWidth: "260px", margin: 0 }}>
              <label htmlFor="token-input">Assistant Token (from Organization Dashboard)</label>
              <input
                type="text"
                id="token-input"
                placeholder="ast_..."
                required
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
              />
            </div>
            <button type="submit" className="btn btn-primary">
              Load Embedded Assistant
            </button>
          </form>
        </div>

        <div className="grid-2">
          <section className="card">
            <h2>Host Page Content</h2>
            <p className="muted">
              Visitors browsing this external page do not need an organization login. Questions are routed via{" "}
              <code>POST /api/ask</code> with the opaque assistant token, which resolves only that tenant&apos;s
              isolated Qdrant &amp; SQLAlchemy knowledge base.
            </p>
            <ul>
              <li>Private PDFs stay protected on the server (never exposed publicly).</li>
              <li>Assistant token cannot access administrative dashboard endpoints.</li>
              <li>Both inline iframe and floating JS widget (bottom-right) become active once loaded.</li>
            </ul>
          </section>

          <section className="card">
            <h2>Inline Iframe Embed Preview</h2>
            {activeToken ? (
              <iframe
                src={`/assistant/${encodeURIComponent(activeToken)}?embed=1`}
                title="Embedded Organization Assistant"
                width="100%"
                height="560"
                style={{ border: "1px solid #d0d7de", borderRadius: "12px" }}
              />
            ) : (
              <div
                className="muted"
                style={{
                  minHeight: "540px",
                  display: "grid",
                  placeItems: "center",
                  background: "var(--surface-subtle)",
                  borderRadius: "8px",
                  border: "1px dashed var(--border-strong)",
                  padding: "1rem",
                  textAlign: "center",
                }}
              >
                Paste an assistant token above and click &quot;Load Embedded Assistant&quot; to preview.
              </div>
            )}
          </section>
        </div>
      </main>
    </>
  );
}

export default function ExternalDemoPage() {
  return (
    <Suspense fallback={<div className="container">Loading embed demo…</div>}>
      <ExternalDemoInner />
    </Suspense>
  );
}
