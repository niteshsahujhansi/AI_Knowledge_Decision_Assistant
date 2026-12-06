"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { apiFetch, clearLegacySessionToken, HealthInfo, Organization } from "@/lib/api";
import { AuthView } from "@/components/AuthView";
import { DashboardView } from "@/components/DashboardView";

export default function HomePage() {
  const [org, setOrg] = useState<Organization | null>(null);
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [healthText, setHealthText] = useState("Checking engines…");
  const [announcement, setAnnouncement] = useState("");

  const announce = useCallback((msg: string) => {
    setAnnouncement("");
    setTimeout(() => setAnnouncement(msg), 40);
  }, []);

  useEffect(() => {
    apiFetch<HealthInfo>("/api/health")
      .then((h) => {
        setHealthText(`LLM: ${h.llm_provider} · System 1: ${h.system1_provider} · Qdrant + SQLAlchemy`);
      })
      .catch(() => {
        setHealthText("Backend API offline (start FastAPI on :8000)");
      });

    apiFetch<{ organization: Organization }>("/api/auth/me")
      .then((res) => setOrg(res.organization))
      .catch(() => {
        clearLegacySessionToken();
        setOrg(null);
      })
      .finally(() => setCheckingAuth(false));
  }, []);

  async function handleLogout() {
    try {
      await apiFetch("/api/auth/logout", { method: "POST" });
    } catch {
      // Ignore logout network error
    }
    clearLegacySessionToken();
    setOrg(null);
    announce("Signed out.");
  }

  return (
    <>
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header className="topbar">
        <div className="topbar-inner">
          <Link href="/" className="brand">
            <span className="brand-mark" aria-hidden="true">
              AI
            </span>
            <span>Knowledge &amp; Decision Assistant</span>
          </Link>
          <div className="topbar-actions">
            <span className="badge badge-primary">{healthText}</span>
            <Link href="/external-demo" className="btn btn-sm">
              External Embed Demo
            </Link>
            {org && (
              <button type="button" className="btn btn-sm" onClick={handleLogout}>
                Sign Out
              </button>
            )}
          </div>
        </div>
      </header>

      <main id="main-content" className="container" tabIndex={-1}>
        <div className="visually-hidden" aria-live="polite">
          {announcement}
        </div>

        {checkingAuth ? (
          <div className="card">
            <p className="muted">Loading organization workspace…</p>
          </div>
        ) : org ? (
          <DashboardView org={org} onAnnounce={announce} />
        ) : (
          <AuthView
            onAuthenticated={(authedOrg) => {
              setOrg(authedOrg);
              announce(`Signed in as ${authedOrg.name}`);
            }}
            onAnnounce={announce}
          />
        )}
      </main>
    </>
  );
}
