"use client";

import { FormEvent, useState } from "react";
import { apiFetch, Organization, setSessionToken } from "@/lib/api";

interface AuthViewProps {
  onAuthenticated: (org: Organization) => void;
  onAnnounce: (msg: string) => void;
}

export function AuthView({ onAuthenticated, onAnnounce }: AuthViewProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [loginEmail, setLoginEmail] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [showLoginPw, setShowLoginPw] = useState(false);

  const [orgName, setOrgName] = useState("");
  const [regEmail, setRegEmail] = useState("");
  const [regPassword, setRegPassword] = useState("");
  const [showRegPw, setShowRegPw] = useState(false);

  async function handleLogin(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError("");
    const form = e.currentTarget;
    if (!form.checkValidity()) {
      form.reportValidity();
      return;
    }
    setSubmitting(true);
    try {
      const res = await apiFetch<{ access_token: string; organization: Organization }>("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: loginEmail.trim(), password: loginPassword }),
      });
      setSessionToken(res.access_token);
      onAuthenticated(res.organization);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Sign-in failed.";
      setError(msg);
      onAnnounce(msg);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleRegister(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError("");
    const form = e.currentTarget;
    if (!form.checkValidity()) {
      form.reportValidity();
      return;
    }
    setSubmitting(true);
    try {
      const res = await apiFetch<{ access_token: string; organization: Organization }>("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          organization_name: orgName.trim(),
          email: regEmail.trim(),
          password: regPassword,
        }),
      });
      setSessionToken(res.access_token);
      onAuthenticated(res.organization);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Registration failed.";
      setError(msg);
      onAnnounce(msg);
    } finally {
      setSubmitting(false);
    }
  }

  function fillDemo(email: string, pw: string) {
    setMode("login");
    setError("");
    setLoginEmail(email);
    setLoginPassword(pw);
    onAnnounce(`Filled demo credentials for ${email}`);
  }

  return (
    <section aria-labelledby="auth-heading" className="stack-lg">
      <div>
        <h1 id="auth-heading">Multi-Tenant AI Knowledge &amp; Decision Assistant</h1>
        <p className="muted">
          Upload internal PDFs into Qdrant &amp; SQLAlchemy, generate an isolated assistant URL, and combine
          LLM decomposition with parallel System 1 decision models.
        </p>
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      <div className="card">
        <div className="tab-bar" role="tablist" aria-label="Authentication mode">
          <button
            id="tab-login"
            type="button"
            role="tab"
            aria-selected={mode === "login"}
            className="tab-btn"
            onClick={() => {
              setMode("login");
              setError("");
            }}
          >
            Organization Sign In
          </button>
          <button
            id="tab-register"
            type="button"
            role="tab"
            aria-selected={mode === "register"}
            className="tab-btn"
            onClick={() => {
              setMode("register");
              setError("");
            }}
          >
            Create Organization Account
          </button>
        </div>

        <div className="grid-2">
          <div>
            {mode === "login" ? (
              <form onSubmit={handleLogin} noValidate>
                <div className="form-group">
                  <label htmlFor="login-email">
                    Organization Email <span aria-hidden="true">*</span>
                  </label>
                  <span id="login-email-hint" className="hint">
                    Format: admin@organization.com
                  </span>
                  <input
                    type="email"
                    id="login-email"
                    name="email"
                    required
                    autoComplete="username"
                    autoCorrect="off"
                    autoCapitalize="none"
                    spellCheck={false}
                    aria-describedby="login-email-hint"
                    value={loginEmail}
                    onChange={(e) => setLoginEmail(e.target.value)}
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="login-password">
                    Password <span aria-hidden="true">*</span>
                  </label>
                  <div className="password-wrap">
                    <input
                      type={showLoginPw ? "text" : "password"}
                      id="login-password"
                      name="password"
                      required
                      autoComplete="current-password"
                      value={loginPassword}
                      onChange={(e) => setLoginPassword(e.target.value)}
                    />
                    <button
                      type="button"
                      className="password-toggle"
                      aria-pressed={showLoginPw}
                      aria-label={showLoginPw ? "Hide password" : "Show password"}
                      onClick={() => setShowLoginPw((v) => !v)}
                    >
                      {showLoginPw ? "Hide" : "Show"}
                    </button>
                  </div>
                </div>

                <button type="submit" className="btn btn-primary" disabled={submitting}>
                  {submitting ? "Signing in…" : "Sign In to Dashboard"}
                </button>
              </form>
            ) : (
              <form onSubmit={handleRegister} noValidate>
                <div className="form-group">
                  <label htmlFor="reg-org-name">
                    Organization Name <span aria-hidden="true">*</span>
                  </label>
                  <input
                    type="text"
                    id="reg-org-name"
                    name="organization_name"
                    required
                    minLength={2}
                    autoComplete="organization"
                    value={orgName}
                    onChange={(e) => setOrgName(e.target.value)}
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="reg-email">
                    Admin Email <span aria-hidden="true">*</span>
                  </label>
                  <span id="reg-email-hint" className="hint">
                    Format: you@organization.com
                  </span>
                  <input
                    type="email"
                    id="reg-email"
                    name="email"
                    required
                    autoComplete="username"
                    autoCorrect="off"
                    autoCapitalize="none"
                    spellCheck={false}
                    aria-describedby="reg-email-hint"
                    value={regEmail}
                    onChange={(e) => setRegEmail(e.target.value)}
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="reg-password">
                    Password <span aria-hidden="true">*</span>
                  </label>
                  <span id="reg-pw-hint" className="hint">
                    Minimum 8 characters.
                  </span>
                  <div className="password-wrap">
                    <input
                      type={showRegPw ? "text" : "password"}
                      id="reg-password"
                      name="password"
                      required
                      minLength={8}
                      autoComplete="new-password"
                      aria-describedby="reg-pw-hint"
                      value={regPassword}
                      onChange={(e) => setRegPassword(e.target.value)}
                    />
                    <button
                      type="button"
                      className="password-toggle"
                      aria-pressed={showRegPw}
                      aria-label={showRegPw ? "Hide password" : "Show password"}
                      onClick={() => setShowRegPw((v) => !v)}
                    >
                      {showRegPw ? "Hide" : "Show"}
                    </button>
                  </div>
                </div>

                <button type="submit" className="btn btn-primary" disabled={submitting}>
                  {submitting ? "Creating Account…" : "Create Organization Account"}
                </button>
              </form>
            )}
          </div>

          <aside className="card" style={{ background: "var(--surface-subtle)" }} aria-label="Seeded demo organizations">
            <h2>Pre-Seeded Multi-Tenant Demo Accounts</h2>
            <p className="muted" style={{ fontSize: "0.9rem" }}>
              Test strict tenant isolation right away with two pre-loaded organizations and real multi-page PDFs:
            </p>
            <div className="stack-lg" style={{ gap: "0.75rem" }}>
              <div className="card" style={{ padding: "0.9rem" }}>
                <h3>Organization A: Horizon University Financial Aid</h3>
                <p className="muted" style={{ fontSize: "0.84rem", margin: "0.2rem 0 0.6rem" }}>
                  PDFs: <code>Scholarship_Rules.pdf</code>, <code>Campus_Housing_Policy.pdf</code>,{" "}
                  <code>Academic_Appeals_Guide.pdf</code>
                </p>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => fillDemo("admin@horizon.edu", "HorizonDemo123!")}
                >
                  Fill Horizon University Sign-In
                </button>
              </div>

              <div className="card" style={{ padding: "0.9rem" }}>
                <h3>Organization B: NovaCloud Systems HR</h3>
                <p className="muted" style={{ fontSize: "0.84rem", margin: "0.2rem 0 0.6rem" }}>
                  PDFs: <code>Employee_Leave_Policy.pdf</code>, <code>Expense_Reimbursement_Rules.pdf</code>,{" "}
                  <code>Remote_Work_Guidelines.pdf</code>
                </p>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => fillDemo("hr@novacloud.io", "NovaCloudDemo123!")}
                >
                  Fill NovaCloud HR Sign-In
                </button>
              </div>
            </div>
          </aside>
        </div>
      </div>
    </section>
  );
}
