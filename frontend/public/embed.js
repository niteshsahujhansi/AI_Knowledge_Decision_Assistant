/* Embeddable Floating AI Assistant Widget Script (Next.js Host)
 * Injects a fixed bottom-right launcher button + isolated iframe pointing to `/assistant/<token>?embed=1`
 * so third-party pages embed an organization's assistant without exposing admin credentials or PDFs.
 */
(() => {
  const scriptEl = document.currentScript;
  if (!scriptEl) return;

  const token = scriptEl.getAttribute("data-assistant-token") || "";
  const baseUrl = (scriptEl.getAttribute("data-base-url") || window.location.origin).replace(/\/$/, "");
  if (!token) {
    console.warn("[AI Assistant Widget] Missing data-assistant-token attribute.");
    return;
  }

  const hostId = "akda-embed-widget-root";
  const existing = document.getElementById(hostId);
  if (existing) existing.remove();

  const root = document.createElement("div");
  root.id = hostId;
  root.style.position = "fixed";
  root.style.right = "20px";
  root.style.bottom = "20px";
  root.style.zIndex = "99999";
  root.style.fontFamily = "system-ui, -apple-system, sans-serif";

  const panel = document.createElement("div");
  panel.style.display = "none";
  panel.style.width = "min(400px, calc(100vw - 32px))";
  panel.style.height = "min(580px, calc(100vh - 100px))";
  panel.style.marginBottom = "12px";
  panel.style.borderRadius = "14px";
  panel.style.overflow = "hidden";
  panel.style.boxShadow = "0 16px 40px rgba(15, 23, 42, 0.22)";
  panel.style.border = "1px solid #cbd5e1";
  panel.style.background = "#ffffff";

  const iframe = document.createElement("iframe");
  iframe.src = `${baseUrl}/assistant/${encodeURIComponent(token)}?embed=1`;
  iframe.title = "Embedded AI Knowledge & Decision Assistant";
  iframe.style.width = "100%";
  iframe.style.height = "100%";
  iframe.style.border = "0";
  iframe.loading = "lazy";
  panel.appendChild(iframe);

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.textContent = "Ask Assistant";
  toggleBtn.setAttribute("aria-expanded", "false");
  toggleBtn.style.padding = "12px 18px";
  toggleBtn.style.borderRadius = "999px";
  toggleBtn.style.border = "none";
  toggleBtn.style.background = "#2563eb";
  toggleBtn.style.color = "#ffffff";
  toggleBtn.style.fontWeight = "700";
  toggleBtn.style.fontSize = "14px";
  toggleBtn.style.cursor = "pointer";
  toggleBtn.style.boxShadow = "0 8px 20px rgba(37, 99, 235, 0.35)";
  toggleBtn.style.display = "block";
  toggleBtn.style.marginLeft = "auto";

  toggleBtn.addEventListener("click", () => {
    const isOpen = panel.style.display === "block";
    panel.style.display = isOpen ? "none" : "block";
    toggleBtn.setAttribute("aria-expanded", isOpen ? "false" : "true");
    toggleBtn.textContent = isOpen ? "Ask Assistant" : "Close Assistant";
  });

  root.appendChild(panel);
  root.appendChild(toggleBtn);
  document.body.appendChild(root);
})();
