import { NextRequest, NextResponse } from "next/server";

const BACKEND_URL = (process.env.BACKEND_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

/**
 * Same-origin Next.js catch-all API proxy forwarding `/api/*` requests to FastAPI.
 * Keeping traffic same-origin lets HttpOnly `org_session` cookies work cleanly without CORS issues,
 * while forwarding `X-Forwarded-Host` / `X-Forwarded-Proto` preserves hosted URLs for embed snippets.
 */
async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const targetUrl = `${BACKEND_URL}/api/${path.join("/")}${request.nextUrl.search}`;

  const headers = new Headers();
  const forwardHeaders = ["authorization", "content-type", "cookie", "accept", "x-request-id", "origin"];
  for (const key of forwardHeaders) {
    const val = request.headers.get(key);
    if (val) headers.set(key, val);
  }
  const forwardedHost = request.headers.get("x-forwarded-host") || request.headers.get("host") || request.nextUrl.host;
  const forwardedProto = request.headers.get("x-forwarded-proto") || request.nextUrl.protocol.replace(":", "");
  if (forwardedHost) headers.set("x-forwarded-host", forwardedHost);
  if (forwardedProto) headers.set("x-forwarded-proto", forwardedProto);

  const init: RequestInit = {
    method: request.method,
    headers,
    redirect: "manual",
  };

  if (request.method !== "GET" && request.method !== "HEAD") {
    init.body = await request.arrayBuffer();
  }

  let backendResp: Response;
  try {
    backendResp = await fetch(targetUrl, init);
  } catch (err) {
    console.error(`[api-proxy] Upstream error for ${request.method} ${targetUrl}:`, err);
    return NextResponse.json(
      { detail: "Backend API is unreachable. Ensure FastAPI is running on :8000." },
      { status: 502 }
    );
  }

  const respHeaders = new Headers();
  for (const hdr of ["content-type", "x-request-id", "x-process-time-ms"]) {
    const val = backendResp.headers.get(hdr);
    if (val) respHeaders.set(hdr, val);
  }
  const getSetCookie = (backendResp.headers as Headers & { getSetCookie?: () => string[] }).getSetCookie;
  if (typeof getSetCookie === "function") {
    for (const cookie of getSetCookie.call(backendResp.headers)) {
      respHeaders.append("set-cookie", cookie);
    }
  } else {
    const setCookie = backendResp.headers.get("set-cookie");
    if (setCookie) respHeaders.set("set-cookie", setCookie);
  }

  const body = await backendResp.arrayBuffer();
  return new NextResponse(body, {
    status: backendResp.status,
    headers: respHeaders,
  });
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const PATCH = proxy;
export const DELETE = proxy;
export const OPTIONS = proxy;
