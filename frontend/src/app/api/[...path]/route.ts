import { NextRequest, NextResponse } from "next/server";

const BACKEND_URL = (process.env.BACKEND_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const targetUrl = `${BACKEND_URL}/api/${path.join("/")}${request.nextUrl.search}`;

  const headers = new Headers();
  const forwardHeaders = ["authorization", "content-type", "cookie", "accept"];
  for (const key of forwardHeaders) {
    const val = request.headers.get(key);
    if (val) headers.set(key, val);
  }

  const init: RequestInit = {
    method: request.method,
    headers,
    redirect: "manual",
  };

  if (request.method !== "GET" && request.method !== "HEAD") {
    init.body = await request.arrayBuffer();
  }

  const backendResp = await fetch(targetUrl, init);
  const respHeaders = new Headers();
  const contentType = backendResp.headers.get("content-type");
  if (contentType) respHeaders.set("content-type", contentType);
  const setCookie = backendResp.headers.get("set-cookie");
  if (setCookie) respHeaders.set("set-cookie", setCookie);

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
