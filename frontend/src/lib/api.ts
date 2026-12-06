export interface Organization {
  id: number;
  name: string;
  email: string;
  created_at: string;
}

export interface DocumentItem {
  id: number;
  filename: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  status: string;
  created_at: string;
}

export interface KnowledgeLimits {
  current_docs: number;
  max_docs_per_org: number;
  max_pages_per_pdf: number;
  max_pdf_size_mb: number;
}

export interface AssistantBundle {
  token: string;
  assistant_url: string;
  iframe_embed_code: string;
  script_embed_code: string;
  organization_name: string;
  is_active: boolean;
  message?: string;
}

export interface UsageSummary {
  questions_asked: number;
  questions_answered: number;
  conversational?: number;
  unable_to_answer: number;
  errors: number;
  avg_latency_ms: number;
}

export interface UsageLogItem {
  id: number;
  question: string;
  question_type: string;
  status: string;
  citations: string[];
  latency_ms: number;
  created_at: string;
}

export interface CitationItem {
  doc_id: number;
  filename: string;
  page_number: number;
  reference: string;
  relevance_score: number;
  excerpt: string;
}

export interface DecisionOutput {
  id: string;
  decision_type: string;
  role: string;
  prompt: string;
  value: unknown;
  confidence: number;
  evidence?: string;
  citation?: string;
  engine: string;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface AskResponse {
  organization_name: string;
  status: string;
  grounded: boolean;
  answer: string;
  citations: CitationItem[];
  pipeline_trace: {
    organization: string;
    is_follow_up?: boolean;
    standalone_question?: string;
    sub_queries?: string[];
    llm_understanding_provider: string;
    llm_answer_provider: string;
    system1_engine: string;
    question_type: string;
    intent_summary: string;
    extracted_facts: Record<string, unknown>;
    parallel_decisions: DecisionOutput[];
    combined_result: {
      grounded: boolean;
      max_retrieval_score: number;
      evidence_support_score: number;
      conditions_evaluated: number;
      conditions_passed: number;
      uncertain_conditions?: number;
      all_conditions_met: boolean | null;
      verdict: string | null;
      overall_confidence: number;
      parallel_tasks_executed: number;
    };
    retrieved_chunk_count: number;
    latency_ms: number;
  };
}

export interface HealthInfo {
  status: string;
  llm_provider: string;
  system1_provider: string;
  vector_db: string;
  orm: string;
  dependencies: {
    sqlalchemy: string;
    qdrant: string;
  };
  limits: {
    max_docs_per_org: number;
    max_pages_per_pdf: number;
    max_pdf_size_mb: number;
  };
}

const LEGACY_STORAGE_KEY = "akda_org_session";

export function clearLegacySessionToken(): void {
  // Browser auth relies on the HttpOnly org_session cookie; purge any legacy localStorage token.
  if (typeof window !== "undefined") {
    window.localStorage.removeItem(LEGACY_STORAGE_KEY);
  }
}

/**
 * Same-origin typed API wrapper relying on the HttpOnly `org_session` cookie (via `/api/[...path]`).
 */
export async function apiFetch<T>(url: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});

  const resp = await fetch(url, {
    ...options,
    headers,
    credentials: "same-origin",
  });

  let data: Record<string, unknown> = {};
  try {
    data = (await resp.json()) as Record<string, unknown>;
  } catch {
    data = {};
  }

  if (!resp.ok) {
    const detail = typeof data.detail === "string" ? data.detail : `Request failed (${resp.status})`;
    throw new Error(detail);
  }
  return data as T;
}
