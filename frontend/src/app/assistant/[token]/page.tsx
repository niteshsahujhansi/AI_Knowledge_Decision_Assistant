"use client";

import { Suspense } from "react";
import { useParams, useSearchParams } from "next/navigation";
import { VisitorChat } from "@/components/VisitorChat";

function AssistantPageInner() {
  const params = useParams<{ token: string }>();
  const searchParams = useSearchParams();
  const token = typeof params?.token === "string" ? params.token : "";
  const isEmbed = searchParams?.get("embed") === "1";

  return <VisitorChat token={token} isEmbed={isEmbed} />;
}

export default function AssistantPage() {
  return (
    <Suspense fallback={<div className="container">Loading assistant…</div>}>
      <AssistantPageInner />
    </Suspense>
  );
}
