"use client";

import { Fragment, ReactNode } from "react";

/**
 * Render inline Markdown (**bold**, *italic*, `code`) as React nodes without innerHTML.
 */
function renderInline(text: string): ReactNode[] {
  const tokens: ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      tokens.push(text.slice(lastIndex, match.index));
    }
    const raw = match[0];
    if (raw.startsWith("**") && raw.endsWith("**")) {
      tokens.push(<strong key={`b_${key++}`}>{raw.slice(2, -2)}</strong>);
    } else if (raw.startsWith("`") && raw.endsWith("`")) {
      tokens.push(<code key={`c_${key++}`}>{raw.slice(1, -1)}</code>);
    } else if (raw.startsWith("*") && raw.endsWith("*")) {
      tokens.push(<em key={`i_${key++}`}>{raw.slice(1, -1)}</em>);
    } else {
      tokens.push(raw);
    }
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    tokens.push(text.slice(lastIndex));
  }
  return tokens;
}

/**
 * Lightweight, XSS-safe Markdown block & inline renderer for assistant chat messages.
 */
export function MarkdownText({ content }: { content: string }) {
  const lines = (content || "").replace(/\r\n?/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  let bKey = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      blocks.push(
        <p key={`h_${bKey++}`} className="msg-md-heading">
          <strong>{renderInline(headingMatch[2])}</strong>
        </p>
      );
      i += 1;
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const items: ReactNode[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(<li key={`ul_li_${i}`}>{renderInline(lines[i].trim().replace(/^[-*]\s+/, ""))}</li>);
        i += 1;
      }
      blocks.push(<ul key={`ul_${bKey++}`}>{items}</ul>);
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items: ReactNode[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(<li key={`ol_li_${i}`}>{renderInline(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>);
        i += 1;
      }
      blocks.push(<ol key={`ol_${bKey++}`}>{items}</ol>);
      continue;
    }

    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^#{1,3}\s+/.test(lines[i].trim()) &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }

    blocks.push(
      <p key={`p_${bKey++}`}>
        {paraLines.map((pl, idx) => (
          <Fragment key={`pl_${idx}`}>
            {idx > 0 && <br />}
            {renderInline(pl)}
          </Fragment>
        ))}
      </p>
    );
  }

  return <div className="msg-md">{blocks}</div>;
}
