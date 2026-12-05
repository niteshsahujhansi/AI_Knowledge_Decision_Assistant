import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Knowledge & Decision Assistant",
  description:
    "Multi-tenant AI Knowledge & Decision Assistant powered by FastAPI, SQLAlchemy, Qdrant, LLMs, and System 1 decision models.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
