'use client';

import { useChat } from "@ai-sdk/react";
import { useState } from "react";

export default function Page() {
  const [input, setInput] = useState("");
  const { messages, setMessages, sendMessage, status, error } = useChat();
  const busy = status === "submitted" || status === "streaming";

  return (
    <main style={{ maxWidth: "42rem", marginInline: "auto", padding: "1.25rem" }}>
      <h1>EXAONE order assistant</h1>
      <p>Try asking for the status of order A-123.</p>

      <ol aria-label="Conversation">
        {messages.map((message) => {
          const text = message.parts
            .flatMap((part) => part.type === "text" ? [part.text] : [])
            .join("\n").trimStart();

          return text && (
            <li key={message.id} style={{ marginBlock: "1rem", overflowWrap: "anywhere" }}>
              <strong>{message.role === "user" ? "You" : "EXAONE"}</strong>
              <p style={{ whiteSpace: "pre-wrap" }}>{text}</p>
            </li>
          );
        })}
      </ol>

      <form
        method="post"
        action="/api/chat"
        onSubmit={(event) => {
          event.preventDefault();
          const text = input.trim();
          if (!text || busy) return;
          if (error) {
            setMessages((history) =>
              history.at(-1)?.role === "assistant" ? history.slice(0, -2) : history.slice(0, -1),
            );
          }
          setInput("");
          void sendMessage({ text });
        }}
      >
        <label htmlFor="message">Message</label>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem", marginTop: "0.25rem" }}>
          <input
            id="message"
            name="message"
            required
            value={input}
            onChange={(event) => setInput(event.target.value)}
            style={{ flex: "1 1 14rem", minWidth: 0, minHeight: "3rem", font: "inherit" }}
          />
          <button type="submit" disabled={busy} style={{ minHeight: "3rem", font: "inherit" }}>
            Send
          </button>
        </div>
      </form>

      <p role="status">{busy ? "Waiting for EXAONE…" : ""}</p>
      {error && <p role="alert">Could not finish the reply. Send a new message to continue.</p>}
    </main>
  );
}
