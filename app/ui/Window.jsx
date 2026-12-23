// Render the help diagram and Windows title bar
import React, { useState } from "react";
import { Minus, Copy, X, Square } from "lucide-react";
import pinwheel from "./icons/pinwheel-dark.ico";
const api = () => window.pywebview.api;
export function Guide() {
  return (
    <section className="guide">
      <h2>How Attune works</h2>
      <p>Two paths, one session. Tracking is always optional.</p>
      <div className="map">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none">
          <path d="M24 50 C35 50 30 23 40 23 H76 M24 50 C35 50 30 77 40 77 H76" />
        </svg>
        {[
          ["Set a goal", "Choose a task and a duration."],
          ["Focus", "Work until the timer ends."],
          ["Confirm", "Earn 1 XP per minute. Every 100 XP adds a level."],
          ["Track optionally", "Save app names and window titles on this PC."],
          ["Review", "Correct any saved suggestions. Your XP stays yours."],
        ].map(([title, detail], i) => (
          <div className="node" key={title} style={{ animationDelay: i * 90 + "ms" }}>
            <b>{title}</b>
            <p>{detail}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

export function Frame({ page, children, menu }) {
  const [large, setLarge] = useState(false);
  const maximize = async () => setLarge(await api().window_action("maximize"));
  return (
    <>
      <header>
        {menu}
        <div className="pywebview-drag-region" onDoubleClick={maximize}>
          <strong>
            <img className="brand" src={pinwheel} alt="" draggable={false} />
            Attune
          </strong>
          <span>/</span>
          {page}
        </div>
        {children}
        <div className="window-buttons">
          <button aria-label="Minimize" onClick={() => api().window_action("minimize")}>
            <Minus />
          </button>
          <button aria-label={large ? "Restore" : "Maximize"} onClick={maximize}>
            {large ? <Copy /> : <Square />}
          </button>
          <button aria-label="Close" onClick={() => api().window_action("close")}>
            <X />
          </button>
        </div>
      </header>
      {!large &&
        ["n", "s", "w", "e", "nw", "ne", "sw", "se"].map((edge) => (
          <div
            key={edge}
            className={"resize " + edge}
            style={{ cursor: edge + "-resize" }}
            onMouseDown={(event) => {
              if (event.button === 0) api().window_action(edge);
            }}
          />
        ))}
    </>
  );
}
