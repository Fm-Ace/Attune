// Handle the Windows title bar and resize controls
import React, { useState } from "react";
import { Minus, Copy, X, Square } from "lucide-react";
import pinwheel from "./icons/pinwheel-dark.ico";
const api = () => window.pywebview.api;
export function Frame({ page, children }) {
  const [large, setLarge] = useState(false);
  const maximize = async () => setLarge(await api().window_action("maximize"));
  return (
    <>
      <header>
        <div className="pywebview-drag-region" onDoubleClick={maximize}>
          <strong>
            <img className="brand" src={pinwheel} alt="" draggable={false} />
            Attune
          </strong>
          <span className="current">{page}</span>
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
