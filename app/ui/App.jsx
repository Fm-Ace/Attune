// Control navigation and send user actions to Python
import Focus, { useFocus } from "./Focus";
import { Guide, Frame } from "./Window";
import styles from "./styles.css";
import Example from "./Example";
import Models from "./Models";
import { ChartSpline, Layers } from "lucide-react";
import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Sun,
  Moon,
  PanelLeft,
  Workflow,
  Target,
  Play,
  Square,
  Trophy,
  ShieldCheck,
} from "lucide-react";

import pinwheel from "./icons/pinwheel-dark.ico";
import geist from "@fontsource-variable/geist/files/geist-latin-wght-normal.woff2";
import license from "./geist-license.txt";

// Embed styles so the same bundle runs in WebView2 and offline HTML
const style = document.createElement("style");
style.textContent = styles;
document.head.append(style);

const favicon = document.createElement("link");
favicon.rel = "icon";
favicon.href = pinwheel;
document.head.append(favicon);

const font = new FontFace("Geist", "url(" + geist + ")", { weight: "100 900" });
document.fonts.add(font);
font.load();
document.head.append(document.createComment(license));

// pywebview turns calls from React into Python method calls
const api = () => window.pywebview.api;
function App() {
  const [page, setPage] = useState("Focus");
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [page]);
  const [open, setOpen] = useState(false);
  const [dark, setDark] = useState(false);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    api()
      .set_window_icon(dark)
      .catch((error) => console.warn("Window icon", error));
  }, [dark]);
  useEffect(() => {
    const close = (e) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, []);
  const [data, setData] = useState(null);
  const focus = useFocus();
  const [rows, setRows] = useState(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");

  async function run(action) {
    setBusy(true);
    setNotice("");
    try {
      await action();
    } catch (error) {
      setNotice(error.message || String(error));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    run(async () => {
      const current = await api().status();
      focus.setTask(current.session?.task || current.task || "");
      setData(current);
    });
    const tracker = setInterval(async () => {
      const tracking = await api().tracking();
      setData((previous) => previous && { ...previous, tracking });
    }, 3000);
    return () => {
      clearInterval(tracker);
    };
  }, []);

  if (!data)
    return (
      <>
        <Frame page={page} />
        <main>{notice || "Opening Attune..."}</main>
      </>
    );
  const { session, xp, tracking } = data;
  function finish(confirm) {
    run(async () => {
      const result = await api().finish(session.id, confirm);
      setData(result);
      focus.setDiscard(false);
      if (confirm)
        setNotice(
          `Session saved. +${session.minutes} XP${Math.floor(xp / 100) < Math.floor(result.xp / 100) ? " · Level up!" : ""}`,
        );
    });
  }

  const showActivity = () => run(async () => setRows(await api().activities()));
  return (
    <>
      <div className="edge" onPointerEnter={() => setOpen(true)} onClick={() => setOpen(true)} />
      <div
        className={"drawer " + (open ? "visible" : "")}
        onMouseLeave={() => setOpen(false)}
        onBlur={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false);
        }}
      >
        <nav aria-label="Main navigation">
          <strong aria-hidden="true">
            <img className="brand" src={pinwheel} alt="" draggable={false} />
          </strong>
          {[
            [Target, "Focus"],
            [Layers, "Example"],
            [ChartSpline, "Models"],
            [Activity, "Activity"],
            [Trophy, "Rewards"],
            [Workflow, "How it works"],
          ].map(([Icon, name]) => (
            <button
              key={name}
              aria-label={name}
              aria-current={name === page ? "page" : undefined}
              disabled={busy}
              className={name === page ? "selected" : ""}
              onClick={() => {
                setOpen(false);
                setPage(name);
                if (name === "Activity") showActivity();
              }}
            >
              <Icon aria-hidden="true" />
            </button>
          ))}
        </nav>
      </div>
      <Frame
        page={page}
        menu={
          <button
            aria-label="Navigation"
            aria-expanded={open}
            onClick={() => {
              setOpen(!open);
              if (!open) requestAnimationFrame(() => document.querySelector("nav .selected")?.focus());
            }}
          >
            <PanelLeft />
          </button>
        }
      >
        <button onClick={() => setPage(page === "Example" ? "Focus" : "Example")}>
          {page === "Example" ? <Target /> : <Layers />}
          {page === "Example" ? "Focus" : "Example"}
        </button>
        <button onClick={() => setPage(page === "Models" ? "Focus" : "Models")}>
          {page === "Models" ? <Target /> : <ChartSpline />}
          {page === "Models" ? "Focus" : "Models"}
        </button>
        <button aria-label="Switch theme" onClick={() => setDark(!dark)}>
          {dark ? <Sun /> : <Moon />}
        </button>
        <button
          disabled={busy}
          title="Tracking records app names and window titles locally until stopped."
          onClick={() => {
            if (
              tracking ||
              window.confirm(
                "Record app names and window titles locally? Tracking continues until you stop it.",
              )
            ) {
              run(async () => setData(await api().toggle(!tracking)));
            }
          }}
        >
          {tracking ? <Square className="recording" /> : <Play />}
          {tracking ? "Stop tracking" : "Start tracking"}
        </button>
      </Frame>
      <main key={page} onPointerDown={() => setOpen(false)}>
        {notice && <div role="status">{notice}</div>}
        {page === "Example" ? (
          <Example />
        ) : page === "Models" ? (
          <Models />
        ) : page === "How it works" ? (
          <Guide />
        ) : page === "Activity" ? (
          <section>
            <div className="line">
              <h2>Recent activity</h2>
              <button disabled={busy} onClick={showActivity}>
                Refresh
              </button>
            </div>
            <p>
              Tracking saves app names and window titles on this PC. Correcting a prediction never
              changes XP.
            </p>
            {!rows?.length && (
              <p>Start tracking and switch to another window for a few seconds to see it here.</p>
            )}
            {rows?.map((row) => (
              <article key={row.id}>
                <div className="line">
                  <b>{row.app}</b>
                  <small>{new Date(row.start_time * 1000).toLocaleString()}</small>
                </div>
                <div>{row.title}</div>
                <small>{row.task_context || "No task"}</small>
                {row.prediction && (
                  <div className="controls">
                    {["useful", "neutral", "distracting"].map((label) => (
                      <button
                        key={label}
                        disabled={busy}
                        className={row.prediction.label === label ? "selected" : ""}
                        onClick={() => run(async () => setRows(await api().review(row.id, label)))}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                )}
              </article>
            ))}
          </section>
        ) : (
          <Focus
            data={data}
            page={page}
            busy={busy}
            focus={focus}
            finish={finish}
            showExample={() => setPage("Example")}
            start={() => run(async () => setData(await api().start(focus.task, focus.minutes)))}
          />
        )}
        {(page !== "Example" || tracking) && (
          <footer>
            <ShieldCheck />{" "}
            {tracking
              ? "Tracking apps and titles locally. Tracking continues when this window closes."
              : "Tracking is off. You can earn XP without it."}
          </footer>
        )}
      </main>
    </>
  );
}

function BrowserExample() {
  const [models, showModels] = useState(false);
  const [dark, setDark] = useState(false);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  }, [dark]);
  return (
    <>
      <header className="browser-bar">
        <strong>
          <img className="brand" src={pinwheel} alt="" draggable={false} />
          Attune
        </strong>
        <button
          className={models ? "" : "selected"}
          onClick={() => {
            showModels(false);
            window.scrollTo(0, 0);
          }}
        >
          <Layers />
          Example
        </button>
        <button
          style={{ marginLeft: 0 }}
          className={models ? "selected" : ""}
          onClick={() => {
            showModels(true);
            window.scrollTo(0, 0);
          }}
        >
          <ChartSpline />
          Models
        </button>
        <button style={{ marginLeft: 0 }} aria-label="Switch theme" onClick={() => setDark(!dark)}>
          {dark ? <Sun /> : <Moon />}
        </button>
      </header>
      <main key={models}>{models ? <Models /> : <Example />}</main>
    </>
  );
}

const root = document.getElementById("root");
if (root.hasAttribute("data-example")) {
  createRoot(root).render(<BrowserExample />);
} else if (!root.hasAttribute("data-report")) {
  const mount = () => createRoot(document.getElementById("root")).render(<App />);
  if (window.pywebview?.api?.status) mount();
  else window.addEventListener("pywebviewready", mount, { once: true });
} else
  createRoot(document.getElementById("root")).render(
    <>
      <header className="browser-bar">
        <strong aria-hidden="true">
          <img className="brand" src={pinwheel} alt="" draggable={false} />
        </strong>
        <span>/</span>Models
        <button
          aria-label="Switch theme"
          onClick={() => {
            const root = document.documentElement;
            root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
          }}
        >
          <Moon />
        </button>
      </header>
      <main>
        <Models />
      </main>
    </>,
  );
