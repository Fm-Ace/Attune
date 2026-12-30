// Control navigation and send user actions to Python
import { Frame } from "./Window";
import { Goal, History, Welcome } from "./Home";
import Insights, { Patterns } from "./Insights";
import overviewStyles from "./overview.css";
import styles from "./styles.css";
import Example from "./Example";
import Flow from "./Flow";
import flowStyles from "./flow.css";
import Models from "./Models";
import { ChartSpline, Layers, Workflow } from "lucide-react";
import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Sun,
  Moon,
  LayoutDashboard,
  ChartColumn,
  CircleHelp,
  Palette,
  Check,
} from "lucide-react";

import pinwheel from "./icons/pinwheel-dark.ico";
import geist from "@fontsource-variable/geist/files/geist-latin-wght-normal.woff2";
import license from "./geist-license.txt";

// Embed styles so the same bundle runs in WebView2 and offline HTML
const style = document.createElement("style");
style.textContent = styles + overviewStyles + flowStyles;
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
function Colors({ initial = "mono", save }) {
  const [color, choose] = useState(initial);
  useEffect(() => {
    document.documentElement.dataset.accent = color;
  }, [color]);
  const [open, toggle] = useState(false);
  const trigger = React.useRef(null);
  useEffect(() => {
    if (!open) return;
    function close(e) {
      if (!trigger.current?.parentElement.contains(e.target)) toggle(false);
    }
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, [open]);
  return (
    <div
      className="colors"
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) toggle(false);
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          toggle(false);
          trigger.current.focus();
        }
      }}
    >
      <button
        ref={trigger}
        title="Accent color"
        aria-label="Accent color"
        aria-expanded={open}
        onClick={() => toggle(!open)}
      >
        <Palette />
      </button>
      {open && (
        <div className="swatches" role="group" aria-label="Choose an accent">
          <b>Accent color</b>
          {Object.entries({
            mono: "Monochrome",
            lime: "Lime",
            orange: "Orange",
            sky: "Sky blue",
            violet: "Violet",
          }).map(([id, title]) => (
            <button
              key={id}
              aria-pressed={id === color}
              onClick={() => {
                choose(id);
                save?.(id);
                toggle(false);
                trigger.current.focus();
              }}
            >
              <i className={id} />
              {title}
              {id === color && <Check />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function App() {
  const [page, setPage] = useState("Overview");
  const [snapshot, update] = useState(null);
  const [tour, setTour] = useState(false);
  const [dark, setDark] = useState(true);
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [page, tour]);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    api().set_window_icon(dark).catch(console.warn);
  }, [dark]);
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const revision = React.useRef(0);
  async function refresh() {
    const id = ++revision.current;
    const next = await api().overview();
    if (id === revision.current) update(next);
  }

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
      setData(current);
      setDark(current.dark ?? true);
      await refresh();
    });
  }, []);
  useEffect(() => {
    // Keep the dashboard current even when the tracker runs in a separate process
    function sync() {
      if (!document.hidden && ["Overview", "Insights", "Activity"].includes(page))
        refresh().catch((error) => setNotice(error.message));
    }
    const timer = setInterval(sync, 4000);
    document.addEventListener("visibilitychange", sync);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", sync);
    };
  }, [page]);
  if (!data || !snapshot)
    return (
      <>
        <Frame page="Overview" />
        <main>{notice || "Opening Attune..."}</main>
      </>
    );

  const welcome = tour || !snapshot.welcomed;
  function navigate(name) {
    setNotice("");
    setPage(name);
    run(refresh);
  }
  const history = (
    <History
      rows={snapshot.rows}
      full={page === "Activity"}
      busy={busy}
      open={() => navigate("Activity")}
      review={(id, label) =>
        run(async () => {
          await api().review(id, label);
          await refresh();
        })
      }
    />
  );
  return (
    <>
      {!welcome && (
        <div className="rail" role="navigation" aria-label="Pages">
          {[
            [LayoutDashboard, "Overview"],
            [ChartColumn, "Insights"],
            [Activity, "Activity"],
            [Layers, "Example"],
            [ChartSpline, "Models"],
            [Workflow, "How it works"],
          ].map(([Icon, name]) => (
            <button
              key={name}
              aria-current={page === name ? "page" : undefined}
              onClick={() => navigate(name)}
              aria-label={name}
            >
              <Icon />
            </button>
          ))}
        </div>
      )}
      <Frame page={welcome ? "Welcome" : page}>
        {!welcome && (
          <button aria-label="Open tour" title="How Attune works" onClick={() => setTour(true)}>
            <CircleHelp />
          </button>
        )}
        <Colors initial={data.accent} save={(color) => run(() => api().accent(color))} />
        <button
          aria-label="Switch theme"
          title="Switch theme"
          onClick={() => {
            setDark(!dark);
            api()
              .theme(!dark)
              .catch((error) => setNotice(error.message));
          }}
        >
          {dark ? <Sun /> : <Moon />}
        </button>
      </Frame>
      <main key={page}>
        {notice && <div role="status">{notice}</div>}
        {welcome ? (
          <Welcome
            busy={busy}
            finish={() =>
              run(async () => {
                await api().welcome_done();
                await refresh();
                setTour(false);
              })
            }
          />
        ) : (
          <>
            {["Overview", "Insights", "Activity"].includes(page) && (
              <div className="line pageTitle">
                <h1>{page}</h1>
                <span>
                  {new Date().toLocaleDateString("en-US", {
                    weekday: "long",
                    month: "long",
                    day: "numeric",
                  })}
                </span>
              </div>
            )}
            {page === "Overview" ? (
              <>
                <Goal {...{ snapshot, busy, run, refresh }} />
                <Insights
                  days={snapshot.days}
                  running={snapshot.running}
                  openActivity={() => navigate("Activity")}
                />
              </>
            ) : page === "Insights" ? (
              <Patterns days={snapshot.days} />
            ) : page === "Activity" ? (
              history
            ) : page === "Example" ? (
              <Example />
            ) : page === "How it works" ? (
              <Flow />
            ) : (
              <Models />
            )}
          </>
        )}
      </main>
    </>
  );
}

function BrowserExample() {
  const [page, show] = useState("Example");
  const [dark, setDark] = useState(true);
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
        {[
          [Layers, "Example"],
          [ChartSpline, "Models"],
          [Workflow, "How it works"],
        ].map(([Icon, name], i) => (
          <button
            key={name}
            style={{ marginLeft: i ? 0 : "auto" }}
            className={page === name ? "selected" : ""}
            onClick={() => {
              show(name);
              window.scrollTo(0, 0);
            }}
          >
            <Icon />
            {name}
          </button>
        ))}
        <Colors />
        <button style={{ marginLeft: 0 }} aria-label="Switch theme" onClick={() => setDark(!dark)}>
          {dark ? <Sun /> : <Moon />}
        </button>
      </header>
      <main key={page}>
        {page === "Models" ? <Models /> : page === "Example" ? <Example /> : <Flow />}
      </main>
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
        <Colors />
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
