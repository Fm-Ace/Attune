// Keep real activity separate from the optional example week

import React, { useState } from "react";
import {
  Target,
  Play,
  Square,
  ArrowRight,
  ShieldCheck,
  Activity,
  Check,
  Monitor,
  BrainCircuit,
  ChevronRight,
  ChevronLeft,
  LockKeyhole,
} from "lucide-react";
import { duration } from "./Insights";

// Wrap long goals while keeping Enter as the submit shortcut
export function GoalField({ value, onEdit, ...props }) {
  return (
    <textarea
      {...props}
      className="goalField"
      rows={1}
      value={value}
      onChange={(event) => onEdit(event.target.value.replace(/[\r\n]+/g, " "))}
      onKeyDown={(event) => {
        if (event.key === "Enter" && !event.nativeEvent.isComposing) {
          event.preventDefault();
          event.currentTarget.form?.requestSubmit();
        }
      }}
    />
  );
}

export function Goal({ snapshot, busy, run, refresh }) {
  const [draft, edit] = useState(null);
  const [missing, warn] = useState(false);
  const [ml, enable] = useState(true);
  const { running, model, task } = snapshot;
  const text = draft ?? task;
  const changed = text.trim() !== task;
  const api = window.pywebview.api;
  function submit(event) {
    event.preventDefault();
    if (busy) return;
    if ((running ? model !== "Off" : ml) && !text.trim()) {
      warn(true);
      event.currentTarget.querySelector("textarea").focus();
      return;
    }
    warn(false);
    if (
      !running &&
      !window.confirm(
        "Record app names and window titles on this PC? Tracking continues after the window closes until you stop it.",
      )
    )
      return;
    run(async () => {
      if (changed) await api.goal(text);
      if (!running) await api.toggle(true, ml);
      edit(null);
      await refresh();
    });
  }
  return (
    <section className="goal">
      <div className="goalBody">
        <form onSubmit={submit}>
          <label>
            <Target />
            <GoalField
              aria-label="Current goal"
              value={text}
              placeholder="What are you working on?"
              onEdit={(value) => {
                warn(false);
                edit(value);
              }}
            />
          </label>
          {(!running || changed) && (
            <button className="primary" disabled={busy}>
              {running ? (
                <>
                  <Check />
                  {text.trim() ? "Save goal" : "Clear goal"}
                </>
              ) : (
                <>
                  <Play />
                  Start tracking
                </>
              )}
            </button>
          )}
          {running && (
            <button
              type="button"
              className="stop"
              disabled={busy}
              onClick={() =>
                run(async () => {
                  await api.toggle(false);
                  await refresh();
                })
              }
            >
              <Square />
              Stop tracking
            </button>
          )}
        </form>
        <div className="goalMeta">
          {running ? (
            <span>
              <i className="liveDot" />
              {task ? "Tracking active" : "Tracking without a goal"}
            </span>
          ) : (
            <label>
              <input
                type="checkbox"
                checked={ml}
                onChange={(e) => {
                  warn(false);
                  enable(e.target.checked);
                }}
              />
              Auto-label activity
            </label>
          )}
          <small>
            {running
              ? model === "Ready"
                ? "Auto-labeling on"
                : model === "Loading"
                  ? "Preparing labels…"
                  : "Tracking only"
              : ml
                ? "Requires a goal and a window title"
                : "Tracking only"}
          </small>
          <small>
            <ShieldCheck />
            Local only
          </small>
        </div>
        {missing && (
          <p role="alert">
            Enter a goal for automatic labels.
            {!running && " Or turn off auto-labeling to record time only."}
          </p>
        )}
        {snapshot.labels_failed && (running || ml) && (
          <p role="alert">
            {running
              ? "Time is being recorded without labels. Stop tracking and check the model setup."
              : "Labels failed during the last run. Check the model setup before restarting."}
          </p>
        )}
      </div>
    </section>
  );
}

export function History({ rows, full, busy, review, open }) {
  const [filter, set] = useState("");
  const filtered = full
    ? rows.filter((r) =>
        [r.app, r.title, r.task_context].join(" ").toLowerCase().includes(filter.toLowerCase()),
      )
    : rows.slice(0, 4);
  return (
    <section className="feed">
      <div className="line">
        <h2>
          <Activity />
          {full ? "Last 40 windows" : "Recent activity"}
        </h2>
        {full ? (
          <input
            type="search"
            placeholder="Search apps, titles or goals"
            aria-label="Search activity"
            value={filter}
            onChange={(e) => set(e.target.value)}
          />
        ) : (
          <button onClick={open}>
            View all <ArrowRight />
          </button>
        )}
      </div>
      {!filtered.length && (
        <p>
          {filter
            ? "No matching windows."
            : "Start tracking and stay in a window for three seconds to see it here."}
        </p>
      )}
      {filtered.map((row) => {
        const prediction = row.prediction;
        return (
          <div className="event" key={row.id}>
            <span className="appmark">
              <Monitor />
            </span>
            <div>
              <b title={row.title}>{row.title || row.app}</b>
              <small>
                {row.app} · {row.task_context || "No goal"}
                {prediction?.source === "review" ? " · Reviewed" : ""}
              </small>
            </div>
            <small>
              {new Date(row.start_time * 1000).toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
              })}
            </small>
            <span>{duration(row.seconds)}</span>
            {prediction ? (
              <select
                className={"badge " + prediction.label}
                aria-label={"Review " + row.title}
                value={prediction.label || ""}
                disabled={busy}
                onChange={(e) => review(row.id, e.target.value)}
              >
                <option disabled value="">
                  Review
                </option>
                <option value="useful">Useful</option>
                <option value="neutral">Neutral</option>
                <option value="distracting">Distracting</option>
              </select>
            ) : (
              <small>
                {row.idle
                  ? "Idle"
                  : !row.task_context?.trim()
                    ? "No goal"
                    : !row.title?.trim()
                      ? "No title"
                      : "Unlabeled"}
              </small>
            )}
          </div>
        );
      })}
    </section>
  );
}

export function Welcome({ finish, busy }) {
  const [step, go] = useState(0);
  const [travel, choose] = useState(true);
  const pages = [
    [
      Target,
      "Give your time context",
      "Attune helps you see whether your computer activity supports the goal you choose. Switch goals below to see why the same video can get two labels.",
    ],
    [
      BrainCircuit,
      "You decide what helps",
      "Attune checks the title of the window you’re using against your goal. If a label feels wrong, change it in Activity. Attune will remember your choice for that window and goal.",
    ],
    [
      LockKeyhole,
      "Your activity stays here",
      "Tracking starts only when you choose it. App names, titles, goals and times are saved locally. Closing the window leaves tracking running. Use Stop tracking to end it.",
    ],
  ];
  const [Icon, title, body] = pages[step];
  return (
    <section className="introCard">
      <div className="welcomeArt">
        <Icon />
        <span>Attune &nbsp; / &nbsp; {step + 1} of 3</span>
      </div>
      <h1>{title}</h1>
      <p>{body}</p>
      {step === 0 && (
        <>
          <div className="choices">
            {["Plan a trip", "Pay bills"].map((name, i) => (
              <button key={name} aria-pressed={travel === !i} onClick={() => choose(!i)}>
                {name}
              </button>
            ))}
          </div>
          <div className="line lesson">
            <Play />A weekend in Rome{" "}
            <b className={travel ? "useful" : "distracting"}>{travel ? "Useful" : "Distracting"}</b>
          </div>
        </>
      )}
      <div className="line steps">
        <button disabled={busy} onClick={() => (step ? go(step - 1) : finish())}>
          {step ? (
            <>
              <ChevronLeft />
              Back
            </>
          ) : (
            "Skip tour"
          )}
        </button>
        <button
          className="primary"
          disabled={busy}
          onClick={() => (step === 2 ? finish() : go(step + 1))}
        >
          {step === 2 ? "Open overview" : "Next"}
          <ChevronRight />
        </button>
      </div>
    </section>
  );
}
