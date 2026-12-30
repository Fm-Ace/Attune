// Explore sample labels without reading personal activity
import Insights from "./Insights";
import React, { useState } from "react";
import {
  Plane,
  CookingPot,
  Wallet,
  Play,
  Mail,
  NotebookPen,
  Landmark,
  Folder,
  RotateCcw,
  ChevronDown,
} from "lucide-react";

// Sample labels follow the goal order below
const tasks = ["Plan a trip", "Make dinner", "Pay bills"];
const goals = [Plane, CookingPot, Wallet];
const apps = {
  YouTube: Play,
  Outlook: Mail,
  OneNote: NotebookPen,
  Banking: Landmark,
  "File Explorer": Folder,
};
const rows = [
  { app: "YouTube", title: "A weekend in Rome", minutes: 12, match: 0 },
  { app: "OneNote", title: "One-pan lemon chicken recipe", minutes: 8, match: 1 },
  { app: "Banking", title: "Electricity bill · Make a payment", minutes: 5, match: 2 },
  { app: "File Explorer", title: "Downloads", minutes: 2, match: null },
  { app: "Outlook", title: "Train tickets to Rome", minutes: 6, match: 0 },
];
const labels = ["useful", "neutral", "distracting"];
const total = rows.reduce((sum, row) => sum + row.minutes, 0);
const display = (label) => label[0].toUpperCase() + label.slice(1);

function ContextExample() {
  const [goal, setGoal] = useState(0);
  const [reviews, setReviews] = useState({});
  const minutes = { useful: 0, neutral: 0, distracting: 0 };
  const activity = rows.map((row, index) => {
    const key = goal + "-" + index;
    const prediction = {
      label: row.match === null ? "neutral" : row.match === goal ? "useful" : "distracting",
    };
    const label = reviews[key] || prediction.label;
    minutes[label] += row.minutes;
    return { ...row, key, prediction, label };
  });
  function review(row, value) {
    const updated = { ...reviews };
    if (value === row.prediction.label) delete updated[row.key];
    else updated[row.key] = value;
    setReviews(updated);
  }
  const end = (value) => (value / total) * 360 + "deg";
  const split = end(minutes.useful);
  const next = end(minutes.useful + minutes.neutral);
  return (
    <div className="example">
      <div className="intro">
        <h1>What counts as time well spent?</h1>
        <p>Choose a goal to see how Attune labels the same {total} minutes.</p>
      </div>
      <div className="goals" role="group" aria-label="Example goal">
        {tasks.map((task, i) => {
          const Icon = goals[i];
          return (
            <button key={task} aria-pressed={goal === i} onClick={() => setGoal(i)}>
              <Icon />
              {task}
            </button>
          );
        })}
      </div>
      <div className="breakdown">
        <section className="summary">
          <h2>Time by label</h2>
          <div
            className="wheel"
            style={{
              background: `conic-gradient(var(--useful) ${split}, var(--neutral) ${split} ${next}, var(--distracting) ${next})`,
            }}
          >
            <div aria-live="polite">
              <strong>
                {minutes.useful}
                <small>/{total}</small>
              </strong>
              useful min
            </div>
          </div>
          <div className="totals">
            {labels.map((label) => (
              <div className={"line " + label} key={label}>
                <span>
                  <i />
                  {display(label)}
                </span>
                <b>{minutes[label]} min</b>
              </div>
            ))}
          </div>
        </section>
        <section className="sample-list">
          <div className="line">
            <h2>Sample activity</h2>
            <button
              className="reset"
              disabled={!Object.keys(reviews).length}
              onClick={() => setReviews({})}
            >
              <RotateCcw />
              Reset labels
            </button>
          </div>
          {activity.map((row) => {
            const Icon = apps[row.app];
            const { label } = row.prediction;
            return (
              <div className="sample-row" key={row.key}>
                <span className="app-mark" data-app={row.app}>
                  <Icon />
                </span>
                <div className="sample-title">
                  <b>{row.title}</b>
                  <small>
                    {row.app} · {reviews[row.key] ? "Edited · was " + display(label) : "Sample"}
                  </small>
                </div>
                <span className="duration">{row.minutes} min</span>
                <div className={"review " + row.label}>
                  <select
                    aria-label={"Label for " + row.title}
                    value={row.label}
                    onChange={(e) => review(row, e.target.value)}
                  >
                    {labels.map((option) => (
                      <option key={option} value={option}>
                        {display(option)}
                      </option>
                    ))}
                  </select>
                  <ChevronDown />
                </div>
              </div>
            );
          })}
        </section>
      </div>
      <p className="sample-note">Try changing a label. Your edits only affect this example.</p>
    </div>
  );
}

// Illustrative durations only — never write example data into SQLite
function exampleWeek() {
  return [2, 3, 1, 4, 1, 2, 2, 3, 4, 2, 5, 3, 1, 4].map((hours, index) => {
    const day = new Date();
    day.setDate(day.getDate() - 13 + index);
    const date = [
      day.getFullYear(),
      String(day.getMonth() + 1).padStart(2, "0"),
      String(day.getDate()).padStart(2, "0"),
    ].join("-");
    const useful = hours * 3600 + index * 90;
    const neutral = 600 + 60 * index;
    const distracting = 1200 + (index % 4) * 720;
    return {
      date,
      useful,
      neutral,
      distracting,
      unknown: 0,
      apps: {
        Outlook: useful * 0.24,
        Maps: useful * 0.36,
        OneNote: useful * 0.4,
        "File Explorer": neutral,
        YouTube: distracting * 0.6,
        Spotify: distracting * 0.4,
      },
      goals: {
        "Plan a trip": useful * 0.6,
        "Make dinner": useful * 0.4 + neutral,
        "Pay bills": distracting,
      },
    };
  });
}
export default function Example() {
  const [weekly, toggle] = useState(false);
  return (
    <>
      <div className="sampleToggle">
        <button className={weekly ? "" : "selected"} onClick={() => toggle(false)}>
          Goal example
        </button>
        <button className={weekly ? "selected" : ""} onClick={() => toggle(true)}>
          Sample week
        </button>
      </div>
      {weekly ? (
        <>
          <Insights days={exampleWeek()} details />
          <p>Illustrative activity only. Your personal records are unchanged.</p>
        </>
      ) : (
        <ContextExample />
      )}
    </>
  );
}
