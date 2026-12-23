// Explore saved predictions without reading personal activity
import React, { useState } from "react";
import {
  Code2,
  FlaskConical,
  Guitar,
  Play,
  Globe,
  Folder,
  FileCode2,
  RotateCcw,
  ChevronDown,
} from "lucide-react";
import { tasks, rows } from "./examples.json";

const goals = [Code2, FlaskConical, Guitar];
const apps = { YouTube: Play, Chrome: Globe, "File Explorer": Folder, "VS Code": FileCode2 };
const labels = ["useful", "neutral", "distracting"];
const total = rows.reduce((sum, row) => sum + row.minutes, 0);
const display = (label) => label[0].toUpperCase() + label.slice(1);

export default function Example() {
  const [goal, setGoal] = useState(0);
  const [reviews, setReviews] = useState({});
  const minutes = { useful: 0, neutral: 0, distracting: 0 };
  const activity = rows.map((row, index) => {
    const key = goal + "-" + index;
    const prediction = row.predictions[goal];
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
        <h1>Same activity, different goals</h1>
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
            const { label, confidence } = row.prediction;
            return (
              <div className="sample-row" key={row.key}>
                <span className="app-mark" data-app={row.app}>
                  <Icon />
                </span>
                <div className="sample-title">
                  <b>{row.title}</b>
                  <small>
                    {row.app} ·{" "}
                    {reviews[row.key]
                      ? "Edited · was " + display(label)
                      : confidence === null
                        ? "Navigation rule"
                        : Math.round(confidence * 100) + "% confidence"}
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
      <p className="sample-note">
        Saved V13 Final predictions on sample windows. Confidence comes from benchmark data. Edits stay
        in this example.
      </p>
    </div>
  );
}
