// Compare saved benchmark scores across model versions
import React, { useState } from "react";
import results from "./benchmark.json";

const models = results.map((r) => ({
  ...r,
  precision: (100 * (60 - r.miss)) / (60 - r.miss + r.false),
  accuracy: (r.correct / 120) * 100,
  recall: ((60 - r.miss) / 60) * 100,
}));
const blue = "var(--series0, #3478f6)",
  pink = "var(--series1, #ed538f)",
  green = "var(--series2, #15ac83)",
  orange = "var(--series3, #ee9140)",
  purple = "var(--series4, #9364ed)";
const metrics = {
  accuracy: ["Accuracy", blue],
  f1: ["Macro F1", purple],
  recall: ["Distractions caught", green],
  false: ["False alarms", orange],
  miss: ["Missed distractions", pink],
  ece: ["Calibration error", purple],
  high: ["Errors at 90%+ confidence", pink],
  precision: ["Correct distraction alerts", blue],
};
function value(row, key) {
  return ["accuracy", "recall", "f1", "ece", "precision"].includes(key)
    ? row[key].toFixed(2) + "%"
    : row[key];
}
function Picker({ index, onChange, label }) {
  return (
    <select aria-label={label} value={index} onChange={(e) => onChange(Number(e.target.value))}>
      {models.map((r, i) => (
        <option key={i} value={i}>
          {r.model}
        </option>
      ))}
    </select>
  );
}

function Plot({ fields, domain, type = "line", active, pick }) {
  const [hover, setHover] = useState(null);
  const [min, max] = domain;
  const y = (v) => 158 - (140 * (v - min)) / (max - min);
  const x = (i) => 54 + i * 49;
  const id = fields.join("-");
  return (
    <div className="plot" onMouseLeave={() => setHover(null)}>
      <svg viewBox="0 0 530 195" role="img" aria-label={fields.map((k) => metrics[k][0]).join(", ")}>
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <text x="29" y={162 - t * 140} textAnchor="end">
              {+(min + t * (max - min)).toFixed(3)}
            </text>
            <path d={`M39 ${158 - t * 140}H518`} stroke="var(--line)" strokeDasharray="3 4" />
          </g>
        ))}
        {fields.map((key, j) => {
          const color = metrics[key][1];
          const points = models.map((r, i) => [x(i), y(r[key])]);
          const line = points
            .map(([a, b], i) =>
              i === 0
                ? `M${a} ${b}`
                : type === "steps"
                  ? `H${a}V${b}`
                  : `C${a - 25} ${points[i - 1][1]} ${a - 24} ${b} ${a} ${b}`,
            )
            .join(" ");
          const fill = id + j;
          return (
            <g key={key}>
              <defs>
                <linearGradient id={fill} x2="0" y2="1">
                  <stop stopColor={color} stopOpacity=".23" />
                  <stop offset="1" stopColor={color} stopOpacity=".01" />
                </linearGradient>
                <pattern
                  id={fill + "stripe"}
                  patternUnits="userSpaceOnUse"
                  width="6"
                  height="6"
                  patternTransform="rotate(38)"
                >
                  <rect width="4.6" height="6" fill={color} />
                </pattern>
              </defs>
              {type === "bars" ? (
                points.map(([a, b], i) => (
                  <rect
                    key={i}
                    x={a - 14}
                    y={b}
                    width="28"
                    height={158 - b}
                    rx="4"
                    fill={i === active ? color : `url(#${fill}stripe)`}
                    opacity={i === active ? 1 : 0.72}
                  />
                ))
              ) : (
                <>
                  <path fill={`url(#${fill})`} d={line + " V158 H54Z"} />
                  <path
                    className="trace"
                    d={line}
                    fill="none"
                    stroke={color}
                    strokeWidth="2.7"
                    strokeLinejoin="round"
                    pathLength="1"
                  />
                  {points.map(([a, b], i) => (
                    <circle
                      key={i}
                      cx={a}
                      cy={b}
                      r={i === active || i === hover ? 5 : 2.6}
                      fill={color}
                      stroke="var(--card)"
                      strokeWidth="1.4"
                    />
                  ))}
                </>
              )}
            </g>
          );
        })}
        {hover !== null && (
          <path stroke="var(--muted)" opacity=".55" strokeDasharray="3 4" d={`M${x(hover)} 10V158`} />
        )}
        {models.map((r, i) => (
          <g key={i}>
            <text
              x={x(i) + (i === models.length - 1 ? 2 : 0)}
              y="183"
              fontSize="9"
              textAnchor="middle"
              style={active === i ? { fill: "var(--ink)", fontWeight: 700 } : {}}
            >
              {r.model}
            </text>
            <rect
              x={x(i) - 24}
              y="0"
              width="48"
              height="195"
              fill="transparent"
              cursor="pointer"
              onMouseEnter={() => setHover(i)}
              onClick={() => pick(i)}
            />
          </g>
        ))}
      </svg>
      {hover !== null && (
        <div className="tip" style={{ left: Math.max(23, Math.min(77, x(hover) / 5.3)) + "%" }}>
          <b>{models[hover].model}</b>
          {fields.map((k) => (
            <div key={k}>
              {metrics[k][0]} <b>{value(models[hover], k)}</b>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function Models() {
  const [active, pick] = useState(9),
    [baseline, compare] = useState(0);
  const row = models[active],
    base = models[baseline];
  const plot = (fields, domain, type) => <Plot {...{ fields, domain, type, active, pick }} />;
  const delta = (row.accuracy - base.accuracy).toFixed(2);
  return (
    <div className="report">
      <div className="line heading">
        <h1>Model performance</h1>
        <div className="controls">
          <Picker label="Selected model" index={active} onChange={pick} />
          <small>compared with</small>
          <Picker label="Reference model" index={baseline} onChange={compare} />
        </div>
      </div>
      <p>Blind13b · 120 hand-written windows across 30 tasks · 60 useful and 60 distracting</p>
      <div className="charts">
        <section className="wide">
          <h2>Prediction quality</h2>
          <div className="legend">
            {["accuracy", "f1", "recall"].map((k) => (
              <div key={k}>
                <small>
                  <i style={{ background: metrics[k][1] }} />
                  {metrics[k][0]}
                </small>
                <b>{value(row, k)}</b>
              </div>
            ))}
          </div>
          {plot(["accuracy", "f1", "recall"], [20, 80])}
        </section>
        <section className="breakdown">
          <h2>{row.model} outcomes</h2>
          <div
            className="ring"
            style={{
              background: `conic-gradient(${blue} 0 ${row.accuracy}%, ${pink} 0 ${100 - row.false / 1.2}%, ${orange} 0)`,
            }}
          >
            <div>
              <b>{row.correct}</b>
              <small>of 120 correct</small>
            </div>
          </div>
          {[
            ["Correct", row.correct, blue],
            ["Missed distractions", row.miss, pink],
            ["False alarms", row.false, orange],
          ].map(([label, n, c]) => (
            <div className="line outcome" key={label}>
              <span>
                <i style={{ background: c }} />
                {label}
              </span>
              <b>{n}</b>
            </div>
          ))}
        </section>
        <section className="change">
          <h2>Accuracy change</h2>
          <h1>
            {delta > 0 ? "+" : ""}
            {delta} <small>pp</small>
          </h1>
          {[row, base].map((r, i) => (
            <div key={i}>
              <div className="line">
                <b>{r.model}</b>
                {value(r, "accuracy")}
              </div>
              <div className="track">
                <div style={{ width: r.accuracy + "%", backgroundColor: i ? purple : blue }} />
              </div>
            </div>
          ))}
        </section>
        <section className="wide">
          <h2>Error tradeoff</h2>
          <p>
            <i style={{ background: pink }} />
            Missed distractions　
            <i style={{ background: orange }} />
            False alarms
          </p>
          {plot(["miss", "false"], [0, 50])}
        </section>
        {["high", "ece", "precision"].map((key, i) => (
          <section key={key} className="half">
            <h2>{metrics[key][0]}</h2>
            <p>
              {row.model} · {value(row, key)} ·{" "}
              {key === "precision" ? "Higher is better" : "Lower is better"}
            </p>
            {plot(
              [key],
              [
                [0, 30],
                [0, 32],
                [0, 100],
              ][i],
              ["bars", "steps", "line"][i],
            )}
          </section>
        ))}
        <section className="half">
          <h2>Distractions caught</h2>
          <p>Each dot represents one distraction out of 60.</p>
          {[row, base].map((r, i) => (
            <div className="dots" key={i}>
              <div className="line">
                <b>{r.model}</b>
                {60 - r.miss} / 60
              </div>
              <div>
                {Array.from({ length: 60 }, (_, j) => (
                  <i key={j} style={{ background: j < 60 - r.miss ? green : "var(--line)" }} />
                ))}
              </div>
            </div>
          ))}
        </section>
      </div>
      <details className="definitions">
        <summary>What do these scores mean?</summary>
        <p>
          <b>False alarms</b> are useful windows flagged as distractions. A missed distraction is the
          reverse.
        </p>
        <p>
          <b>Calibration error</b> averages the gap between confidence and accuracy across groups of
          predictions. If 90% confidence matches 80% accuracy, that group is off by 10 percentage points.
        </p>
        <p>
          <b>Correct distraction alerts</b> shows how often a distraction label was right. For{" "}
          {row.model}, {60 - row.miss} of {60 - row.miss + row.false} alerts were correct.
        </p>
      </details>
      <details>
        <summary>All benchmark scores</summary>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              {Object.values(metrics).map(([m]) => (
                <th key={m}>{m}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {models.map((r, i) => (
              <tr key={i}>
                <td>{r.model}</td>
                {Object.keys(metrics).map((k) => (
                  <td key={k}>{value(r, k)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
      <p>
        These examples test closely related distractions. The scores may differ from everyday desktop
        use.
      </p>
    </div>
  );
}
