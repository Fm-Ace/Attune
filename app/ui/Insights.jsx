// Compare useful time across two weeks and inspect the selected day
import React, { useState } from "react";
import {
  ChartNoAxesColumn,
  ArrowUpRight,
  ArrowDownRight,
  Clock3,
  AppWindow,
  Crosshair,
  CalendarDays,
} from "lucide-react";

const labels = {
  useful: "Useful",
  neutral: "Neutral",
  distracting: "Distracting",
  unknown: "Unlabeled",
};
const keys = Object.keys(labels);
export function duration(value) {
  const seconds = Math.floor(value || 0);
  if (seconds < 60) return seconds ? seconds + "s" : "0m";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + "m";
  const hours = Math.floor(minutes / 60) + "h";
  return minutes % 60 ? hours + " " + (minutes % 60) + "m" : hours;
}
const date = (day, format) => new Date(day.date + "T12:00:00").toLocaleDateString("en-US", format);
const short = (day) => date(day, { month: "short", day: "numeric" });
const total = (day) => keys.reduce((sum, key) => sum + day[key], 0);

function Breakdown({ day, heading, openActivity }) {
  const sum = total(day);
  return (
    <section className="balance">
      <h2>
        <Clock3 />
        {heading}
      </h2>
      <div className="dayTotal">
        <b>{duration(sum)}</b>
        <small>Active time</small>
      </div>
      <div className="segments" aria-hidden="true">
        {keys.map((key) => (
          <i key={key} style={{ flexGrow: day[key], background: "var(--" + key + ")" }} />
        ))}
      </div>
      {keys.map((key) => (
        <div className="stat" key={key}>
          <i style={{ background: "var(--" + key + ")" }} />
          {labels[key]}
          <small>{sum ? Math.round((day[key] * 100) / sum) + "%" : "—"}</small>
          <b>{duration(day[key])}</b>
        </div>
      ))}
      {openActivity && (
        <button className="openActivity" onClick={openActivity}>
          View recent activity <span>→</span>
        </button>
      )}
    </section>
  );
}

function Ranking({ days, field }) {
  const sums = Object.create(null);
  for (const day of days)
    for (const [name, time] of Object.entries(day[field]))
      sums[name] = (Object.hasOwn(sums, name) ? sums[name] : 0) + time;
  const list = Object.entries(sums)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5);
  return (
    <section>
      <h2>
        {field === "apps" ? (
          <>
            <AppWindow />
            Most used apps
          </>
        ) : (
          <>
            <Crosshair />
            Time by goal
          </>
        )}
      </h2>
      {!list.length && <p>Active time will appear here once you start tracking.</p>}
      {list.map(([name, seconds]) => (
        <div className="ranking" key={name}>
          <div className="line">
            <span title={name}>{name}</span>
            <b>{duration(seconds)}</b>
          </div>
          <div>
            <div style={{ width: (100 * seconds) / list[0][1] + "%" }} />
          </div>
        </div>
      ))}
    </section>
  );
}

// Use the same day totals for the activity mix and app rankings
export function Patterns({ days }) {
  const [prior, compare] = useState(false);
  const [selected, select] = useState(null);
  const week = prior ? days.slice(0, 7) : days.slice(7);
  const range = selected === null ? week : [week[selected]];
  const active = range.reduce((sum, d) => sum + total(d), 0);
  const share = (seconds, base) => (base ? Math.round((100 * seconds) / base) + "%" : "—");
  return (
    <>
      <section className="mix">
        <div className="line">
          <h2>Where your time went</h2>
          <select
            className="period"
            aria-label="Insights range"
            value={Number(prior)}
            onChange={(event) => {
              compare(Boolean(+event.target.value));
              select(null);
            }}
          >
            <option value="0">Last 7 days</option>
            <option value="1">Previous 7 days</option>
          </select>
        </div>
        <div className="mixDays">
          <button aria-pressed={selected === null} onClick={() => select(null)}>
            All days
          </button>
          {week.map((day, i) => (
            <button key={day.date} aria-pressed={selected === i} onClick={() => select(i)}>
              {date(day, { weekday: "short", day: "numeric" })}
            </button>
          ))}
        </div>
        <div className="composition">
          {keys.map((key) => {
            const seconds = range.reduce((sum, d) => sum + d[key], 0);
            return (
              <div key={key} style={{ "--slice": "var(--" + key + ")" }}>
                <span>
                  <i />
                  {labels[key]}
                </span>
                <b>{duration(seconds)}</b>
                <small>{share(seconds, active)}</small>
              </div>
            );
          })}
        </div>
        <div className="timeline">
          {range.map((day) => (
            <div key={day.date} title={short(day) + " · " + duration(total(day)) + " active"}>
              {keys.map((key) => (
                <i key={key} style={{ background: "var(--" + key + ")", flexGrow: day[key] }} />
              ))}
            </div>
          ))}
        </div>
        <div className="line mixNote">
          <span>
            {short(range[0])}
            {range.length > 1 && " – " + short(range.at(-1))}
          </span>
          {active ? duration(active) + " active · Idle time excluded" : "No activity recorded"}
        </div>
      </section>
      <div className="ranks">
        {["apps", "goals"].map((field) => (
          <Ranking key={field} field={field} days={range} />
        ))}
      </div>
    </>
  );
}

export default function Insights({ days, details = false, running = false, openActivity }) {
  const [prior, setPrior] = useState(false);
  const [choice, select] = useState(null);
  const [hover, highlight] = useState(null);
  const [scope, setScope] = useState("week");
  const week = prior ? days.slice(0, 7) : days.slice(7);
  const chosen = week[choice ?? 6];
  const sum = week.reduce((n, d) => n + d.useful, 0);
  const previous = days.slice(0, 7).reduce((n, d) => n + d.useful, 0);
  const delta = sum - previous;
  const activeTime = week.reduce((n, d) => n + total(d), 0);
  const max = Math.max(...week.map(total));
  const step = max <= 60 ? 10 : max <= 600 ? 60 : max <= 3600 ? 600 : 3600;
  const scale = max ? Math.ceil(max / step) * step : 60;
  const peak = week.reduce((a, b) => (a.useful > b.useful ? a : b));
  const Arrow = delta < 0 ? ArrowDownRight : ArrowUpRight;
  return (
    <>
      <div className="insightGrid">
        <section className="weekly">
          <div className="line">
            <h2>
              <ChartNoAxesColumn />
              Weekly focus
            </h2>
            <label className="period">
              <CalendarDays />
              <select
                aria-label="Week"
                value={Number(prior)}
                onChange={(e) => {
                  setPrior(Boolean(+e.target.value));
                  select(null);
                }}
              >
                <option value="0">Last 7 days</option>
                <option value="1">Previous 7 days</option>
              </select>
            </label>
          </div>
          <div className="numbers">
            <div>
              <b>{duration(sum)}</b>
              <small>Focused time</small>
            </div>
            <div>
              <b>{duration(sum / 7)}</b>
              <small>Daily average</small>
            </div>
            <div className="trackSum">
              <b>{duration(activeTime)}</b>
              <small>Active time</small>
            </div>
            {!prior && previous > 0 && (
              <span className={delta < 0 ? "down" : "up"}>
                <Arrow />
                {duration(Math.abs(delta))} vs last week
              </span>
            )}
          </div>
          <div className="columns">
            {[0, 0.5, 1].map((n) => (
              <div className="gridline" key={n} style={{ bottom: n * 100 + "%" }}>
                <small>{duration(n * scale)}</small>
              </div>
            ))}
            {week.map((day, i) => {
              const active = total(day);
              const dayName = date(day, { weekday: "short" });
              return (
                <button
                  key={day.date}
                  aria-label={short(day) + " focused " + duration(day.useful)}
                  aria-pressed={day === chosen}
                  onClick={() => {
                    select(i);
                    setScope("day");
                  }}
                  onMouseEnter={() => highlight(i)}
                  onMouseLeave={() => highlight(null)}
                  onFocus={() => highlight(i)}
                  onBlur={() => highlight(null)}
                >
                  <div
                    className="bar"
                    style={{ minHeight: active ? 3 : 0, height: (100 * active) / scale + "%" }}
                  >
                    <div style={{ height: (100 * day.useful) / (active || 1) + "%" }} />
                  </div>
                  <span>{dayName}</span>
                  {hover === i && (
                    <div className="bubble" style={{ left: i === 0 ? "88%" : i === 6 ? "12%" : "50%" }}>
                      <b>{short(day)}</b>
                      <div>Focused · {duration(day.useful)}</div>
                      <div>Active · {duration(active)}</div>
                      {!prior && <div>Week earlier · {duration(days[i].useful)}</div>}
                    </div>
                  )}
                </button>
              );
            })}
            {!week.some(total) && (
              <div className="emptyChart">
                {running && !prior ? "Tracking · Waiting for active time" : "No activity for this week"}
              </div>
            )}
          </div>
          <div className="chartkey">
            <i />
            Useful
            <i />
            Other active time
            <span>
              {short(week[0])} – {short(week[6])}
            </span>
          </div>
        </section>
        <Breakdown
          openActivity={openActivity}
          day={chosen}
          heading={chosen === days[13] ? "Today" : short(chosen)}
        />
      </div>
      {details && (
        <>
          <div className="line filters">
            <p>
              {sum
                ? short(peak) + " had the most focused time with " + duration(peak.useful) + ". "
                : ""}
              Focus counts useful time only. Idle time is excluded.
            </p>
            <select aria-label="Usage range" value={scope} onChange={(e) => setScope(e.target.value)}>
              <option value="week">Full week</option>
              <option value="day">{short(chosen)}</option>
            </select>
          </div>
          <div className="ranks">
            {["apps", "goals"].map((field) => (
              <Ranking key={field} field={field} days={scope === "week" ? week : [chosen]} />
            ))}
          </div>
        </>
      )}
    </>
  );
}
