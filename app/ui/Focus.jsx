// Show the focus timer and XP earned from confirmed sessions
import { GoalField } from "./Home";

import React, { useEffect, useState } from "react";
import { ArrowRight, CircleCheck, Clock3, Play, Trophy } from "lucide-react";
const clock = (seconds) =>
  [Math.floor(seconds / 60), seconds % 60].map((n) => String(n).padStart(2, "0")).join(":");

// Keep the draft goal when the user switches pages
export function useFocus() {
  const [task, setTask] = useState("");
  const [minutes, setMinutes] = useState(25);
  const [discard, setDiscard] = useState(false);
  return { task, setTask, minutes, setMinutes, discard, setDiscard };
}

export default function Focus({ data, page, busy, focus, finish, start, showExample }) {
  const { task, setTask, minutes, setMinutes, discard, setDiscard } = focus;
  const { session, xp, recent } = data;
  // Only refresh the clock while this screen shows a running session
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!session) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, [session]);
  const seconds = session ? Math.max(0, Math.ceil(session.deadline - now / 1000)) : minutes * 60;
  const progress = session ? 1 - seconds / (session.minutes * 60) : 0;

  return (
    <div className={page === "Rewards" ? "rewards" : "grid"}>
      <section hidden={page === "Rewards"} className="timer">
        <div className="vista" data-running={!!session}>
          <div className="clockFace">
            <svg viewBox="0 0 240 240" aria-hidden="true">
              <circle cx="120" cy="120" r="115" strokeWidth="4" />
              <circle
                className="arc"
                cx="120"
                cy="120"
                r="115"
                pathLength="100"
                strokeDasharray="100"
                strokeDashoffset={100 * progress}
                transform="rotate(-90 120 120)"
              />
              {Array.from({ length: 60 }, (_, minute) => (
                <path
                  key={minute}
                  transform={`rotate(${6 * minute} 120 120)`}
                  d={minute % 5 ? "M120 16v4" : "M120 16v10"}
                  stroke={minute % 5 ? "var(--grid)" : "var(--muted)"}
                  strokeWidth="1.6"
                />
              ))}
            </svg>
            <div className="time">{clock(seconds)}</div>
            <span>{!session ? "Ready" : seconds ? "Focusing" : "Complete"}</span>
          </div>
          {session && <progress aria-label="Session progress" value={progress} max="1" />}
        </div>
        <div className="setup">
          <h2>{session ? "Current focus" : "What are you working on?"}</h2>
          <GoalField
            aria-label="Task"
            disabled={!!session || busy}
            placeholder="Give this session a goal"
            value={session?.task || task}
            onEdit={setTask}
          />
          {!session ? (
            <>
              <div className="controls">
                {data.durations.map((n) => (
                  <button
                    key={n}
                    className={n === minutes ? "selected" : ""}
                    onClick={() => setMinutes(n)}
                  >
                    {n} min
                  </button>
                ))}
              </div>
              <button className="primary" disabled={!task.trim() || busy} onClick={start}>
                <Play /> Start focus
              </button>
              <button className="hint" onClick={showExample}>
                See how Attune labels activity <ArrowRight />
              </button>
            </>
          ) : discard ? (
            <>
              <p>Discard this session without saving XP?</p>
              <div className="controls">
                <button onClick={() => setDiscard(false)}>Go back</button>
                <button disabled={busy} onClick={() => finish(false)}>
                  Discard
                </button>
              </div>
            </>
          ) : (
            <>
              {!seconds && (
                <button className="primary" disabled={busy} onClick={() => finish(true)}>
                  <CircleCheck /> I focused · +{session.minutes} XP
                </button>
              )}
              <button disabled={busy} onClick={() => setDiscard(true)}>
                End without XP
              </button>
            </>
          )}
        </div>
      </section>
      <aside>
        <section className="rank">
          <div className="line">
            <Trophy />
            <small>{xp} XP total</small>
          </div>
          <h1>Level {1 + Math.floor(xp / 100)}</h1>
          <progress max="100" value={xp % 100} />
          <small>{100 - (xp % 100)} XP to the next level</small>
          <p>One confirmed minute earns one XP. Your points are yours to keep.</p>
        </section>
        <section>
          <h2>Completed sessions</h2>
          {!recent.length && (
            <div className="empty">
              <Clock3 />
              <p>
                Your first confirmed session
                <br />
                will appear here.
              </p>
            </div>
          )}
          {recent.map(([name, count], i) => (
            <div key={i} className="line history">
              <Clock3 />
              <span title={name}>{name}</span>
              <small>+{count} XP</small>
            </div>
          ))}
        </section>
      </aside>
    </div>
  );
}
