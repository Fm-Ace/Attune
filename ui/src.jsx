import React, {useEffect, useState} from "react";
import {createRoot} from "react-dom/client";
import {Activity, AudioLines, CircleCheck, CircleDot, Clock3, Play, Square, Trophy, ShieldCheck} from "lucide-react";

const api = () => window.pywebview.api;
const clock = seconds => [Math.floor(seconds / 60), seconds % 60].map(n => String(n).padStart(2, "0")).join(":");

function App() {
  const [data, setData] = useState(null);
  const [task, setTask] = useState("");
  const [minutes, setMinutes] = useState(25);
  const [now, setNow] = useState(Date.now());
  const [rows, setRows] = useState(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [discard, setDiscard] = useState(false);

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
      setTask(current.session?.task || current.task || "");
      setData(current);
    });
    const timer = setInterval(() => setNow(Date.now()), 500);
    const tracker = setInterval(async () => {
      const tracking = await api().tracking();
      setData(previous => previous && {...previous, tracking});
    }, 3000);
    return () => { clearInterval(timer); clearInterval(tracker); };
  }, []);

  if (!data) return <main>{notice || "Opening Attune…"}</main>;
  const {session, xp, tracking, recent} = data;
  const seconds = session ? Math.max(0, Math.ceil(session.deadline - now / 1000)) : minutes * 60;
  const progress = session ? 1 - seconds / (session.minutes * 60) : 0;

  function finish(confirm) {
    run(async () => {
      const result = await api().finish(session.id, confirm);
      setData(result);
      setDiscard(false);
      if (confirm) setNotice(`Session saved. +${session.minutes} XP${Math.floor(xp/100) < Math.floor(result.xp/100) ? " · Level up!" : ""}`);
    });
  }

  const showActivity = () => run(async () => setRows(await api().activities()));
  return <>
    <header>
      <strong><AudioLines size={28}/> Attune</strong>
      <nav>
        <button className={!rows ? "selected" : ""} onClick={() => setRows(null)}><CircleDot/> Focus</button>
        <button disabled={busy} className={rows ? "selected" : ""} onClick={showActivity}><Activity/> Activity</button>
      </nav>
      <button disabled={busy} title="Tracking records app names and window titles locally until stopped."
        onClick={() => {
          if (tracking || window.confirm("Record app names and window titles locally? Tracking continues until you stop it.")) {
            run(async () => setData(await api().toggle(!tracking)));
          }
        }}>
        {tracking ? <Square/> : <Play/>}{tracking ? "Stop tracking" : "Start tracking"}
      </button>
    </header>
    <main>
      {notice && <div role="status">{notice}</div>}
      {rows ? <section>
        <div className="line"><h2>Recent activity</h2><button disabled={busy} onClick={showActivity}>Refresh</button></div>
        <p>Tracking saves app names and window titles on this PC. Correcting a prediction never changes XP.</p>
        {!rows.length && <p>Start tracking and switch to another window for a few seconds to see it here.</p>}
        {rows.map(row => <article key={row.id}>
          <div className="line"><b>{row.app}</b><small>{new Date(row.start_time*1000).toLocaleString()}</small></div>
          <div>{row.title}</div>
          <small>{row.task_context || "No task"}</small>
          {row.prediction && <div className="controls">
            {["useful","neutral","distracting"].map(label => <button key={label} disabled={busy}
              className={row.prediction.label === label ? "selected" : ""}
              onClick={() => run(async () => setRows(await api().review(row.id, label)))}>{label}</button>)}
          </div>}
        </article>)}
      </section> : <div className="grid">
        <section className="timer">
          <h2>{session ? "Current focus" : "What are you working on?"}</h2>
          <input aria-label="Task" disabled={!!session || busy} placeholder="Give this session a goal" value={session?.task || task}
            onChange={event => setTask(event.target.value)}/>
          <div className="dial">
            <svg viewBox="0 0 240 240">
              <circle cx="120" cy="120" r="110"/>
              <circle className="elapsed" cx="120" cy="120" r="110" pathLength="100" strokeDasharray={`${progress*100} 100`}/>
            </svg>
            <div>{clock(seconds)}<small>{!session ? "Ready when you are" : seconds ? "Focusing" : "Time to check in"}</small></div>
          </div>
          {!session ? <>
            <div className="controls">{data.durations.map(n =>
              <button key={n} className={n===minutes ? "selected" : ""} onClick={() => setMinutes(n)}>{n} min</button>)}</div>
            <button className="primary" disabled={!task.trim() || busy}
              onClick={() => run(async () => setData(await api().start(task, minutes)))}><Play/> Start focus</button>
          </> : discard ? <>
            <p>Discard this session without saving XP?</p>
            <div className="controls"><button onClick={()=>setDiscard(false)}>Go back</button>
              <button disabled={busy} onClick={()=>finish(false)}>Discard</button></div>
          </> : <>
            {!seconds && <button className="primary" disabled={busy} onClick={()=>finish(true)}>
              <CircleCheck/> I focused · +{session.minutes} XP</button>}
            <button disabled={busy} onClick={()=>setDiscard(true)}>End without XP</button>
          </>}
        </section>
        <aside>
          <section>
            <div className="line"><Trophy color="#edc778"/><small>{xp} XP total</small></div>
            <h1>Level {1+Math.floor(xp/100)}</h1>
            <progress max="100" value={xp%100}/>
            <small>{100-xp%100} XP to the next level</small>
            <p>Earn 1 XP per minute when you confirm a finished session. Predictions never take points away.</p>
          </section>
          <section><h2>Completed sessions</h2>
            {!recent.length && <p>Your first confirmed session will appear here.</p>}
            {recent.map(([name, count], i) => <div key={i} className="line history">
              <Clock3/><span title={name}>{name}</span><small>+{count} XP</small></div>)}
          </section>
        </aside>
      </div>}
      <footer><ShieldCheck/> {tracking ? "Tracking apps and titles locally. Tracking continues when this window closes." : "Tracking is off. You can earn XP without it."}</footer>
    </main>
  </>;
}

window.addEventListener("pywebviewready", () => createRoot(document.getElementById("root")).render(<App/>), {once:true});
