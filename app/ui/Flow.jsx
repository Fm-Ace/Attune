// Follow one illustrative activity without opening the user's database
import React, { useState } from "react";
import {
  Monitor,
  Target,
  Database,
  Network,
  ScanText,
  Tag,
  Clock3,
  PencilLine,
  ChartColumn,
  Layers,
  CalendarDays,
  EyeOff,
  ListChecks,
  FlaskConical,
  ShieldCheck,
  Undo2,
  ArrowLeft,
  ArrowRight,
} from "lucide-react";

function chapters(trip) {
  const goal = trip ? "Plan a trip" : "Pay bills";
  const label = trip ? "Useful" : "Distracting";
  const minutes = trip ? "12 min useful" : "12 min distracting";
  return [
    {
      name: "Tracking & ML",
      edges: [
        [0, 2],
        [1, 2],
        [2, 3],
        [2, 4],
        [3, 5],
        [4, 5],
      ],
      nodes: [
        [
          Monitor,
          "Active window",
          "A weekend in Rome",
          "Windows reports the foreground app and window title. Attune checks twice a second. If a change lasts three seconds, the log counts it from the first observation. A quick switch back creates no extra row.",
        ],
        [
          Target,
          "Your goal",
          goal,
          "The same YouTube video could help you plan a trip or distract you from paying bills. Change the goal above to see the difference. A lasting goal change can start a new record even if the window stays open.",
        ],
        [
          Database,
          "Local record",
          "SQLite · 12 min",
          "The tracker saves the app, title, time and goal together on your PC. It sends a record ID to a separate worker. If you change goals before a suggestion arrives, the worker still reads the original goal.",
        ],
        [
          Network,
          "Similarity",
          "Separate encodings",
          "One model encodes the title and goal separately as lists of numbers. Their similarity is one clue. A video about Rome and a travel goal can be related even without sharing a word.",
        ],
        [
          ScanText,
          "Pair scoring",
          "Joint encoding",
          "A second model reads the goal and title together. This gives the scorer a second view of their relationship. The two paths show complementary signals from the same activity.",
        ],
        [
          Tag,
          "Suggestion",
          label,
          "A learned scoring layer combines signals from both models. Navigation rules can return Neutral. Missing goals or blank titles leave the record unlabeled. The labels here illustrate the logic and do not run inference.",
        ],
      ],
    },
    {
      name: "Time & insights",
      edges: [
        [0, 2],
        [1, 2],
        [2, 3],
        [2, 4],
        [3, 5],
        [4, 5],
      ],
      nodes: [
        [
          Clock3,
          "Activity log",
          "12 min active",
          "After two minutes without input, activity normally counts as idle. Supported foreground playback is an exception. While tracking, the open record periodically gets a new timestamp so time can appear before you switch windows.",
        ],
        [
          PencilLine,
          "Review",
          label,
          "A correction in Activity takes priority over a prediction. A pending blind review hides the answer. Time without a visible label stays separate from useful time.",
        ],
        [
          CalendarDays,
          "Daily totals",
          minutes,
          "Attune excludes idle time and splits records at local midnight. Only useful time counts as focused. This example contributes 12 active minutes either way.",
        ],
        [
          ChartColumn,
          "Overview",
          trip ? "+12 min focused" : "+0 min focused",
          "Compare the seven days through today with the preceding seven. The full bar is active time. The colored part is useful time. Today is still in progress.",
        ],
        [
          Layers,
          "Insights",
          "YouTube · 12 min",
          "Each active interval also contributes to app and goal rankings. The video contributes 12 minutes to YouTube even when it is marked distracting.",
        ],
        [
          Target,
          "Your takeaway",
          goal,
          trip
            ? "These 12 minutes supported the trip. The title still cannot tell whether you were paying attention. Review the label if you know the activity served a different purpose."
            : "The same 12 minutes are still recorded, but they add nothing to focused time. You can decide whether to return to the bills or change the goal.",
        ],
      ],
    },
    {
      name: "Personalization",
      edges: [
        [0, 1],
        [0, 2],
        [2, 3],
        [3, 4],
        [4, 5],
      ],
      nodes: [
        [
          PencilLine,
          "Your correction",
          "Activity review",
          "A review is a decision you make. It can help immediately through exact matching. Training a broader personal model is a separate choice and starts off.",
        ],
        [
          Undo2,
          "Exact match",
          "Reuse your label",
          "A later prediction can reuse the latest correction for the same app, title and goal. A different goal is a different context. This path does not require retraining.",
        ],
        [
          EyeOff,
          "Blind reviews",
          "Optional · off",
          "With training enabled, Attune can sample new contexts and ask for your answer before showing its prediction. Repeated examples do not count as independent evidence.",
        ],
        [
          ListChecks,
          "Eligible data",
          "60+ reviews",
          "At least five days of reviews and sufficient coverage are required. The minimum split is 24 examples to fit, 12 to calibrate confidence and 24 to evaluate. Meeting the count alone is insufficient.",
        ],
        [
          FlaskConical,
          "Local trial",
          "7+ days · 24 answers",
          "A candidate that passes evaluation must still run in the background for at least seven days and collect at least 24 fresh blind answers. Its predictions can be compared before it affects the labels you see.",
        ],
        [
          ShieldCheck,
          "Activation",
          "Validation required",
          "Automatic activation starts off. A candidate has to meet the validation rules before it can replace the active model. The training controls also let you roll back to the previous model.",
        ],
      ],
    },
  ];
}

// Positions are percentages of the same canvas used for the SVG connections
const split = [
  [12, 26],
  [12, 74],
  [37, 50],
  [63, 26],
  [63, 74],
  [88, 50],
];
const learning = [
  [12, 50],
  [37, 26],
  [37, 74],
  [63, 74],
  [63, 26],
  [88, 26],
];
function route([x, y], [u, v]) {
  if (x === u) return `M${x} ${y - 15} V${v + 15}`;
  const mid = (x + u) / 2;
  return `M${x + 9.5} ${y} C${mid} ${y} ${mid} ${v} ${u - 9.5} ${v}`;
}
export default function Flow() {
  const [chapter, go] = useState(0);
  const [step, inspect] = useState(0);
  const [trip, setTrip] = useState(true);
  const pages = chapters(trip);
  const { nodes, edges } = pages[chapter];
  const layout = chapter === 2 ? learning : split;
  const [Icon, title, , description] = nodes[step];
  function open(index) {
    go(index);
    inspect(0);
  }
  function move(direction) {
    const index = step + direction;
    if (index >= nodes.length) {
      if (chapter === 2) setTrip(true);
      open((chapter + 1) % pages.length);
    } else if (index < 0) {
      go(chapter - 1);
      inspect(5);
    } else inspect(index);
  }
  return (
    <div className="flow">
      <div className="flowTop">
        <h1>How Attune works</h1>
        <div className="flowGoals" role="group" aria-label="Illustrative goal">
          {["Plan a trip", "Pay bills"].map((name, i) => (
            <button
              key={name}
              disabled={chapter === 2}
              aria-pressed={trip === (i === 0)}
              onClick={() => {
                setTrip(!i);
                inspect(chapter === 0 ? 5 : 2);
              }}
            >
              {name}
            </button>
          ))}
        </div>
      </div>
      <div className="flowTabs">
        {pages.map(({ name }, i) => (
          <button key={name} onClick={() => open(i)} aria-pressed={chapter === i}>
            <span aria-hidden="true">0{i + 1}</span>
            {name}
          </button>
        ))}
      </div>
      <div className="flowCanvas">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {edges.map(([a, b]) => (
            <g key={a + "-" + b} className={a === step || b === step ? "lit" : ""}>
              <path d={route(layout[a], layout[b])} />
              <path className="pulseLine" d={route(layout[a], layout[b])} />
            </g>
          ))}
        </svg>
        {nodes.map(([Symbol, name, caption], i) => (
          <button
            key={name}
            aria-label={name}
            className="flowNode"
            style={{ left: layout[i][0] + "%", top: layout[i][1] + "%" }}
            aria-pressed={i === step}
            onClick={() => inspect(i)}
          >
            <span>
              <Symbol />
              <small>0{i + 1}</small>
            </span>
            <b>{name}</b>
            <em>{caption}</em>
          </button>
        ))}
        <small className="flowNote">Illustrative example · Select a step to explore</small>
      </div>
      <section className="flowDetail" aria-live="polite">
        <div>
          <h2>
            <Icon />
            {title}
          </h2>
          <p>{description}</p>
        </div>
        <div className="flowNav">
          <button aria-label="Previous step" disabled={!chapter && !step} onClick={() => move(-1)}>
            <ArrowLeft />
          </button>
          <button onClick={() => move(1)}>
            {step !== 5 ? "Next step" : chapter === 2 ? "Restart" : "Next chapter"}
            <ArrowRight />
          </button>
        </div>
      </section>
    </div>
  );
}
