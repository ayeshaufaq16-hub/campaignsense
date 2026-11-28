import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import demoData from "./demo.json";
import type { Analysis, Anomaly, Confidence, DayPoint, Finding } from "./types";

const API_URL = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";
const REPO_URL = "https://github.com/ayeshaufaq16-hub/campaignsense";
const demo = demoData as unknown as Analysis;

type MetricKey = "spend" | "cpa" | "roas" | "ctr_pct";
const METRICS: { key: MetricKey; label: string; fmt: (v: number) => string }[] = [
  { key: "spend", label: "Spend", fmt: (v) => `$${v.toLocaleString(undefined, { maximumFractionDigits: 0 })}` },
  { key: "cpa", label: "CPA", fmt: (v) => `$${v.toFixed(2)}` },
  { key: "roas", label: "ROAS", fmt: (v) => v.toFixed(2) },
  { key: "ctr_pct", label: "CTR %", fmt: (v) => `${v.toFixed(2)}%` },
];

function money(v: number) {
  return `$${v.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
}

function Card({ title, subtitle, children, right }: {
  title: string; subtitle?: string; children: React.ReactNode; right?: React.ReactNode;
}) {
  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold">{title}</h2>
          {subtitle && <p className="mt-0.5 text-sm text-slate-500 dark:text-slate-400">{subtitle}</p>}
        </div>
        {right}
      </div>
      {children}
    </section>
  );
}

const CONF_STYLE: Record<Confidence, string> = {
  high: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300",
  medium: "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-300",
  low: "bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200",
};

function Badge({ className, children }: { className: string; children: React.ReactNode }) {
  return <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${className}`}>{children}</span>;
}

function FindingCard({ f, evidence, onEvidence }: {
  f: Finding; evidence?: boolean; onEvidence: (id: string) => void;
}) {
  const removed = f.status === "removed";
  return (
    <article className={`rounded-xl border p-4 ${removed
      ? "border-rose-200 bg-rose-50 dark:border-rose-900 dark:bg-rose-950/40"
      : "border-slate-200 dark:border-slate-800"}`}>
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="font-medium">{f.title}</h3>
        {removed ? (
          <Badge className="bg-rose-200 text-rose-800 dark:bg-rose-900 dark:text-rose-200">removed: unsupported</Badge>
        ) : (
          <>
            <Badge className="bg-indigo-100 text-indigo-800 dark:bg-indigo-900/50 dark:text-indigo-300">✓ verified</Badge>
            <Badge className={CONF_STYLE[f.confidence] ?? CONF_STYLE.low}>{f.confidence} confidence</Badge>
          </>
        )}
      </div>
      <p className="mt-2 text-sm leading-relaxed">{f.claim}</p>
      {!removed && (
        <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
          <span className="font-medium">Action: </span>{f.action}
        </p>
      )}
      {f.confidence_note && <p className="mt-1 text-xs text-slate-500">{f.confidence_note}</p>}
      {f.problems && (
        <ul className="mt-2 list-disc pl-5 text-xs text-rose-700 dark:text-rose-300">
          {f.problems.map((p) => <li key={p}>{p}</li>)}
        </ul>
      )}
      {evidence !== false && f.evidence?.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5 text-xs">
          <span className="text-slate-500">Evidence:</span>
          {f.evidence.map((id) => (
            <button key={id} onClick={() => onEvidence(id)}
              className="rounded border border-slate-300 px-1.5 font-mono hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800">
              {id}
            </button>
          ))}
        </div>
      )}
    </article>
  );
}

function TrendChart({ data, anomalies }: { data: DayPoint[]; anomalies: Anomaly[] }) {
  const [metric, setMetric] = useState<MetricKey>("cpa");
  const m = METRICS.find((x) => x.key === metric)!;
  const marks = useMemo(
    () => [...new Set([...anomalies].sort((a, b) => b.score - a.score).slice(0, 10).map((a) => a.date))],
    [anomalies],
  );
  return (
    <Card title="Account trend" subtitle="Daily totals. Dashed lines mark days with the strongest ad-set anomalies."
      right={
        <div className="flex rounded-lg border border-slate-200 p-0.5 text-sm dark:border-slate-700">
          {METRICS.map((x) => (
            <button key={x.key} onClick={() => setMetric(x.key)}
              className={`rounded-md px-2.5 py-1 ${metric === x.key ? "bg-indigo-600 text-white" : "text-slate-600 dark:text-slate-300"}`}>
              {x.label}
            </button>
          ))}
        </div>
      }>
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ left: 4, right: 12, top: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="currentColor" strokeOpacity={0.1} />
            <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={40} stroke="currentColor" strokeOpacity={0.4} />
            <YAxis tick={{ fontSize: 11 }} width={56} tickFormatter={(v: number) => m.fmt(v)} stroke="currentColor" strokeOpacity={0.4} />
            <Tooltip formatter={(v: number) => [m.fmt(v), m.label]}
              contentStyle={{ borderRadius: 8, fontSize: 12, color: "#0f172a" }} />
            {marks.map((d) => <ReferenceLine key={d} x={d} stroke="#f43f5e" strokeDasharray="4 3" strokeOpacity={0.7} />)}
            <Line type="monotone" dataKey={metric} stroke="#4f46e5" strokeWidth={2} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}

function DriversCard({ d }: { d: Analysis["drivers"] }) {
  if (d.status !== "ok" || !d.factors) {
    return <Card title="What drives conversion rate"><p className="text-sm">Not enough data: {d.message}</p></Card>;
  }
  return (
    <Card title="What drives conversion rate"
      subtitle={`Gradient boosting + SHAP · holdout R² ${d.holdout_r2} · ${d.confidence} confidence`}>
      <div className="h-48">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={d.factors} layout="vertical" margin={{ left: 8, right: 24 }}>
            <XAxis type="number" unit="%" tick={{ fontSize: 11 }} stroke="currentColor" strokeOpacity={0.4} />
            <YAxis type="category" dataKey="factor" width={100} tick={{ fontSize: 12 }} stroke="currentColor" strokeOpacity={0.4} />
            <Tooltip formatter={(v: number) => [`${v}%`, "share of SHAP importance"]}
              contentStyle={{ borderRadius: 8, fontSize: 12, color: "#0f172a" }} />
            <Bar dataKey="share_pct" fill="#4f46e5" radius={[0, 4, 4, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <table className="mt-3 w-full text-sm">
        <thead className="text-left text-xs text-slate-500">
          <tr><th className="py-1">Level</th><th className="py-1 text-right">Effect on CVR (pts)</th></tr>
        </thead>
        <tbody>
          {d.levels?.slice(0, 6).map((l) => (
            <tr key={l.factor + l.level} className="border-t border-slate-100 dark:border-slate-800">
              <td className="py-1">{l.factor} = <span className="font-medium">{l.level}</span></td>
              <td className={`py-1 text-right font-mono ${l.mean_shap_cvr_pts >= 0 ? "text-emerald-600" : "text-rose-600"}`}>
                {l.mean_shap_cvr_pts > 0 ? "+" : ""}{l.mean_shap_cvr_pts}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

function AnomalyTable({ rows }: { rows: Anomaly[] }) {
  const top = [...rows].sort((a, b) => b.score - a.score).slice(0, 12);
  return (
    <Card title={`Anomalies (${rows.length})`} subtitle="Robust z-score vs the previous 28 days, per ad set. Strongest first.">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[560px] text-sm">
          <thead className="text-left text-xs text-slate-500">
            <tr>{["Date", "Ad set", "Metric", "Value", "Expected", "Change", "Score"].map((h) => <th key={h} className="py-1 pr-3">{h}</th>)}</tr>
          </thead>
          <tbody>
            {top.map((a) => (
              <tr key={a.ad_set + a.date} className="border-t border-slate-100 dark:border-slate-800">
                <td className="py-1.5 pr-3 font-mono text-xs">{a.date}</td>
                <td className="pr-3">{a.ad_set}</td>
                <td className="pr-3 uppercase">{a.metric}</td>
                <td className="pr-3 font-mono">{a.value}</td>
                <td className="pr-3 font-mono text-slate-500">{a.expected}</td>
                <td className={`pr-3 font-mono ${a.direction === "spike" ? "text-amber-600" : "text-rose-600"}`}>
                  {a.pct_change !== null ? `${a.pct_change > 0 ? "+" : ""}${a.pct_change}%` : "-"}
                </td>
                <td className="font-mono">{a.score}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export default function App() {
  const [data, setData] = useState<Analysis>(demo);
  const [isDemo, setIsDemo] = useState(true);
  const [useLlm, setUseLlm] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [evidenceId, setEvidenceId] = useState<string | null>(null);
  const [showRemoved, setShowRemoved] = useState(false);

  const totals = useMemo(() => {
    const t = data.timeseries.reduce(
      (acc, d) => ({ spend: acc.spend + d.spend, conv: acc.conv + d.conversions, rev: acc.rev + d.revenue }),
      { spend: 0, conv: 0, rev: 0 },
    );
    return { ...t, cpa: t.conv ? t.spend / t.conv : 0, roas: t.spend ? t.rev / t.spend : 0 };
  }, [data]);

  async function upload(file: File) {
    if (!API_URL) {
      setError("Uploads need the backend, which isn't configured for this deployment. The demo data still works.");
      return;
    }
    setBusy(true);
    setError(null);
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch(`${API_URL}/api/analyze?use_llm=${useLlm}`, { method: "POST", body: form });
      const body = await res.json();
      if (!res.ok) {
        const detail = body.detail;
        setError(typeof detail === "string" ? detail : (detail?.errors ?? []).join(" "));
        return;
      }
      setData(body as Analysis);
      setIsDemo(false);
    } catch {
      setError("Could not reach the backend. On the free tier it sleeps when idle: wait about 50 seconds and try again.");
    } finally {
      setBusy(false);
    }
  }

  const r = data.report;
  const g = r.grounding;
  const ev = evidenceId ? r.evidence[evidenceId] : null;

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Campaign<span className="text-indigo-600">Sense</span>
          </h1>
          <p className="mt-1 max-w-xl text-sm text-slate-600 dark:text-slate-400">
            An AI analyst for ad campaign exports. It finds what changed, explains why with SHAP,
            and writes a report in which every number is checked against tool outputs.
          </p>
        </div>
        <a href={REPO_URL} target="_blank" rel="noreferrer"
          className="text-sm text-indigo-600 hover:underline dark:text-indigo-400">Source & evaluation →</a>
      </header>

      <section className="mb-6 flex flex-wrap items-center gap-3 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <label className={`cursor-pointer rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 ${busy ? "opacity-60" : ""}`}>
          {busy ? "Analysing…" : "Upload CSV"}
          <input type="file" accept=".csv,text/csv" className="hidden" disabled={busy}
            onChange={(e) => { const f = e.target.files?.[0]; if (f) void upload(f); e.target.value = ""; }} />
        </label>
        <button onClick={() => { setData(demo); setIsDemo(true); setError(null); }}
          className="rounded-lg border border-slate-300 px-4 py-2 text-sm hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">
          Load demo data
        </button>
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} />
          Use LLM writer (if the server has a key)
        </label>
        <span className="ml-auto text-xs text-slate-500">
          {isDemo ? "Demo: synthetic Meta-style export (cached, works offline)" : `Your file: ${data.rows} rows, ${data.source_format} format`}
        </span>
        <a href="/sample_meta_export.csv" download className="text-xs text-indigo-600 hover:underline dark:text-indigo-400">
          Download sample CSV
        </a>
      </section>

      {error && <div className="mb-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">{error}</div>}
      {r.llm_error && <div className="mb-4 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">LLM unavailable ({r.llm_error}). Showing the offline report instead.</div>}
      {data.warnings.length > 0 && (
        <div className="mb-4 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
          {data.warnings.map((w) => <div key={w}>⚠ {w}</div>)}
        </div>
      )}

      <div className="mb-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[
          ["Spend", money(totals.spend)],
          ["Conversions", totals.conv.toLocaleString()],
          ["CPA", `$${totals.cpa.toFixed(2)}`],
          ["ROAS", totals.roas.toFixed(2)],
        ].map(([k, v]) => (
          <div key={k} className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-xs uppercase tracking-wide text-slate-500">{k}</div>
            <div className="mt-1 text-xl font-semibold">{v}</div>
          </div>
        ))}
      </div>

      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-6 lg:col-span-3">
          <Card title="Analyst report"
            subtitle={`Written by: ${r.writer === "offline" ? "offline template writer (no LLM)" : r.writer} · ${g.supported}/${g.numeric_and_entity_claims} claims grounded · ${g.findings_kept}/${g.findings_in} findings kept`}>
            <p className="mb-4 text-sm text-slate-600 dark:text-slate-300">{r.summary}</p>
            <div className="space-y-3">
              {r.findings.map((f, i) => <FindingCard key={i} f={f} onEvidence={setEvidenceId} />)}
            </div>
            {r.removed_findings.length > 0 && (
              <div className="mt-4">
                <button onClick={() => setShowRemoved(!showRemoved)} className="text-sm text-rose-700 hover:underline dark:text-rose-300">
                  {showRemoved ? "Hide" : "Show"} {r.removed_findings.length} finding(s) removed by the validator
                </button>
                {showRemoved && (
                  <div className="mt-3 space-y-3">
                    {r.removed_findings.map((f, i) => <FindingCard key={i} f={f} evidence={false} onEvidence={setEvidenceId} />)}
                  </div>
                )}
              </div>
            )}
          </Card>
          <TrendChart data={data.timeseries} anomalies={data.anomalies} />
        </div>
        <div className="space-y-6 lg:col-span-2">
          <DriversCard d={data.drivers} />
          <Card title="How the report is checked">
            <ol className="list-decimal space-y-1.5 pl-5 text-sm text-slate-600 dark:text-slate-300">
              <li>The agent can only learn facts by calling tools (summaries, anomalies, drivers, segments).</li>
              <li>Each tool result is stored with an evidence ID.</li>
              <li>The validator pulls every number and ad set name out of each finding and looks for it in the evidence that finding cites.</li>
              <li>Findings with anything unsupported are removed and shown separately. Thin data lowers the confidence.</li>
            </ol>
          </Card>
        </div>
      </div>

      <div className="mt-6"><AnomalyTable rows={data.anomalies} /></div>

      {ev && (
        <div className="fixed inset-0 z-10 flex items-center justify-center bg-black/40 p-4" onClick={() => setEvidenceId(null)}>
          <div className="max-h-[80vh] w-full max-w-2xl overflow-auto rounded-2xl bg-white p-5 dark:bg-slate-900" onClick={(e) => e.stopPropagation()}>
            <div className="mb-3 flex items-center justify-between">
              <h3 className="font-semibold">Evidence {evidenceId}: <span className="font-mono">{ev.tool}</span></h3>
              <button onClick={() => setEvidenceId(null)} className="text-sm text-slate-500">Close ✕</button>
            </div>
            <pre className="overflow-x-auto rounded-lg bg-slate-100 p-3 text-xs dark:bg-slate-800">{JSON.stringify(ev, null, 2)}</pre>
          </div>
        </div>
      )}

      <footer className="mt-10 text-center text-xs text-slate-500">
        Synthetic data only, no real client data. Built by Ayesha Ufaq ·{" "}
        <a href={REPO_URL} className="hover:underline">GitHub</a>
      </footer>
    </div>
  );
}
