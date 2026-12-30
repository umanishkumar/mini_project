import { useEffect, useState } from 'react'
import { api } from '../api.js'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  DollarSign,
  Play,
  RefreshCw,
  ShieldAlert,
  Square,
  Terminal,
} from 'lucide-react'

const TASK_LABELS = {
  sentiment: ['positive', 'neutral', 'negative'],
  category: ['educational', 'promotional', 'entertainment', 'opinion_review', 'personal_story'],
  format: ['unboxing', 'tutorial', 'comparison', 'demonstration', 'talking_head_review', 'reaction', 'vlog_storytelling', 'other'],
  hook: ['question', 'bold_claim', 'story', 'how_to', 'list_number', 'curiosity_teaser', 'challenge_pov', 'other'],
}

export default function AdminPipelinePage() {
  const [data, setData] = useState(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState('')
  const [msg, setMsg] = useState('')
  const [reviewChoices, setReviewChoices] = useState({})
  const [reviewTaskFilter, setReviewTaskFilter] = useState('all')

  async function loadOverview() {
    try {
      const res = await api.getAdminPipelineOverview()
      setData(res)
      setErr('')
    } catch (e) {
      setErr(e.message || 'Failed to load admin pipeline overview (admin access required).')
    }
  }

  useEffect(() => {
    loadOverview()
    const id = setInterval(loadOverview, 5000)
    return () => clearInterval(id)
  }, [])

  async function handleStart() {
    setBusy('start')
    setMsg('')
    try {
      await api.startAdminPipeline()
      setMsg('Pipeline started.')
      await loadOverview()
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy('')
    }
  }

  async function handleStop() {
    setBusy('stop')
    setMsg('')
    try {
      await api.stopAdminPipeline()
      setMsg('Pipeline stop requested.')
      await loadOverview()
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy('')
    }
  }

  async function handleRunSlot() {
    setBusy('slot')
    setMsg('')
    try {
      const res = await api.runAdminPipelineSlot()
      setMsg(`Ran one slot for domain: ${res?.result?.domain || 'ok'}`)
      await loadOverview()
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy('')
    }
  }

  async function handleForceRetrain(task) {
    if (!window.confirm(`Force retrain '${task}' model now? This will train a challenger and evaluate it on the real gold set.`)) {
      return
    }
    setBusy(`retrain-${task}`)
    setMsg('')
    try {
      const res = await api.forceAdminRetrain(task)
      setMsg(`Retrain '${task}': ${res?.result?.status || 'done'}`)
      await loadOverview()
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy('')
    }
  }

  async function handleVerifyItem(item) {
    const label = reviewChoices[item.id] || item.model_label || item.predicted_label || (TASK_LABELS[item.task] || [])[0] || ''
    if (!label) return
    setBusy(`review-${item.id}`)
    try {
      const res = await api.resolveAdminReview(item.id, label)
      setMsg(`Verified item (${res.status})${res.added_to_real_gold ? ' + added to real gold CSV' : ''}.`)
      await loadOverview()
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy('')
    }
  }

  async function handleDismissItem(item) {
    setBusy(`review-${item.id}`)
    try {
      await api.dismissAdminReview(item.id)
      await loadOverview()
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy('')
    }
  }

  if (err && !data) {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-rose-800">
        <div className="flex items-center gap-2 font-semibold">
          <ShieldAlert size={18} />
          Admin Pipeline Access Error
        </div>
        <p className="mt-2 text-sm">{err}</p>
      </div>
    )
  }

  if (!data) {
    return <div className="p-6 text-sm text-slate-500">Loading admin pipeline dashboard...</div>
  }

  const { pipeline, categories, budget, models, stage_checks, safe_predict_stats, sentiment_status, drift, promotion_history, synthetic_ratio_experiment, review_queue } = data

  return (
    <div className="space-y-6 pb-10">
      {/* Header & Controls */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
              Admin-Only Live Data &amp; Training Monitor (Auto-refreshes every 5s)
            </div>
            <h1 className="text-xl font-bold text-slate-900 mt-1 flex items-center gap-2">
              <Activity size={20} className="text-indigo-600" />
              Live Pipeline Status:{' '}
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-semibold uppercase ${
                  pipeline.status === 'running'
                    ? 'bg-emerald-100 text-emerald-800'
                    : pipeline.status === 'error'
                      ? 'bg-rose-100 text-rose-800'
                      : 'bg-slate-100 text-slate-700'
                }`}
              >
                {pipeline.status}
              </span>
            </h1>
            <p className="text-xs text-slate-600 mt-1">
              Stage: <strong>{pipeline.stage}</strong> &middot; Domain: <strong>{pipeline.current_domain || '—'}</strong> &middot;
              Slot left: <strong>{pipeline.slot_time_left_sec}s</strong> &middot; Uptime: <strong>{pipeline.uptime_sec}s</strong> &middot;
              Slots completed: <strong>{pipeline.slots_completed}</strong>
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleStart}
              disabled={busy !== '' || pipeline.status === 'running'}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
            >
              <Play size={14} /> Start Pipeline
            </button>
            <button
              type="button"
              onClick={handleStop}
              disabled={busy !== '' || pipeline.status !== 'running'}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
            >
              <Square size={14} /> Stop Pipeline
            </button>
            <button
              type="button"
              onClick={handleRunSlot}
              disabled={busy !== ''}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              <RefreshCw size={14} className={busy === 'slot' ? 'animate-spin' : ''} /> Run One Slot Now
            </button>
          </div>
        </div>

        {pipeline.last_error && (
          <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
            Last error: {pipeline.last_error}
          </div>
        )}
        {msg && (
          <div className="mt-3 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs text-indigo-800">
            {msg}
          </div>
        )}
        {err && (
          <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
            {err}
          </div>
        )}
      </div>

      {/* Apify Budget Governor */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <DollarSign size={18} className="text-emerald-600" />
            Apify Free-Tier Budget Governor
          </h2>
          <span className="text-xs text-slate-500">
            Reset date: <strong>{budget.reset_date ? String(budget.reset_date).slice(0, 10) : 'End of cycle'}</strong> ({budget.days_left}d left)
          </span>
        </div>

        {budget.exhausted && (
          <div className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm font-semibold text-rose-800 flex items-center gap-2">
            <AlertTriangle size={18} />
            {budget.banner || 'BUDGET EXHAUSTED'}
          </div>
        )}
        {!budget.exhausted && budget.warning_80_pct && (
          <div className="rounded-xl border border-amber-300 bg-amber-50 p-3 text-sm font-semibold text-amber-800 flex items-center gap-2">
            <AlertTriangle size={18} />
            Warning: Apify spend has reached {budget.pct_of_cap}% of your ${budget.cap_usd.toFixed(2)} safety cap!
          </div>
        )}

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5 text-xs">
          <div className="rounded-xl bg-slate-50 p-3">
            <div className="text-slate-500">Spent / Safety Cap / Free Plan</div>
            <div className="mt-1 text-sm font-bold text-slate-900">
              ${budget.spent_usd.toFixed(3)} / ${budget.cap_usd.toFixed(2)} / ${budget.free_plan_usd.toFixed(2)}
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-3">
            <div className="text-slate-500">Items Fetched (Ledger)</div>
            <div className="mt-1 text-sm font-bold text-slate-900">{budget.total_items_fetched}</div>
          </div>
          <div className="rounded-xl bg-slate-50 p-3">
            <div className="text-slate-500">Measured Cost / 1,000 Items</div>
            <div className="mt-1 text-sm font-bold text-slate-900">
              {budget.cost_per_1000_items_usd !== null ? `$${budget.cost_per_1000_items_usd.toFixed(2)}` : 'Unmeasured (0 runs)'}
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-3">
            <div className="text-slate-500">Projected Days Until Exhausted</div>
            <div className="mt-1 text-sm font-bold text-slate-900">
              {budget.projected_days_until_exhausted !== null ? `${budget.projected_days_until_exhausted}d` : '—'}
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-3">
            <div className="text-slate-500">Est. Posts / Category / Month</div>
            <div className="mt-1 text-sm font-bold text-slate-900">
              {budget.measured_posts_per_category_month !== null ? budget.measured_posts_per_category_month : '—'}
            </div>
          </div>
        </div>
      </div>

      {/* Per-Stage Check 1 / Check 2 Pass Rates */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <CheckCircle2 size={18} className="text-emerald-600" />
            Workflow Quality Rechecks (Check 1 &amp; Check 2 Pass Rates)
          </h2>
          {sentiment_status && sentiment_status !== 'active' && (
            <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-semibold text-amber-800">
              {sentiment_status}
            </span>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3">Stage</th>
                <th className="py-2 pr-3">Check 1 Pass Rate</th>
                <th className="py-2 pr-3">Check 2 Pass Rate</th>
                <th className="py-2 pr-3">Quarantined</th>
                <th className="py-2 pr-3">Suspicious Runs</th>
                <th className="py-2 pr-3">Fallbacks</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {Object.entries(stage_checks || {}).map(([stage, sc]) => (
                <tr key={stage}>
                  <td className="py-2 pr-3 font-semibold text-slate-800">{stage}</td>
                  <td className="py-2 pr-3">
                    {sc.check1_pass_rate_pct !== null && sc.check1_pass_rate_pct !== undefined
                      ? `${sc.check1_pass_rate_pct}% (${sc.check1_passed}/${sc.check1_total})`
                      : 'unavailable'}
                  </td>
                  <td className="py-2 pr-3">
                    {sc.check2_pass_rate_pct !== null && sc.check2_pass_rate_pct !== undefined
                      ? `${sc.check2_pass_rate_pct}% (${sc.check2_passed}/${sc.check2_total})`
                      : 'unavailable'}
                  </td>
                  <td className="py-2 pr-3">{sc.quarantined || 0}</td>
                  <td className="py-2 pr-3">{sc.suspicious_runs || 0}</td>
                  <td className="py-2 pr-3">{sc.fallback_count || 0}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Stage 3 Safe Predict: Fallback & Disagreement Rates */}
        {safe_predict_stats && (
          <div className="pt-2 border-t border-slate-100">
            <div className="text-xs font-semibold text-slate-700 mb-2">
              Stage 3 Classifier Safety (Fallback &amp; 5% Groq Disagreement Rates — warns above 30%)
            </div>
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4 text-xs">
              {Object.entries(safe_predict_stats).map(([task, sp]) => (
                <div
                  key={task}
                  className={`rounded-xl border p-3 ${
                    sp.warning ? 'border-rose-300 bg-rose-50 text-rose-900' : 'border-slate-200 bg-slate-50 text-slate-800'
                  }`}
                >
                  <div className="flex items-center justify-between font-bold uppercase">
                    <span>{task}</span>
                    {sp.warning && (
                      <span className="rounded bg-rose-200 px-1.5 py-0.5 text-[10px] font-bold text-rose-900">
                        WARNING &gt;30%
                      </span>
                    )}
                  </div>
                  <div className="mt-1">Fallback rate: <strong>{sp.fallback_rate_pct}%</strong></div>
                  <div>
                    Disagreement rate:{' '}
                    <strong>
                      {sp.disagreement_rate_pct !== null && sp.disagreement_rate_pct !== undefined
                        ? `${sp.disagreement_rate_pct}% (n=${sp.disagreement_sampled})`
                        : 'not sampled yet'}
                    </strong>
                  </div>
                  <div className="text-[11px] text-slate-500">Total predictions: {sp.total_predictions}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Per-Category (5 Domains) Post Breakdown */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
          <Database size={18} className="text-indigo-600" />
          Per-Category Data &amp; Segregation Breakdown (5 Domains)
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3">Domain</th>
                <th className="py-2 pr-3">Raw / Proc / Unique</th>
                <th className="py-2 pr-3">Dupes Skipped</th>
                <th className="py-2 pr-3">Today / 7d</th>
                <th className="py-2 pr-3">Labelled / Unlabelled</th>
                <th className="py-2 pr-3">Pseudo / Human</th>
                <th className="py-2 pr-3">Content Category Segregation</th>
                <th className="py-2 pr-3">Last Collected (Err%)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {categories.map((c) => (
                <tr key={c.domain}>
                  <td className="py-2.5 pr-3 font-semibold text-slate-800">{c.display_name}</td>
                  <td className="py-2.5 pr-3">{c.raw_posts} / {c.processed_posts} / {c.unique_posts}</td>
                  <td className="py-2.5 pr-3">{c.duplicates_skipped}</td>
                  <td className="py-2.5 pr-3">{c.added_today} / {c.added_this_week}</td>
                  <td className="py-2.5 pr-3">{c.labelled} / {c.unlabelled}</td>
                  <td className="py-2.5 pr-3">{c.pseudo_labelled} / {c.human_verified}</td>
                  <td className="py-2.5 pr-3">
                    {Object.entries(c.category_segregation || {}).map(([k, v]) => (
                      <span key={k} className="mr-1.5 inline-block rounded bg-slate-100 px-1.5 py-0.5 text-[11px]">
                        {k}: {v}
                      </span>
                    ))}
                  </td>
                  <td className="py-2.5 pr-3 text-slate-500">
                    {c.last_collected_at ? new Date(c.last_collected_at).toLocaleString() : 'Never'} ({c.collection_error_rate_pct}%)
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Models: REAL-GOLD vs SYNTHETIC (strictly separated) */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <Cpu size={18} className="text-indigo-600" />
            ML Models: REAL-GOLD vs SYNTHETIC Evaluation
          </h2>
          <span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${drift?.drift_alert ? 'bg-amber-100 text-amber-800' : 'bg-emerald-100 text-emerald-800'}`}>
            Drift: {drift?.drift_alert ? 'ALERT' : 'Normal'}
          </span>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {Object.entries(models).map(([task, m]) => {
            const pct = Math.min(100, Math.round(((m.new_verified_since_last_train || 0) / (m.retrain_threshold || 200)) * 100))
            return (
              <div key={task} className="rounded-xl border border-slate-200 p-4 space-y-2.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-bold uppercase text-slate-900">{task} (v{m.version})</span>
                  <button
                    type="button"
                    onClick={() => handleForceRetrain(task)}
                    disabled={busy !== ''}
                    className="rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
                  >
                    Force Retrain
                  </button>
                </div>

                {/* REAL-GOLD Block */}
                <div className="rounded-lg bg-emerald-50/70 border border-emerald-200 p-2.5">
                  <div className="font-semibold text-emerald-900">REAL-GOLD Macro-F1 (95% CI)</div>
                  <div className="text-sm font-bold text-emerald-800 mt-0.5">{m.real_gold_macro_f1_display}</div>
                </div>

                {/* SYNTHETIC Block (separate & clearly labelled) */}
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                  <div className="font-semibold text-slate-600">{m.synthetic_eval?.label}</div>
                  <div className="mt-0.5 text-slate-700">
                    Macro-F1: <strong>{m.synthetic_eval?.macro_f1 ?? '—'}</strong> &middot;
                    Accuracy: <strong>{m.synthetic_eval?.accuracy ?? '—'}</strong> &middot;
                    Train/Gold: {m.synthetic_eval?.train_size ?? '—'} / {m.synthetic_eval?.gold_size ?? '—'}
                  </div>
                </div>

                {/* Progress bar toward next retrain */}
                <div>
                  <div className="flex justify-between text-[11px] text-slate-600 mb-1">
                    <span>Verified rows until next training ({m.new_verified_since_last_train} / {m.retrain_threshold})</span>
                    <span>{m.rows_needed_until_next_train} needed</span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
                    <div className="h-full bg-indigo-600" style={{ width: `${pct}%` }} />
                  </div>
                </div>

                <div className="text-[11px] text-slate-500">
                  Last train: {m.last_train_time ? new Date(m.last_train_time).toLocaleString() : '—'} &middot;
                  Last promote: {m.last_promote_time ? new Date(m.last_promote_time).toLocaleString() : 'Never'} &middot;
                  Rows used: {m.rows_used_in_last_train ?? '—'}
                </div>
              </div>
            )
          })}
        </div>

        {/* Synthetic Ratio Experiment Chart */}
        {synthetic_ratio_experiment && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-2 text-xs">
            <div className="font-semibold text-slate-800">
              Synthetic Data Ratio Experiment (Real-Gold Macro-F1 vs Synthetic Share)
            </div>
            <div className="grid gap-2 md:grid-cols-4">
              {Object.entries(synthetic_ratio_experiment.tasks || {}).map(([t, info]) => (
                <div key={t} className="rounded-lg bg-white border border-slate-200 p-2.5">
                  <div className="font-bold uppercase text-slate-700">{t}</div>
                  {info.skipped ? (
                    <div className="text-slate-500 mt-1">{info.reason}</div>
                  ) : (
                    <div className="mt-1 space-y-1">
                      <div>Recommended cap: <strong>{info.best_synthetic_share_pct}%</strong></div>
                      {(info.shares || []).map((s) => (
                        <div key={s.synthetic_share_pct} className="flex justify-between">
                          <span>{s.synthetic_share_pct}% synth:</span>
                          <span>
                            real={s.real_gold_macro_f1} (gap={s.train_minus_real_gap})
                            {s.overfit_warning && <strong className="text-rose-600 ml-1">!</strong>}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Promotion History Table */}
        {promotion_history?.length > 0 && (
          <div className="overflow-x-auto">
            <div className="text-xs font-semibold text-slate-700 mb-1">Promotion History</div>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-1.5 pr-3">Task</th>
                  <th className="py-1.5 pr-3">Promoted At</th>
                  <th className="py-1.5 pr-3">Champion F1</th>
                  <th className="py-1.5 pr-3">Challenger F1</th>
                  <th className="py-1.5 pr-3">Real Gold Rows</th>
                </tr>
              </thead>
              <tbody>
                {promotion_history.map((p, idx) => (
                  <tr key={idx} className="border-b border-slate-100">
                    <td className="py-1.5 pr-3 font-semibold">{p.task}</td>
                    <td className="py-1.5 pr-3">{new Date(p.promoted_at).toLocaleString()}</td>
                    <td className="py-1.5 pr-3">{p.champion_macro_f1}</td>
                    <td className="py-1.5 pr-3 text-emerald-700 font-semibold">{p.challenger_macro_f1}</td>
                    <td className="py-1.5 pr-3">{p.real_gold_rows}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Human Review Queue */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <CheckCircle2 size={18} className="text-indigo-600" />
            Human Review Queue ({review_queue.pending_count} pending)
          </h2>
          <select
            value={reviewTaskFilter}
            onChange={(e) => setReviewTaskFilter(e.target.value)}
            className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
          >
            <option value="all">All tasks</option>
            <option value="category">category</option>
            <option value="format">format</option>
            <option value="hook">hook</option>
            <option value="sentiment">sentiment</option>
          </select>
        </div>
        {review_queue.items.length === 0 ? (
          <p className="text-xs text-slate-500">No pending items in review queue.</p>
        ) : (
          <div className="space-y-2">
            {review_queue.items
              .filter((item) => reviewTaskFilter === 'all' || item.task === reviewTaskFilter)
              .slice(0, 10)
              .map((item) => {
              const opts = TASK_LABELS[item.task] || TASK_LABELS.category
              const predLabel = item.model_label || item.predicted_label || opts[0]
              const selected = reviewChoices[item.id] || predLabel
              return (
                <div key={item.id} className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 p-3 text-xs">
                  <div className="flex-1 min-w-[240px]">
                    <div className="text-[11px] text-slate-500">
                      Task: <strong>{item.task}</strong> &middot; Domain: <strong>{item.domain}</strong> &middot; Pred: <strong>{predLabel}</strong> ({item.confidence})
                    </div>
                    <div className="mt-1 text-slate-800 line-clamp-2">{item.text}</div>
                  </div>
                  <div className="flex items-center gap-2">
                    <select
                      value={selected}
                      onChange={(e) => setReviewChoices((prev) => ({ ...prev, [item.id]: e.target.value }))}
                      className="rounded-lg border border-slate-300 px-2 py-1 text-xs"
                    >
                      {opts.map((o) => (
                        <option key={o} value={o}>{o}</option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={() => handleVerifyItem(item)}
                      disabled={busy === `review-${item.id}`}
                      className="rounded-lg bg-indigo-600 px-3 py-1 text-xs font-semibold text-white hover:bg-indigo-700"
                    >
                      Verify
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDismissItem(item)}
                      disabled={busy === `review-${item.id}`}
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
                    >
                      Dismiss
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Live Log Tail */}
      <div className="rounded-2xl border border-slate-900 bg-slate-950 p-4 text-slate-200">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-400 mb-2">
          <Terminal size={14} /> Live Pipeline Log Tail (Last 100 lines)
        </div>
        <pre className="max-h-64 overflow-y-auto text-[11px] leading-relaxed whitespace-pre-wrap">
          {(pipeline.log_tail || []).length > 0 ? pipeline.log_tail.join('\n') : 'No logs yet.'}
        </pre>
      </div>
    </div>
  )
}
