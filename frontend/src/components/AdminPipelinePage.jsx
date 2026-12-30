import { useEffect, useState } from 'react'
import { api } from '../api.js'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Database,
  DollarSign,
  Play,
  RefreshCw,
  ShieldAlert,
  Square,
  Terminal,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

const ENABLE_PAUSED = import.meta.env.VITE_ENABLE_PAUSED === 'true'

const TASK_LABELS = {
  sentiment: ['positive', 'neutral', 'negative'],
  category: ['educational', 'promotional', 'entertainment', 'opinion_review', 'personal_story'],
  format: ['unboxing', 'tutorial', 'comparison', 'demonstration', 'talking_head_review', 'reaction', 'vlog_storytelling', 'showcase_promo', 'other'],
  hook: ['question', 'bold_claim', 'story', 'how_to', 'list_number', 'curiosity_teaser', 'challenge_pov', 'cta_promo', 'other'],
}

export default function AdminPipelinePage() {
  const [data, setData] = useState(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState('')
  const [msg, setMsg] = useState('')
  const [reviewChoices, setReviewChoices] = useState({})
  const [reviewTaskFilter, setReviewTaskFilter] = useState('all')
  const [showTechDetails, setShowTechDetails] = useState(false)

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
      setMsg('Background collector & labeller started.')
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
      setMsg(`Completed 1 cycle for ${res?.result?.domain || 'domain'}.`)
      await loadOverview()
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy('')
    }
  }

  async function handleForceRetrain(task) {
    if (!window.confirm(`Retrain '${task}' model now and test it against the held-out real dataset?`)) {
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
      setMsg(`Verified item (${res.status}).`)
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

  async function handleLabelPending() {
    setBusy('label-pending')
    setMsg('')
    setErr('')
    try {
      const res = await api.labelPendingWithLLM(50)
      if (res.status === 'nothing_to_label') {
        setMsg('All unique non-gold posts in the queue are already labelled.')
      } else if (res.status === 'started') {
        setMsg(`Started AI auto-labelling for ${res.candidates_sent} unique post(s) in the background — counts update automatically every 5s.`)
      } else {
        const r = res.result || {}
        setMsg(
          `AI labelled ${res.candidates_sent} unique post(s): kept ${r.rows_kept ?? 0} high-confidence labels, dropped ${r.rows_dropped ?? 0}` +
          (r.stopped_reason ? ` (stopped: ${r.stopped_reason})` : '.')
        )
      }
      await loadOverview()
    } catch (e) {
      setErr(e.message || 'Failed to auto-label pending queue.')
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
    return <div className="p-6 text-sm text-slate-500">Loading admin dashboard...</div>
  }

  const {
    pipeline,
    categories,
    budget,
    models,
    consensus_labelling,
    stage_checks,
    safe_predict_stats,
    sentiment_status,
    drift,
    promotion_history,
    review_queue,
  } = data

  const totalProcessed = (categories || []).reduce((acc, c) => acc + (c.processed_posts || 0), 0)
  const totalAutoLabelled = consensus_labelling?.rows_kept ?? 0

  // Chart 1 data: Posts collected vs labelled per domain
  const domainChartData = (categories || []).map((c) => ({
    name: c.display_name.replace(' & ', ' / '),
    Collected: c.processed_posts || 0,
    Labelled: c.labelled || 0,
    Waiting: c.unlabelled || 0,
  }))

  // Chart 2 data: Ready-to-train rows vs 300 target per model
  const modelChartData = Object.entries(models || {}).map(([task, m]) => ({
    name: task.toUpperCase(),
    Ready: m.consensus_total ?? 0,
    Target: m.retrain_threshold || 300,
  }))

  return (
    <div className="space-y-6 pb-10">
      {/* 1. Simple Top Control Bar */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
              BrandPulse Admin Control Center (Auto-updates every 5s)
            </div>
            <h1 className="text-xl font-bold text-slate-900 mt-1 flex items-center gap-2">
              <Activity size={20} className="text-indigo-600" />
              Data &amp; AI Training Status:{' '}
              <span
                className={`rounded-full px-3 py-0.5 text-xs font-semibold uppercase ${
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
              Currently working on: <strong>{pipeline.current_domain || 'idle'}</strong> ({pipeline.stage}) &middot;{' '}
              Cycles finished: <strong>{pipeline.slots_completed}</strong>
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleStart}
              disabled={busy !== '' || pipeline.status === 'running'}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
            >
              <Play size={14} /> Start Auto-Collector
            </button>
            <button
              type="button"
              onClick={handleStop}
              disabled={busy !== '' || pipeline.status !== 'running'}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
            >
              <Square size={14} /> Stop
            </button>
            <button
              type="button"
              onClick={handleRunSlot}
              disabled={busy !== ''}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              <RefreshCw size={14} className={busy === 'slot' ? 'animate-spin' : ''} /> Run 1 Cycle Now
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

      {/* 2. Big Easy-to-Read Summary Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-slate-500 font-medium">1. Real Instagram Posts</div>
          <div className="mt-1 text-2xl font-bold text-slate-900">{totalProcessed}</div>
          <div className="mt-1 text-[11px] text-slate-500">Cleaned &amp; ready across 5 domains</div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-slate-500 font-medium">2. AI-Labelled Training Rows</div>
          <div className="mt-1 text-2xl font-bold text-emerald-700">{totalAutoLabelled}</div>
          <div className="mt-1 text-[11px] text-slate-500">
            Verified by 2-pass Groq AI agreement
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-slate-500 font-medium">3. Waiting in Queue</div>
          <div className="mt-1 text-2xl font-bold text-indigo-700">
            {review_queue.unique_non_gold_post_count ?? review_queue.unique_pending_count ?? review_queue.pending_count}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Unique posts ready for AI auto-labelling
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-slate-500 font-medium flex items-center gap-1">
            <DollarSign size={13} className="text-emerald-600" />
            4. Apify Budget Left
          </div>
          <div className="mt-1 text-2xl font-bold text-slate-900">${budget.remaining_usd.toFixed(2)}</div>
          <div className="mt-1 text-[11px] text-slate-500">
            ${budget.spent_usd.toFixed(2)} spent of ${budget.cap_usd.toFixed(2)} cap
          </div>
        </div>
      </div>

      {budget.exhausted && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm font-semibold text-rose-800 flex items-center gap-2">
          <AlertTriangle size={18} />
          {budget.banner || 'BUDGET EXHAUSTED'}
        </div>
      )}

      {/* 3. Visual Graphs (Posts by Domain + Training Readiness) */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
                <BarChart3 size={18} className="text-indigo-600" />
                Posts Collected by Domain
              </h2>
              <p className="text-[11px] text-slate-500">How many real posts we have in each of the 5 industries</p>
            </div>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={domainChartData} margin={{ top: 8, right: 12, left: -10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#475569' }} />
                <YAxis tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Collected" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Labelled" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
                <Cpu size={18} className="text-emerald-600" />
                AI Training Data Readiness
              </h2>
              <p className="text-[11px] text-slate-500">Approved AI-labelled posts ready vs. 300 auto-retrain target</p>
            </div>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelChartData} margin={{ top: 8, right: 12, left: -10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Ready" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Target" fill="#cbd5e1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* 4. Simple Model Training & Class Breakdown Cards */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
              <Cpu size={18} className="text-indigo-600" />
              4 ML Classifiers (What Each Model Knows)
            </h2>
            <p className="text-xs text-slate-500">
              Models automatically retrain when 300 new AI-agreed posts arrive, and only deploy if they beat the current score.
            </p>
          </div>
          <span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${drift?.drift_alert ? 'bg-amber-100 text-amber-800' : 'bg-emerald-100 text-emerald-800'}`}>
            Model Health: {drift?.drift_alert ? 'Drift Detected' : 'Healthy'}
          </span>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {Object.entries(models).map(([task, m]) => {
            const readyCount = m.consensus_total ?? 0
            const threshold = m.retrain_threshold || 300
            const pct = Math.min(100, Math.round((readyCount / threshold) * 100))
            const classEntries = Object.entries(m.consensus_class_counts || {})
            return (
              <div key={task} className="rounded-xl border border-slate-200 p-4 space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-sm font-bold uppercase text-slate-900">{task}</span>
                    <span className="ml-2 text-[11px] text-slate-500">v{m.version}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleForceRetrain(task)}
                    disabled={busy !== ''}
                    className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
                  >
                    {busy === `retrain-${task}` ? 'Training...' : 'Retrain Now'}
                  </button>
                </div>

                <div className="rounded-lg bg-emerald-50/70 border border-emerald-200 p-2.5">
                  <div className="text-[11px] font-semibold text-emerald-900">Real-World Test Score (95% CI)</div>
                  <div className="text-sm font-bold text-emerald-800 mt-0.5">{m.real_gold_macro_f1_display}</div>
                </div>

                <div>
                  <div className="flex justify-between text-[11px] text-slate-600 mb-1">
                    <span>Training posts ready: <strong>{readyCount} / {threshold}</strong></span>
                    <span>{Math.max(0, threshold - readyCount)} more for auto-retrain</span>
                  </div>
                  <div className="h-2.5 w-full rounded-full bg-slate-200 overflow-hidden">
                    <div className="h-full bg-indigo-600 transition-all" style={{ width: `${pct}%` }} />
                  </div>
                </div>

                <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                  <div className="text-[11px] font-semibold text-slate-700 mb-1.5">
                    Posts Ready Per Class
                  </div>
                  {classEntries.length > 0 ? (
                    <div className="flex flex-wrap gap-1.5">
                      {classEntries.map(([cls, count]) => (
                        <span
                          key={cls}
                          className="rounded-full bg-indigo-50 border border-indigo-200 px-2.5 py-0.5 text-[11px] font-medium text-indigo-800"
                        >
                          {cls}: <strong>{count}</strong>
                        </span>
                      ))}
                    </div>
                  ) : (
                    <div className="text-[11px] text-slate-500">
                      {task === 'sentiment'
                        ? 'Needs real Instagram comments (captions are never used for sentiment).'
                        : 'No AI-labelled rows yet — click Auto-Label below to populate.'}
                    </div>
                  )}
                </div>

                <div className="text-[11px] text-slate-500">
                  Last trained: {m.last_train_time ? new Date(m.last_train_time).toLocaleString() : '—'}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* 5. Optional Human Review Queue (with Auto-Label button) */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
              <CheckCircle2 size={18} className="text-indigo-600" />
              Optional Review Queue
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              <strong>{review_queue.unique_non_gold_post_count ?? 0}</strong> unique posts waiting ({review_queue.pending_count} total entries).
              Click <strong>Auto-Label 50 with AI</strong> to process them automatically without manual clicking.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleLabelPending}
              disabled={busy !== ''}
              className="rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
            >
              {busy === 'label-pending' ? 'Auto-labelling...' : 'Auto-Label 50 with AI'}
            </button>
            <select
              value={reviewTaskFilter}
              onChange={(e) => setReviewTaskFilter(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
            >
              <option value="all">All tasks</option>
              <option value="category">category</option>
              <option value="format">format</option>
              <option value="hook">hook</option>
              <option value="sentiment">sentiment</option>
            </select>
          </div>
        </div>
        {review_queue.items.length === 0 ? (
          <p className="text-xs text-slate-500">Queue is empty — all caught up!</p>
        ) : (
          <div className="space-y-2">
            {review_queue.items
              .filter((item) => reviewTaskFilter === 'all' || item.task === reviewTaskFilter)
              .slice(0, 6)
              .map((item) => {
                const opts = TASK_LABELS[item.task] || TASK_LABELS.category
                const predLabel = item.model_label || item.predicted_label || opts[0]
                const selected = reviewChoices[item.id] || predLabel
                return (
                  <div key={item.id} className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 p-3 text-xs">
                    <div className="flex-1 min-w-[240px]">
                      <div className="text-[11px] text-slate-500">
                        <strong>{item.task}</strong> &middot; {item.domain} &middot; Guess: <strong>{predLabel}</strong>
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

      {/* 6. Collapsible Technical Diagnostics & Logs (keeps main dashboard clean) */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <button
          type="button"
          onClick={() => setShowTechDetails((prev) => !prev)}
          className="flex w-full items-center justify-between text-left text-sm font-semibold text-slate-800"
        >
          <span className="flex items-center gap-2">
            <Database size={16} className="text-slate-500" />
            Technical Diagnostics, Quality Checks &amp; Logs
          </span>
          {showTechDetails ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </button>

        {showTechDetails && (
          <div className="mt-4 space-y-5">
            {/* 5-Domain Breakdown Table */}
            <div className="overflow-x-auto">
              <div className="text-xs font-semibold text-slate-700 mb-2">5-Domain Breakdown</div>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3">Domain</th>
                    <th className="py-2 pr-3">Collected / Clean</th>
                    <th className="py-2 pr-3">Labelled / Waiting</th>
                    <th className="py-2 pr-3">Categories</th>
                    <th className="py-2 pr-3">Last Collected</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {categories.map((c) => (
                    <tr key={c.domain}>
                      <td className="py-2 pr-3 font-semibold text-slate-800">{c.display_name}</td>
                      <td className="py-2 pr-3">{c.raw_posts} / {c.processed_posts}</td>
                      <td className="py-2 pr-3">{c.labelled} / {c.unlabelled}</td>
                      <td className="py-2 pr-3">
                        {Object.entries(c.category_segregation || {}).map(([k, v]) => (
                          <span key={k} className="mr-1.5 inline-block rounded bg-slate-100 px-1.5 py-0.5 text-[11px]">
                            {k}: {v}
                          </span>
                        ))}
                      </td>
                      <td className="py-2 pr-3 text-slate-500">
                        {c.last_collected_at ? new Date(c.last_collected_at).toLocaleString() : 'Never'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Stage Check 1 & Check 2 Pass Rates */}
            <div className="overflow-x-auto">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-slate-700">Stage 1–5 Quality Check Pass Rates</span>
                {sentiment_status && sentiment_status !== 'active' && (
                  <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
                    {sentiment_status}
                  </span>
                )}
              </div>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3">Stage</th>
                    <th className="py-2 pr-3">Check 1 Pass Rate</th>
                    <th className="py-2 pr-3">Check 2 Pass Rate</th>
                    <th className="py-2 pr-3">Quarantined</th>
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
                      <td className="py-2 pr-3">{sc.fallback_count || 0}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Stage 3 Safe Predict Fallback & Disagreement */}
            {safe_predict_stats && (
              <div>
                <div className="text-xs font-semibold text-slate-700 mb-2">
                  Stage 3 Classifier Safety (Fallback &amp; Groq Disagreement)
                </div>
                <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4 text-xs">
                  {Object.entries(safe_predict_stats).map(([task, sp]) => (
                    <div
                      key={task}
                      className={`rounded-xl border p-3 ${
                        sp.warning ? 'border-rose-300 bg-rose-50 text-rose-900' : 'border-slate-200 bg-slate-50 text-slate-800'
                      }`}
                    >
                      <div className="font-bold uppercase">{task}</div>
                      <div className="mt-1">Fallback: <strong>{sp.fallback_rate_pct}%</strong></div>
                      <div>
                        Disagreement:{' '}
                        <strong>
                          {sp.disagreement_rate_pct !== null && sp.disagreement_rate_pct !== undefined
                            ? `${sp.disagreement_rate_pct}% (n=${sp.disagreement_sampled})`
                            : 'not sampled'}
                        </strong>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Promotion History */}
            {ENABLE_PAUSED && promotion_history?.length > 0 && (
              <div className="text-xs text-slate-600">
                Promotions recorded: {promotion_history.length}
              </div>
            )}

            {/* Live Log Tail */}
            <div className="rounded-xl border border-slate-900 bg-slate-950 p-4 text-slate-200">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-400 mb-2">
                <Terminal size={14} /> Live Pipeline Log Tail
              </div>
              <pre className="max-h-56 overflow-y-auto text-[11px] leading-relaxed whitespace-pre-wrap">
                {(pipeline.log_tail || []).length > 0 ? pipeline.log_tail.join('\n') : 'No logs yet.'}
              </pre>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
