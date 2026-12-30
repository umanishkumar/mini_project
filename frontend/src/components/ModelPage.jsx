import { useEffect, useState } from 'react'
import { api } from '../api.js'
import { AlertTriangle, Cpu, Sparkles } from 'lucide-react'

export default function ModelPage({ brand }) {
  const [cards, setCards] = useState(null)
  const [drift, setDrift] = useState(null)
  const [queue, setQueue] = useState([])
  const [testText, setTestText] = useState('')
  const [testTask, setTestTask] = useState('sentiment')
  const [testDomain, setTestDomain] = useState(brand?.industry || 'Tech & Gadgets')
  const [pred, setPred] = useState(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    api.getModelCards()
      .then(setCards)
      .catch((e) => setErr(e.message || 'Could not load model cards.'))
    api.getModelDrift().then(setDrift).catch(() => {})
    api.getReviewQueue('pending').then((r) => setQueue(r?.items || [])).catch(() => {})
  }, [])

  async function handlePredict(e) {
    e.preventDefault()
    if (!testText.trim()) return
    setErr('')
    try {
      const res = await api.predictModel({
        text: testText,
        task: testTask,
        domain: testDomain,
      })
      setPred(res)
    } catch (e2) {
      setErr(e2.message || 'Prediction failed.')
    }
  }

  const models = cards?.models || {}

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200/80 bg-white/80 p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
              <Cpu size={18} className="text-indigo-600" />
              Intelligence Models &amp; Evaluation Cards
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Version <code>{cards?.version || '1.0.0'}</code> &middot; Confidence threshold: <strong>{cards?.confidence_threshold ?? 0.60}</strong> (below threshold routes to LLM fallback).
            </p>
          </div>
          <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700">
            5 Trained Domains + Other (LLM Fallback)
          </span>
        </div>
      </div>

      {err && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {err}
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        {['sentiment', 'category', 'format'].map((key) => {
          const m = models[key] || {}
          return (
            <div key={key} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold uppercase tracking-wide text-slate-800">{key}</span>
                <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600">
                  v{m.version || cards?.version || '1.0.0'}
                </span>
              </div>
              {m.status === 'not_trained' ? (
                <p className="text-xs text-amber-700">Not trained yet. Run scripts/train_models.py.</p>
              ) : (
                <div className="space-y-1.5 text-xs text-slate-600">
                  <div><strong>Train / Synthetic Gold size:</strong> {m.train_size ?? '—'} / {m.gold_size ?? '—'}</div>
                  <div><strong>Synthetic Macro-F1:</strong> <span className="font-semibold text-indigo-600">{m.macro_f1 ?? '—'}</span> <span className="text-[11px] text-amber-700">(Simulated/template)</span></div>
                  <div><strong>Synthetic Accuracy:</strong> {m.accuracy ?? '—'}</div>
                  <div className="text-[11px] text-amber-700"><strong>Real-Gold Status:</strong> Not enough real data (&lt;100 verified rows)</div>
                  <div><strong>Majority / Keyword F1:</strong> {m.majority_baseline_macro_f1 ?? '—'} / {m.keyword_baseline_macro_f1 ?? '—'}</div>
                  {key === 'sentiment' && (
                    <div><strong>EN / Hinglish F1:</strong> {m.english_macro_f1 ?? '—'} / {m.hinglish_macro_f1 ?? '—'}</div>
                  )}
                  <div className="text-[11px] text-slate-400 pt-1">
                    Last trained: {m.trained_at ? new Date(m.trained_at).toLocaleString() : '—'}
                  </div>
                </div>
              )}
            </div>
          )
        })}
      </div>

      {/* Live Classifier Check (shows ML vs LLM Fallback badge) */}
      <form onSubmit={handlePredict} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <div className="text-sm font-semibold text-slate-800 flex items-center gap-2">
          <Sparkles size={15} className="text-indigo-600" />
          Inspect Live Prediction &amp; Fallback Tagging
        </div>
        <div className="flex flex-wrap gap-3">
          <select
            value={testTask}
            onChange={(e) => setTestTask(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
          >
            <option value="sentiment">Sentiment (Comment)</option>
            <option value="category">Content Category (Purpose)</option>
            <option value="format">Content Format (Presentation)</option>
          </select>
          <select
            value={testDomain}
            onChange={(e) => setTestDomain(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
          >
            <option value="Tech & Gadgets">Tech &amp; Gadgets (Trained)</option>
            <option value="Beauty & Skincare">Beauty &amp; Skincare (Trained)</option>
            <option value="Fashion & Apparel">Fashion &amp; Apparel (Trained)</option>
            <option value="Food & Beverage">Food &amp; Beverage (Trained)</option>
            <option value="Fitness & Wellness">Fitness &amp; Wellness (Trained)</option>
            <option value="Other">Other (LLM Fallback)</option>
          </select>
          <input
            type="text"
            value={testText}
            onChange={(e) => setTestText(e.target.value)}
            placeholder="Enter a sample caption or comment..."
            className="flex-1 min-w-[220px] rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
          />
          <button
            type="submit"
            className="rounded-lg bg-indigo-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-indigo-700"
          >
            Classify
          </button>
        </div>
        {pred && (
          <div className="flex flex-wrap items-center gap-3 rounded-xl bg-slate-50 p-3 text-sm">
            <span>Label: <strong>{pred.label}</strong></span>
            <span>Confidence: <strong>{pred.confidence}</strong></span>
            {pred.source === 'llm' ? (
              <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-semibold text-amber-800">
                LLM Fallback (source=&quot;llm&quot;)
              </span>
            ) : pred.source === 'rule_fallback' ? (
              <span className="rounded-full bg-orange-100 px-2.5 py-0.5 text-xs font-semibold text-orange-800">
                Rule Fallback (source=&quot;rule_fallback&quot;)
              </span>
            ) : (
              <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-semibold text-emerald-800">
                Trained ML (source=&quot;ml&quot;)
              </span>
            )}
            {pred.reason && <span className="text-xs text-slate-500">{pred.reason}</span>}
          </div>
        )}
      </form>

      {/* Drift Monitor & Review Queue (4E) */}
      <div className="rounded-2xl border border-slate-200/80 bg-white/95 p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-sm font-semibold text-slate-900">Model Drift &amp; Human Review Queue</div>
          {drift && (
            <span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
              drift.drift_alert ? 'bg-rose-100 text-rose-800' : 'bg-emerald-100 text-emerald-800'
            }`}>
              {drift.drift_alert ? 'DRIFT ALERT' : 'Healthy'} (preds={drift.total_predictions}, low-conf={Math.round((drift.low_conf_share || 0) * 100)}%)
            </span>
          )}
        </div>
        {queue.length === 0 ? (
          <p className="text-xs text-slate-500">No pending low-confidence or disagreement items in the review queue.</p>
        ) : (
          <div className="space-y-2 text-xs">
            {queue.slice(0, 5).map((item) => (
              <div key={item.id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-slate-50 p-2.5">
                <div>
                  <span className="font-semibold">[{item.task}]</span> {item.text}
                  <span className="ml-2 text-slate-500">(model: {item.model_label}, conf: {item.confidence})</span>
                </div>
                <button
                  type="button"
                  onClick={() => api.resolveReviewItem(item.id, item.model_label).then(() => setQueue((q) => q.filter((x) => x.id !== item.id)))}
                  className="rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-indigo-700 hover:bg-indigo-100"
                >
                  Verify ({item.model_label})
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Honest Limitations Note */}
      <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-5 space-y-2">
        <div className="text-sm font-semibold text-amber-900 flex items-center gap-2">
          <AlertTriangle size={16} /> Honest Limitations
        </div>
        <ul className="list-disc pl-5 text-xs text-amber-900/90 space-y-1">
          {(cards?.limitations || [
            "Models are trained on curated/collected domain datasets; unseen domains ('Other') route to LLM fallback (source='llm').",
            'Predictions below the 0.60 confidence threshold trigger fallback rather than forcing a low-confidence label.',
            'Topics with fewer than 5 posts are marked "insufficient data" with low confidence.',
          ]).map((lim, i) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      </div>
    </div>
  )
}
