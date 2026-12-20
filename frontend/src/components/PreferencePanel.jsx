import { useEffect, useState } from 'react'
import { api } from '../api.js'
import { Check, RotateCcw, Sliders, Sparkles } from 'lucide-react'

const DIMS = [
  { key: 'tone', label: 'Tone', placeholder: 'e.g. Bold, Playful' },
  { key: 'length', label: 'Length', placeholder: 'e.g. 30-45s Reel' },
  { key: 'humour', label: 'Humour', placeholder: 'e.g. Light witty / None' },
  { key: 'hook_style', label: 'Hook Style', placeholder: 'e.g. Myth-busting question' },
  { key: 'formats', label: 'Preferred Formats (comma-separated)', placeholder: 'e.g. tutorial, comparison', isList: true },
  { key: 'topics', label: 'Preferred Topics (comma-separated)', placeholder: 'e.g. sunscreen, battery', isList: true },
]

const STATUS_COLORS = {
  confirmed: 'bg-emerald-100 text-emerald-800',
  repeated: 'bg-indigo-100 text-indigo-800',
  inferred: 'bg-sky-100 text-sky-800',
  temporary: 'bg-slate-100 text-slate-600',
}

export default function PreferencePanel({ brand }) {
  const brandId = brand?.brand_id || `brand_${(brand?.name || 'default').toLowerCase().replace(/[^a-z0-9]+/g, '-')}`
  const [profile, setProfile] = useState(null)
  const [draft, setDraft] = useState({})
  const [saving, setSaving] = useState(false)
  const [replay, setReplay] = useState(null)

  function syncDraft(res) {
    setProfile(res)
    const prefs = res?.preferences || {}
    const next = {}
    for (const d of DIMS) {
      const val = prefs[d.key]?.value
      next[d.key] = Array.isArray(val) ? val.join(', ') : (val || '')
    }
    setDraft(next)
  }

  useEffect(() => {
    api.getPreferences(brandId).then(syncDraft).catch(() => {})
    api.getReplayEvaluation(5).then(setReplay).catch(() => {})
  }, [brandId])

  async function handleSave(e) {
    e.preventDefault()
    setSaving(true)
    try {
      const patch = {}
      for (const d of DIMS) {
        const raw = (draft[d.key] || '').trim()
        if (!raw) continue
        patch[d.key] = d.isList ? raw.split(',').map((s) => s.trim()).filter(Boolean) : raw
      }
      const res = await api.updatePreferences(brandId, patch, true)
      syncDraft(res)
    } finally {
      setSaving(false)
    }
  }

  async function handleReset() {
    setSaving(true)
    try {
      const res = await api.resetPreferences(brandId)
      syncDraft(res)
    } finally {
      setSaving(false)
    }
  }

  const prefs = profile?.preferences || {}

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white/90 p-5 shadow-sm mb-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <Sliders size={17} className="text-indigo-600" />
            Brand Preference Profile (View / Edit / Reset)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Single requests stay <strong>temporary</strong>; repeated consistent signals promote to <strong>repeated</strong>, and your edits become <strong>confirmed</strong>.
          </p>
        </div>
        <button
          type="button"
          onClick={handleReset}
          disabled={saving}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          <RotateCcw size={13} /> Reset Profile
        </button>
      </div>

      <form onSubmit={handleSave} className="grid gap-3 md:grid-cols-2">
        {DIMS.map((d) => {
          const st = prefs[d.key]?.status || 'temporary'
          const cnt = prefs[d.key]?.signal_count || 0
          return (
            <div key={d.key} className="rounded-xl border border-slate-200 bg-slate-50/50 p-3 space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-700">{d.label}</span>
                <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${STATUS_COLORS[st] || STATUS_COLORS.temporary}`}>
                  {st} ({cnt})
                </span>
              </div>
              <input
                type="text"
                value={draft[d.key] || ''}
                onChange={(e) => setDraft((prev) => ({ ...prev, [d.key]: e.target.value }))}
                placeholder={d.placeholder}
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
              />
            </div>
          )
        })}
        <div className="md:col-span-2 flex justify-end">
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <Check size={14} /> {saving ? 'Saving...' : 'Confirm & Save Preferences'}
          </button>
        </div>
      </form>

      {replay && (
        <div className="rounded-xl border border-indigo-100 bg-indigo-50/60 p-3.5 text-xs text-slate-700 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-medium text-indigo-900">
            <Sparkles size={14} />
            Offline Feedback Replay — Simulated (not real users) ({replay.users_evaluated} users; {replay.simulated_events_count} simulated events marked)
          </div>
          <div className="flex flex-wrap gap-4">
            <span>Approval@5: <strong>{(replay.approval_rate_before * 100).toFixed(1)}%</strong> &rarr; <strong className="text-emerald-700">{(replay.approval_rate_after * 100).toFixed(1)}%</strong></span>
            <span>NDCG@5: <strong>{replay.ndcg_at_5_before}</strong> &rarr; <strong className="text-emerald-700">{replay.ndcg_at_5_after}</strong></span>
          </div>
        </div>
      )}
    </div>
  )
}
