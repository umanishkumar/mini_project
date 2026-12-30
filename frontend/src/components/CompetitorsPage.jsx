import { useEffect, useState } from 'react'
import { api } from '../api.js'
import {
  Check,
  ExternalLink,
  Plus,
  Search,
  ShieldCheck,
  Users,
  X,
} from 'lucide-react'

export default function CompetitorsPage({ brand, brandId: propBrandId }) {
  const brandId = propBrandId || brand?.brand_id || `brand_${(brand?.name || 'default').toLowerCase().replace(/[^a-z0-9]+/g, '-')}`
  const [candidates, setCandidates] = useState([])
  const [confirmed, setConfirmed] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [manualHandle, setManualHandle] = useState('')
  const [manualNiche, setManualNiche] = useState('')

  useEffect(() => {
    let active = true
    if (!brandId) return
    api.getCompetitors(brandId)
      .then((res) => {
        if (active) setConfirmed(res.confirmed || [])
      })
      .catch(() => {})
    if (brand?.name) {
      setLoading(true)
      api.discoverCompetitors(brandId)
        .then((res) => {
          if (active) setCandidates(res.candidates || [])
        })
        .catch(() => {})
        .finally(() => {
          if (active) setLoading(false)
        })
    }
    return () => { active = false }
  }, [brandId, brand?.name])

  async function handleDiscover() {
    setLoading(true)
    setError('')
    try {
      const res = await api.discoverCompetitors(brandId)
      setCandidates(res.candidates || [])
    } catch (err) {
      setError(err.message || 'Could not discover competitors. Ensure Brand DNA is confirmed.')
    } finally {
      setLoading(false)
    }
  }

  async function handleAction(candidate, action) {
    setError('')
    try {
      const res = await api.confirmCompetitor({
        brand_id: brandId,
        handle: candidate.handle,
        action,
        niche: candidate.niche,
        profile_link: candidate.profile_link,
        main_content_themes: candidate.main_content_themes || [],
        observable_content_patterns: candidate.observable_content_patterns || [],
        public_engagement_indicators: candidate.public_engagement_indicators || {},
        relevance_score: candidate.relevance_score,
        relevance_breakdown: candidate.relevance_breakdown || {},
        why_relevant: candidate.why_relevant,
        posts: candidate.posts || [],
      })
      setConfirmed(res.confirmed || [])
      setCandidates((prev) => prev.filter((c) => c.handle !== candidate.handle))
    } catch (err) {
      setError(err.message || 'Failed updating competitor status.')
    }
  }

  async function handleManualAdd(e) {
    e.preventDefault()
    const clean = manualHandle.trim().replace(/^@/, '')
    if (!clean) return
    await handleAction(
      {
        handle: `@${clean}`,
        niche: manualNiche.trim() || brand?.industry || 'Other',
      },
      'add_manual'
    )
    setManualHandle('')
    setManualNiche('')
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white/80 p-5 shadow-sm">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
            <Users size={18} className="text-indigo-600" />
            Competitor Discovery (Relevance-Ranked)
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Candidates are ranked strictly by Brand DNA &amp; caption relevance — never follower count. Only confirmed competitors receive deep analysis.
          </p>
        </div>
        <button
          type="button"
          onClick={handleDiscover}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
        >
          <Search size={15} />
          {loading ? 'Discovering...' : 'Discover Potential Competitors'}
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      {/* Manual Add */}
      <form onSubmit={handleManualAdd} className="flex flex-wrap items-center gap-3 rounded-2xl border border-slate-200/80 bg-white/80 p-4 shadow-sm">
        <span className="text-sm font-medium text-slate-700">Add Manually:</span>
        <input
          type="text"
          value={manualHandle}
          onChange={(e) => setManualHandle(e.target.value)}
          placeholder="@competitor_handle"
          className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
        />
        <input
          type="text"
          value={manualNiche}
          onChange={(e) => setManualNiche(e.target.value)}
          placeholder="Niche (optional)"
          className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
        />
        <button
          type="submit"
          className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-800"
        >
          <Plus size={14} /> Add Competitor
        </button>
      </form>

      {/* Potential Competitors */}
      {candidates.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500">
            Potential Competitors ({candidates.length})
          </h3>
          <div className="grid gap-4 md:grid-cols-2">
            {candidates.map((c) => {
              const bd = c.relevance_breakdown || {}
              return (
                <div key={c.handle} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <span className="inline-block rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800 mb-1">
                        {c.label || 'Potential Competitor'}
                      </span>
                      <div className="text-base font-semibold text-slate-900">{c.handle}</div>
                      <div className="text-xs text-slate-500">{c.niche}</div>
                    </div>
                    <div className="text-right">
                      <div className="text-xs text-slate-500">Relevance</div>
                      <div className="text-lg font-bold text-indigo-600">
                        {((c.relevance_score || 0) * 100).toFixed(0)}%
                      </div>
                    </div>
                  </div>

                  {/* Relevance Breakdown */}
                  <div className="grid grid-cols-3 gap-2 rounded-xl bg-slate-50 p-2.5 text-xs">
                    <div>
                      <div className="text-slate-500">Caption Match</div>
                      <div className="font-semibold text-slate-800">{((bd.caption_similarity || 0) * 100).toFixed(0)}%</div>
                    </div>
                    <div>
                      <div className="text-slate-500">Sub-niche</div>
                      <div className="font-semibold text-slate-800">{((bd.sub_niche_overlap || 0) * 100).toFixed(0)}%</div>
                    </div>
                    <div>
                      <div className="text-slate-500">Audience Fit</div>
                      <div className="font-semibold text-slate-800">{((bd.audience_market_match || 0) * 100).toFixed(0)}%</div>
                    </div>
                  </div>

                  {/* 5-line explanation */}
                  <pre className="whitespace-pre-wrap font-sans text-xs text-slate-600 leading-relaxed bg-slate-50/70 rounded-xl p-3 border border-slate-100">
                    {c.why_relevant}
                  </pre>

                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <button
                      type="button"
                      onClick={() => handleAction(c, 'confirm')}
                      className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700"
                    >
                      <Check size={13} /> Confirm
                    </button>
                    <button
                      type="button"
                      onClick={() => handleAction(c, 'reject')}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      <X size={13} /> Reject
                    </button>
                    <a
                      href={c.profile_link}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-indigo-600 hover:bg-indigo-50 ml-auto"
                    >
                      View profile <ExternalLink size={12} />
                    </a>
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Confirmed Competitors */}
      <div className="space-y-3">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
          <ShieldCheck size={15} className="text-emerald-600" />
          Confirmed Competitors ({confirmed.length})
        </h3>
        {confirmed.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white/50 p-6 text-center text-sm text-slate-500">
            No confirmed competitors yet. Discover candidates above or add one manually.
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {confirmed.map((c) => {
              const deep = c.deep_analysis || {}
              return (
                <div key={c.handle || c.name} className="rounded-2xl border border-emerald-200 bg-white p-5 shadow-sm space-y-2.5">
                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-base font-semibold text-slate-900">{c.handle || `@${c.name}`}</div>
                      <div className="text-xs text-slate-500">{c.niche || 'Confirmed Competitor'}</div>
                    </div>
                    <div className="flex items-center gap-2">
                      {c.profile_link && (
                        <a
                          href={c.profile_link}
                          target="_blank"
                          rel="noreferrer"
                          className="text-xs text-indigo-600 hover:underline inline-flex items-center gap-1"
                        >
                          Profile <ExternalLink size={12} />
                        </a>
                      )}
                      <button
                        type="button"
                        onClick={() => handleAction({ ...c, handle: c.handle || `@${c.name}` }, 'reject')}
                        className="rounded-lg border border-rose-200 px-2.5 py-1 text-xs text-rose-600 hover:bg-rose-50"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                  {deep.topics && (
                    <div className="text-xs text-slate-600 space-y-1 bg-emerald-50/40 rounded-xl p-3">
                      <div><strong>Topics:</strong> {(deep.topics || []).join(', ') || '—'}</div>
                      <div><strong>Hooks:</strong> {(deep.hooks || []).slice(0, 2).join(' | ') || '—'}</div>
                      <div><strong>Content Gaps:</strong> {(deep.content_gaps || []).join(', ') || '—'}</div>
                      <div><strong>Public Reactions:</strong> {deep.audience_reactions || '—'}</div>
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}
