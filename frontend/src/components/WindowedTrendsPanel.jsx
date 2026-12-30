import { useEffect, useState } from 'react'
import { api } from '../api.js'
import { Activity, AlertCircle, Clock, Flame, TrendingDown, TrendingUp, Minus } from 'lucide-react'

const WINDOWS = ['24h', '3d', '7d', '30d']

export default function WindowedTrendsPanel({ brand }) {
  const target = brand?.brand_id || brand?.industry || 'tech_gadgets'
  const [windowVal, setWindowVal] = useState('30d')
  const [data, setData] = useState(null)
  const [refreshInfo, setRefreshInfo] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    let active = true
    setLoading(true)
    if (brand?.brand_id) {
      api.serveAndRefreshTrends({
        brand_id: brand.brand_id,
        brand_name: brand.name || '',
        domain: brand.industry || 'other',
        hashtags: brand.hashtags || [],
      })
        .then((res) => {
          if (!active) return
          setRefreshInfo({
            last_refreshed_at: res.last_refreshed_at,
            age_hours: res.age_hours,
            stale_warning: res.stale_warning,
            refresh: res.refresh,
          })
          if (res.trends && windowVal === '7d') {
            setData(res.trends)
          }
        })
        .catch(() => {})
    }
    api.getWindowedTrends(target, windowVal)
      .then((res) => { if (active) setData(res) })
      .catch(() => {})
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [target, windowVal, brand?.brand_id])

  const topics = data?.topics || []
  const hashtagTrends = data?.hashtag_trends || []
  const formatTrends = data?.format_trends || []
  const risingPos = topics.filter((t) => t.direction === 'rising' && t.sentiment === 'positive').length
  const risingNeg = topics.filter((t) => t.direction === 'rising' && t.sentiment === 'negative').length
  const fallingTopics = topics.filter((t) => t.direction === 'falling').length
  const lowSample = topics.filter((t) => t.trend_status === 'insufficient data').length
  const noRealComments = topics.length > 0 && topics.every((t) => t.sentiment === 'unavailable')

  const takeaway = topics.length === 0
    ? 'No windowed posts collected yet for this domain/brand; run the collector to populate trend velocity.'
    : noRealComments
    ? `Across ${data?.total_posts_in_window ?? 0} real posts in the last ${windowVal} (vs ${data?.prev_window_post_count ?? 0} prior window): ${hashtagTrends.length} evidence-backed hashtag trend(s) and ${formatTrends.length} format trend(s) meet the ≥5 posts / ≥3 authors bar. Sentiment is unavailable (no real comments collected yet — post captions are never used as comments).`
    : `Across ${topics.length} topics in the last ${windowVal}, ${risingPos} are rising with positive sentiment, ${risingNeg} show content-fatigue risk (rising volume + negative sentiment), ${fallingTopics} are cooling down, and ${lowSample} have insufficient data (< 5 posts).`

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white/90 p-5 shadow-sm mb-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <Activity size={17} className="text-indigo-600" />
            Windowed Trend Intelligence ({windowVal})
          </h3>
          <div className="flex flex-wrap items-center gap-2 mt-1 text-xs text-slate-500">
            <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-medium ${
              data?.data_freshness === 'fresh'
                ? 'bg-emerald-100 text-emerald-800'
                : data?.data_freshness === 'stale'
                ? 'bg-amber-100 text-amber-800'
                : 'bg-slate-100 text-slate-600'
            }`}>
              <Clock size={11} />
              Freshness: {data?.data_freshness || 'no_data'}
            </span>
            <span>Posts in window: <strong>{data?.total_posts_in_window ?? 0}</strong></span>
            {data?.data_mode && (
              <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-semibold uppercase text-[10px] ${
                data.data_mode === 'live'
                  ? 'bg-emerald-100 text-emerald-800'
                  : data.data_mode === 'limited'
                  ? 'bg-amber-100 text-amber-800'
                  : 'bg-slate-100 text-slate-600'
              }`}>
                Mode: {data.data_mode}
              </span>
            )}
            {data?.check1_recompute_ok !== undefined && (
              <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-medium text-[10px] ${
                data.check1_recompute_ok ? 'bg-emerald-50 text-emerald-700' : 'bg-rose-50 text-rose-700'
              }`}>
                {data.check1_recompute_ok ? 'Counts verified' : 'Check mismatch'}
              </span>
            )}
            {noRealComments && (
              <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-700">
                sentiment: no real comments yet
              </span>
            )}
            <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-700">
              <Clock size={11} />
              Data last refreshed: {refreshInfo?.last_refreshed_at ? new Date(refreshInfo.last_refreshed_at).toLocaleString() : 'Never'}
            </span>
            {refreshInfo?.stale_warning && (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 font-medium text-amber-800">
                <AlertCircle size={11} />
                Data older than 24h (or empty)
              </span>
            )}
            {refreshInfo?.refresh?.status === 'cache_only' && (
              <span className="inline-flex items-center gap-1 rounded-full bg-orange-100 px-2.5 py-0.5 font-medium text-orange-800">
                {refreshInfo.refresh.message || 'Serving cached data (Apify unavailable)'}
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1 rounded-xl bg-slate-100 p-1">
          {WINDOWS.map((w) => (
            <button
              key={w}
              type="button"
              onClick={() => setWindowVal(w)}
              className={`rounded-lg px-3 py-1 text-xs font-medium transition ${
                windowVal === w ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {w}
            </button>
          ))}
        </div>
      </div>

      {/* Direction x Sentiment Quadrant Chart */}
      <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
          Direction &times; Sentiment Quadrant
        </div>
        <div className="relative h-56 w-full rounded-lg border border-slate-200 bg-white overflow-hidden">
          {/* Axes */}
          <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-200" />
          <div className="absolute top-1/2 left-0 right-0 h-px bg-slate-200" />
          <span className="absolute top-1.5 left-2 text-[10px] font-medium text-amber-700">Rising + Negative (Fatigue)</span>
          <span className="absolute top-1.5 right-2 text-[10px] font-medium text-emerald-700">Rising + Positive (Breakout)</span>
          <span className="absolute bottom-1.5 left-2 text-[10px] font-medium text-rose-700">Falling + Negative</span>
          <span className="absolute bottom-1.5 right-2 text-[10px] font-medium text-slate-600">Falling + Positive</span>

          {topics.map((t, i) => {
            const x = Math.max(8, Math.min(92, 50 + (t.sentiment_score || 0) * 42))
            const y = Math.max(10, Math.min(90, 50 - Math.max(-1, Math.min(1, t.trend_velocity || 0)) * 40))
            return (
              <div
                key={t.topic_id || i}
                title={`${t.label} | dir=${t.direction} | sent=${t.sentiment} | n=${t.sample_size}`}
                style={{ left: `${x}%`, top: `${y}%`, transform: 'translate(-50%, -50%)' }}
                className={`absolute rounded-full px-2 py-0.5 text-[10px] font-semibold shadow-sm border whitespace-nowrap ${
                  t.content_fatigue
                    ? 'bg-amber-100 border-amber-400 text-amber-900'
                    : t.direction === 'rising'
                    ? 'bg-emerald-100 border-emerald-400 text-emerald-900'
                    : 'bg-slate-100 border-slate-300 text-slate-700'
                }`}
              >
                {t.label}
              </div>
            )
          })}
        </div>
        <p className="mt-2.5 text-xs text-slate-700 bg-indigo-50/70 rounded-lg px-3 py-2 border border-indigo-100">
          <strong>Takeaway:</strong> {takeaway}
        </p>
      </div>

      {/* Evidence-Backed Hashtag & Format Trends (computed fresh, >=5 posts, >=3 authors) */}
      {(hashtagTrends.length > 0 || formatTrends.length > 0) && (
        <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-700">
              Evidence-Backed Trends (Computed Fresh &middot; &ge;5 posts &amp; &ge;3 authors)
            </div>
            <div className="text-[11px] text-slate-500">
              Confirmed: <strong>{data?.confirmed_trends_count ?? 0}</strong> &middot; Emerging: <strong>{data?.emerging_trends_count ?? 0}</strong>
            </div>
          </div>
          <div className="grid gap-2.5 md:grid-cols-2 lg:grid-cols-3 text-xs">
            {[...hashtagTrends.slice(0, 6), ...formatTrends.slice(0, 3)].map((tr, i) => (
              <div key={`${tr.type}-${tr.label}-${i}`} className="rounded-lg border border-slate-200 bg-slate-50/60 p-3 space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-900 truncate">{tr.label}</span>
                  <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    tr.confirmed_status === 'confirmed'
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-amber-100 text-amber-800'
                  }`}>
                    {tr.confirmed_status}
                  </span>
                </div>
                <div className="text-[11px] text-slate-600 flex flex-wrap gap-2">
                  <span>{tr.direction} ({tr.evidence?.growth_pct > 0 ? '+' : ''}{tr.evidence?.growth_pct ?? 0}%)</span>
                  <span>&middot; {tr.evidence?.post_count ?? 0} posts</span>
                  {tr.evidence?.distinct_authors > 0 && <span>&middot; {tr.evidence.distinct_authors} authors</span>}
                </div>
                {Array.isArray(tr.evidence?.example_urls) && tr.evidence.example_urls.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 pt-0.5">
                    {tr.evidence.example_urls.slice(0, 3).map((u, ui) => (
                      <a
                        key={u}
                        href={u}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[10px] text-indigo-600 hover:underline"
                      >
                        Post {ui + 1}
                      </a>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Topic List */}
      {loading ? (
        <div className="text-xs text-slate-500">Computing windowed trends...</div>
      ) : (
        <div className="grid gap-3 md:grid-cols-2">
          {topics.map((t, idx) => (
            <div key={t.topic_id || idx} className="rounded-xl border border-slate-200 bg-white p-3.5 text-xs space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-slate-900 text-sm">{t.label}</span>
                <div className="flex items-center gap-1.5">
                  {t.source === 'llm' && (
                    <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                      LLM Fallback
                    </span>
                  )}
                  {t.source === 'rule_fallback' && (
                    <span className="rounded-full bg-orange-100 px-2 py-0.5 text-[10px] font-semibold text-orange-800">
                      Rule Fallback
                    </span>
                  )}
                  {t.content_fatigue && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2 py-0.5 text-[10px] font-semibold text-rose-800">
                      <Flame size={10} /> Content Fatigue
                    </span>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-[11px]">
                <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-800">
                  {t.direction === 'rising' ? <TrendingUp size={11} className="text-emerald-600" /> :
                   t.direction === 'falling' ? <TrendingDown size={11} className="text-rose-600" /> :
                   <Minus size={11} className="text-slate-500" />}
                  {t.trend_status === 'insufficient data' ? 'insufficient data' : t.direction}
                </span>
                <span className={`rounded-md px-2 py-0.5 font-medium ${
                  t.sentiment === 'positive' ? 'bg-emerald-50 text-emerald-700' :
                  t.sentiment === 'negative' ? 'bg-rose-50 text-rose-700' :
                  'bg-slate-100 text-slate-700'
                }`}>
                  {t.sentiment === 'unavailable'
                    ? 'Sentiment: unavailable (no comments)'
                    : `Sentiment: ${t.sentiment} (${t.sentiment_score})`}
                </span>
                <span className="rounded-md bg-indigo-50 px-2 py-0.5 text-indigo-700">
                  n={t.sample_size} &middot; {t.confidence} conf
                </span>
              </div>

              {t.trend_status === 'insufficient data' && (
                <div className="flex items-center gap-1 text-[11px] text-amber-700">
                  <AlertCircle size={12} /> Tiny sample (&lt; 5 posts) — not labelled trending.
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
