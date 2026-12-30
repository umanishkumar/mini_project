
import { lazy, Suspense } from 'react'
import {
  TrendingUp,
  Users,
  Target,
  ArrowRight,
  Heart,
  MessageCircle,
  BarChart2,
  Sparkles,
  Activity,
  ExternalLink,
} from 'lucide-react'
const ENABLE_PAUSED = import.meta.env.VITE_ENABLE_PAUSED === 'true'
const IntelligenceRadar = ENABLE_PAUSED ? lazy(() => import('./IntelligenceRadar.jsx')) : null
const OpportunityMap = ENABLE_PAUSED ? lazy(() => import('./OpportunityMap.jsx')) : null
const LearnedWeightsPanel = ENABLE_PAUSED ? lazy(() => import('./LearnedWeightsPanel.jsx')) : null
import WindowedTrendsPanel from './WindowedTrendsPanel.jsx'

function formatNumber(value) {
  const num = Number(value ?? 0)

  if (!Number.isFinite(num)) return '0'
  if (num < 0) return 'Hidden'

  if (num >= 1000000) {
    return `${(num / 1000000).toFixed(1)}M`
  }

  if (num >= 1000) {
    return `${(num / 1000).toFixed(1)}K`
  }

  return num.toLocaleString()
}

function MetricCard({
  icon: Icon,
  label,
  value,
  description,
  accent,
}) {
  return (
    <div className="trends-overview-metric">
      <div
        className="trends-overview-metric-icon"
        style={{
          color: accent,
          background: `${accent}14`,
        }}
      >
        <Icon size={17} />
      </div>

      <div className="trends-overview-metric-label">
        {label}
      </div>

      <div
        className="trends-overview-metric-value"
        style={{ color: accent }}
      >
        {value == null ? '—' : formatNumber(value)}
      </div>

      <div className="trends-overview-metric-description">
        {description}
      </div>
    </div>
  )
}

function TrendCard({
  tag,
  engagement,
  count,
  index,
  maxEngagement,
}) {
  const value = Number(engagement ?? 0)
  const safeValue = Number.isFinite(value) ? value : 0
  const maximum = Math.max(Number(maxEngagement ?? 0), 1)
  const width = Math.min((safeValue / maximum) * 100, 100)

  return (
    <div className="trends-topic-card">
      <div className="trends-topic-number">
        {String(index + 1).padStart(2, '0')}
      </div>

      <div className="trends-topic-main">
        <div className="trends-topic-top">
          <span className="trends-topic-name">
            {tag || 'Unnamed topic'}
          </span>

          <span className="trends-topic-value">
            {formatNumber(safeValue)}
          </span>
        </div>

        <div className="trends-topic-track">
          <div
            className="trends-topic-fill"
            style={{ width: `${width}%` }}
          />
        </div>

        <div className="trends-topic-meta">
          <span>Avg. engagement</span>
          <span>
            {count == null ? '—' : formatNumber(count)} posts
          </span>
        </div>
      </div>
    </div>
  )
}

/*
 * A post is clickable only when it has a real Instagram URL
 * and is not marked as demo content.
 *
 * Posts without URLs can still be displayed, but they
 * will not pretend to be clickable Instagram posts.
 */
function isRealInstagramPost(post) {
  return Boolean(
    post &&
    typeof post.post_url === 'string' &&
    post.post_url.startsWith('https://www.instagram.com/') &&
    !post.is_demo
  )
}

function PostCard({ post }) {
  const isRealPost = isRealInstagramPost(post)

  const openInstagramPost = () => {
    if (!isRealPost) return

    window.open(
      post.post_url,
      '_blank',
      'noopener,noreferrer'
    )
  }

  const handleKeyDown = (event) => {
    if (!isRealPost) return

    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      openInstagramPost()
    }
  }

  return (
    <div
      className={`trends-content-card ${isRealPost
        ? 'trends-content-card-clickable'
        : 'trends-content-card-unlinked'
        }`}
      onClick={isRealPost ? openInstagramPost : undefined}
      onKeyDown={isRealPost ? handleKeyDown : undefined}
      role={isRealPost ? 'link' : undefined}
      tabIndex={isRealPost ? 0 : undefined}
      title={
        isRealPost
          ? 'Open this post on Instagram'
          : 'Instagram post data'
      }
    >
      {/* POST IMAGE */}
      <div className="trends-content-image">
        {post.thumbnail ? (
          <img
            src={post.thumbnail}
            alt={
              post.username
                ? `Instagram post by @${post.username}`
                : 'Instagram post'
            }
            loading="lazy"
            onError={(event) => {
              event.currentTarget.style.display = 'none'
            }}
          />
        ) : (
          <div className="trends-content-placeholder">
            <Sparkles size={24} />
          </div>
        )}

        <div className="trends-content-badge">
          {isRealPost ? 'LIVE DATA' : 'POST DATA'}
        </div>
      </div>

      {/* POST DETAILS */}
      <div className="trends-content-body">
        {post.username && (
          <div
            style={{
              fontSize: '12px',
              fontWeight: 600,
              marginBottom: '8px',
              opacity: 0.7,
            }}
          >
            @{post.username}
          </div>
        )}

        <p>
          {post.caption || 'No caption available'}
        </p>

        {/* HASHTAGS */}
        <div className="trends-content-tags">
          {(Array.isArray(post.hashtags) ? post.hashtags : [])
            .slice(0, 3)
            .map((tag, index) => (
              <span key={`${tag}-${index}`}>
                {tag.startsWith('#') ? tag : `#${tag}`}
              </span>
            ))}
        </div>

        {/* ENGAGEMENT METRICS */}
        <div className="trends-content-footer">
          <span>
            <Heart size={12} />
            {formatNumber(post.likes)}
          </span>

          <span>
            <MessageCircle size={12} />
            {formatNumber(post.comments)}
          </span>

          {isRealPost && (
            <a
              href={post.post_url}
              target="_blank"
              rel="noopener noreferrer"
              onClick={(event) => {
                event.stopPropagation()
              }}
            >
              View on Instagram
              <ExternalLink size={11} />
            </a>
          )}
        </div>
      </div>
    </div>
  )
}

export default function TrendFeed({
  brand,
  trends,
  onGenerate,
  generating,
  onRefreshTrends,
  refreshingTrends,
}) {
  if (!trends) {
    return (
      <div className="trends-page" style={{ padding: 24 }}>
        <div
          className="trends-panel-card"
          style={{
            padding: 28,
            borderRadius: 16,
            border: '1px solid rgba(255,255,255,0.12)',
            marginBottom: 20,
          }}
        >
            <div className="trends-kicker">
              <span />
              30-DAY MARKET RADAR
              {trends?.data_mode && (
                <span
                  style={{
                    marginLeft: 10,
                    padding: '2px 8px',
                    borderRadius: 999,
                    fontSize: 11,
                    fontWeight: 600,
                    background: trends.data_mode === 'live' ? 'rgba(16,185,129,0.18)' : 'rgba(245,158,11,0.2)',
                    color: trends.data_mode === 'live' ? '#34d399' : '#fbbf24',
                  }}
                >
                  {trends.data_mode === 'live'
                    ? 'LIVE DATA'
                    : trends.data_mode === 'limited'
                      ? 'LIMITED DATA (BELOW THRESHOLD)'
                      : 'SIMULATED / LLM ESTIMATED'}
                </span>
              )}
            </div>
          <h2 style={{ fontSize: 22, fontWeight: 700, marginTop: 8 }}>
            Analyse market trends (last 30 days) for {brand?.name || 'your brand'}
          </h2>
          <p style={{ opacity: 0.78, marginTop: 6, fontSize: 14 }}>
            Analyse up to 30 Instagram posts from the last 30 days, filter unsafe posts, cluster topics, and compare this week's Trend Speed against prior weeks.
          </p>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 18 }}>
            {onRefreshTrends && (
              <button
                type="button"
                onClick={onRefreshTrends}
                disabled={refreshingTrends}
                className="trends-hero-button"
              >
                {refreshingTrends ? 'Analysing last 30 days...' : 'Analyse Last 30 Days Trends'}
                <ArrowRight size={15} />
              </button>
            )}
            <button
              type="button"
              onClick={onGenerate}
              disabled={generating}
              className="trends-hero-button"
              style={{ opacity: 0.88 }}
            >
              {generating ? 'Generating ideas...' : 'Generate AI Ideas'}
              <ArrowRight size={15} />
            </button>
          </div>
        </div>
        <WindowedTrendsPanel brand={brand} />
        {ENABLE_PAUSED && LearnedWeightsPanel && (
          <Suspense fallback={null}>
            <LearnedWeightsPanel brandName={brand?.name} />
          </Suspense>
        )}
      </div>
    )
  }

  const topTags = Array.isArray(trends.top_hashtags)
    ? trends.top_hashtags
    : []

  const visibleTopTags = topTags.slice(0, 6)

  const maxEngagement = Math.max(
    ...visibleTopTags.map((item) =>
      Number(item.avg_engagement ?? 0)
    ),
    0
  )

  const posts = (
    Array.isArray(trends.posts) ? trends.posts : []
  ).filter(
    (post) =>
      post &&
      !post.is_demo &&
      (
        post.caption ||
        post.post_url ||
        post.username ||
        post.thumbnail
      )
  )

  const hasOpportunity =
    trends.opportunity_status === 'evidence_found' &&
    Boolean(trends.gap_hashtag)

  return (
    <div className="trends-page">
      <WindowedTrendsPanel brand={brand} />
      {/* HERO */}
      <section className="trends-hero">
        <div className="trends-hero-copy">
            <div className="trends-kicker">
              <span />
              30-DAY MARKET RADAR
              {trends?.data_mode && (
                <span
                  style={{
                    marginLeft: 10,
                    padding: '2px 8px',
                    borderRadius: 999,
                    fontSize: 11,
                    fontWeight: 600,
                    background: trends.data_mode === 'live' ? 'rgba(16,185,129,0.18)' : 'rgba(245,158,11,0.2)',
                    color: trends.data_mode === 'live' ? '#34d399' : '#fbbf24',
                  }}
                >
                  {trends.data_mode === 'live'
                    ? 'LIVE DATA'
                    : trends.data_mode === 'limited'
                      ? 'LIMITED DATA (BELOW THRESHOLD)'
                      : 'SIMULATED / LLM ESTIMATED'}
                </span>
              )}
            </div>

          <h1>
            Understand your market.
            <span> Find your next move.</span>
          </h1>

          <p>
            Instagram posts, hashtag signals and content opportunities
            observed around <strong>{brand?.name || 'your brand'}</strong>.
          </p>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 14, alignItems: 'center' }}>
            {onRefreshTrends && (
              <button
                type="button"
                onClick={onRefreshTrends}
                disabled={refreshingTrends}
                className="trends-hero-button"
              >
                {refreshingTrends ? 'Analysing last 30 days...' : 'Refresh 30-Day Trends'}
                <ArrowRight size={15} />
              </button>
            )}
            <span style={{ fontSize: 12, opacity: 0.8 }}>
              Sample: <strong>{trends.data_freshness?.sample_size ?? trends.total_posts ?? 0} posts</strong>
              {' · '}Clustering: <strong>{trends.topic_method || 'hashtag_fallback'}</strong>
              {trends.data_freshness?.last_refresh
                ? ` · Refreshed: ${new Date(trends.data_freshness.last_refresh).toLocaleString()}`
                : ''}
              {typeof trends.policy_dropped_posts === 'number'
                ? ` · Policy-filtered: ${trends.policy_dropped_posts}`
                : ''}
            </span>
          </div>
        </div>

        <div className="trends-hero-aside">
          {ENABLE_PAUSED && IntelligenceRadar && (
            <Suspense fallback={null}>
              <IntelligenceRadar
                brandName={brand?.name}
                signals={visibleTopTags}
              />
            </Suspense>
          )}
          <div className="trends-live-card">
            <div className="trends-live-icon">
              <Activity size={17} />
            </div>

            <div>
              <small>DATA WINDOW</small>
              <strong>Last 30 days (Instagram)</strong>
            </div>

            <div className="trends-live-dot" />
          </div>
        </div>
      </section>

      {/* METRICS */}
      <section className="trends-metrics">
        <MetricCard
          icon={BarChart2}
          label="Public posts analysed"
          value={trends.total_posts}
          description="Public Instagram hashtag posts in your niche (we never track your personal account)"
          accent="var(--accent)"
        />

        <MetricCard
          icon={Target}
          label="Competitor posts"
          value={trends.competitor_count}
          description="Detected competitive activity"
          accent="var(--coral)"
        />

        <MetricCard
          icon={Users}
          label="Your posts"
          value={trends.brand_post_count}
          description="Your own posts identified"
          accent="var(--purple)"
        />

        <MetricCard
          icon={TrendingUp}
          label="Trend signals"
          value={topTags.length}
          description="Detected hashtag signals"
          accent="var(--green)"
        />
      </section>

      {/* MAIN DASHBOARD */}
      <section className="trends-dashboard-grid">
        {/* OPPORTUNITY MAP & LEARNED WEIGHTS (paused behind VITE_ENABLE_PAUSED) */}
        {ENABLE_PAUSED && OpportunityMap && (
          <Suspense fallback={null}>
            <OpportunityMap opportunities={trends?.opportunities || []} />
          </Suspense>
        )}
        {ENABLE_PAUSED && LearnedWeightsPanel && (
          <Suspense fallback={null}>
            <LearnedWeightsPanel brandName={brand?.name} brandId={brand?.brand_id} />
          </Suspense>
        )}

        {/* CONTENT OPPORTUNITY */}
        <div className="trends-dashboard-card trends-opportunity-card">
          <div className="trends-dashboard-header">
            <div>
              <div className="trends-card-kicker">
                <Target size={12} />
                OPPORTUNITY
              </div>

              <h2>
                A gap worth noticing.
              </h2>

              <p>
                Potential content opportunities supported
                by the available Instagram signals.
              </p>
            </div>
          </div>

          {hasOpportunity ? (
            <div className="trends-opportunity-inner">
              <div className="trends-opportunity-icon">
                <Target size={19} />
              </div>

              <div>
                <span>
                  CONTENT OPPORTUNITY
                </span>

                <h3>
                  {trends.gap_hashtag}
                </h3>

                <p>
                  Observed average engagement:{' '}
                  <strong>
                    {formatNumber(trends.gap_engagement)}
                  </strong>
                  . This signal appeared in multiple relevant
                  posts. It may be worth exploring in your
                  next content campaign.
                </p>
              </div>
            </div>
          ) : (
            <div className="trends-opportunity-empty">
              <Sparkles size={20} />

              <p>
                {trends.opportunity_message ||
                  'Not enough relevant post data to establish a content opportunity yet.'}
              </p>
            </div>
          )}

          <div className="trends-opportunity-footer">
            <span>
              BRANDPULSE INSIGHT
            </span>

            <ArrowRight size={15} />
          </div>
        </div>
      </section>

      {/* SOURCE POSTS USED FOR INSIGHTS */}
      <section className="trends-content-section">
        <div className="trends-section-heading">
          <div>
            <div className="trends-card-kicker">
              <MessageCircle size={12} />
              SOURCE POSTS USED
            </div>

            <h2>
              Posts we analyzed to give you these insights.
            </h2>
          </div>

          <span>
            {posts.length} REAL POSTS
          </span>
        </div>

        <div className="trends-content-grid">
          {posts.slice(0, 8).map((post, index) => (
            <PostCard
              key={
                post.id ||
                post.post_id ||
                post.post_url ||
                `${post.username || 'post'}-${index}`
              }
              post={post}
            />
          ))}

          {posts.length === 0 && (
            <div className="trends-content-empty">
              <Sparkles size={22} />

              <p>
                {trends.apify_error ||
                  'No relevant Instagram posts are available to display yet.'}
              </p>
            </div>
          )}
        </div>
      </section>

      {/* TRENDING HASHTAGS TO TRY (SECONDARY SECTION AT BOTTOM) */}
      <section className="trends-dashboard-card" style={{ marginTop: 20 }}>
        <div className="trends-dashboard-header">
          <div>
            <div className="trends-card-kicker">
              <TrendingUp size={12} />
              HASHTAGS TO TRY
            </div>

            <h2>
              Trending hashtags you can try.
            </h2>

            <p>
              Secondary hashtag ideas observed across the analyzed posts in your category.
            </p>
          </div>

          <div className="trends-count-pill">
            {topTags.length} hashtags
          </div>
        </div>

        <div className="trends-topic-list">
          {visibleTopTags.map((item, index) => (
            <TrendCard
              key={item.tag || item.hashtag || index}
              tag={item.tag || item.hashtag}
              engagement={item.avg_engagement}
              count={item.count}
              index={index}
              maxEngagement={maxEngagement}
            />
          ))}

          {topTags.length === 0 && (
            <div className="trends-empty">
              <Sparkles size={22} />

              <p>
                {trends.apify_error
                  ? 'Trending hashtags could not be extracted from the available data.'
                  : 'No hashtag suggestions available yet.'}
              </p>
            </div>
          )}
        </div>
      </section>

      {/* AI ACTION */}
      <section className="trends-action-card">
        <div className="trends-action-left">
          <div className="trends-action-icon">
            <Sparkles size={19} />
          </div>

          <div>
            <div className="trends-card-kicker">
              AI CREATIVE ENGINE
            </div>

            <h2>
              Turn these signals into
              <span> content ideas.</span>
            </h2>

            <p>
              Use the available trend signals and brand context
              to generate targeted Reel concepts for{' '}
              <strong>{brand?.name || 'your brand'}</strong>.
            </p>
          </div>
        </div>

        <button
          onClick={onGenerate}
          disabled={generating}
          className="trends-action-button"
        >
          {generating ? (
            <>
              <Sparkles
                size={15}
                className="animate-pulse"
              />
              Reading signals...
            </>
          ) : (
            <>
              Generate concepts
              <ArrowRight size={16} />
            </>
          )}
        </button>
      </section>
    </div>
  )
}
