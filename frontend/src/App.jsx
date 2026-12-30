import { lazy, Suspense, useEffect, useState } from 'react'
import { api, setAuthToken, AUTH_EXPIRED_EVENT } from './api.js'

import BrandSetup from './components/BrandSetup.jsx'
import TrendFeed from './components/TrendFeed.jsx'
import IdeaCards from './components/IdeaCards.jsx'
const ENABLE_PAUSED = import.meta.env.VITE_ENABLE_PAUSED === 'true'
const VideoStudio = ENABLE_PAUSED ? lazy(() => import('./components/VideoStudio.jsx')) : null
const DirectScriptStudio = ENABLE_PAUSED ? lazy(() => import('./components/DirectScriptStudio.jsx')) : null
const CreatorStudioPanel = lazy(() => import('./components/CreatorStudioPanel.jsx'))
const BrandOnboarding = lazy(() => import('./components/BrandOnboarding.jsx'))
const DataStatusPage = lazy(() => import('./components/DataStatusPage.jsx'))
const CompetitorsPage = ENABLE_PAUSED ? lazy(() => import('./components/CompetitorsPage.jsx')) : null
const ModelPage = lazy(() => import('./components/ModelPage.jsx'))
const AdminPipelinePage = lazy(() => import('./components/AdminPipelinePage.jsx'))
import LoginScreen from './components/LoginScreen.jsx'
const IntelligenceRadar = ENABLE_PAUSED ? lazy(() => import('./components/IntelligenceRadar.jsx')) : null
import ContentPolicyModal from './components/ContentPolicyModal.jsx'

import {
  LayoutDashboard,
  BriefcaseBusiness,
  TrendingUp,
  Lightbulb,
  Clapperboard,
  Database,
  FileText,
  ShieldCheck,
  LogOut,
  Repeat,
  Check,
  Circle,
  Sparkles,
  Zap,
  Activity,
  ArrowUpRight,
  Plus,
  Play,
  BarChart3,
  WandSparkles,
} from 'lucide-react'

// ============================================================
// NAVIGATION
// ============================================================

const NAV_ITEMS = [
  { id: 0, label: 'Overview', icon: LayoutDashboard },
  { id: 1, label: 'Brand', icon: BriefcaseBusiness },
  { id: 2, label: 'Trends', icon: TrendingUp },
  { id: 3, label: 'Ideas', icon: Lightbulb },
  { id: 5, label: 'Script Studio', icon: FileText },
  ...(ENABLE_PAUSED ? [{ id: 7, label: 'Competitors', icon: BarChart3 }] : []),
  { id: 6, label: 'Data Status', icon: Database, adminOnly: true },
  { id: 8, label: 'Models', icon: Sparkles, adminOnly: true },
  { id: 9, label: 'Admin Pipeline', icon: Activity, adminOnly: true },
]

// ============================================================
// BRAND MARK
// ============================================================

function BrandMark() {
  return (
    <div className="dashboard-brand">
      <div className="dashboard-brand-mark">
        <Zap size={15} strokeWidth={2.7} />
      </div>

      <div>
        <div className="dashboard-brand-name">
          Brand<span>Pulse</span>
        </div>

        <div className="dashboard-brand-subtitle">
          AI MARKETING INTELLIGENCE
        </div>
      </div>
    </div>
  )
}

// ============================================================
// SIDEBAR
// ============================================================

function Sidebar({ step, onNavigate, brand, ideas = [], session, onSwitchMode, onLogout, onOpenPolicy }) {
  const baseItems = session?.mode === 'script_only'
    ? NAV_ITEMS.filter((item) => item.id === 5)
    : NAV_ITEMS
  const navItems = baseItems.filter((item) => !item.adminOnly || session?.is_admin)

  return (
    <aside className="dashboard-sidebar">

      <div className="sidebar-top">

        <BrandMark />

        <div className="sidebar-section-label">
          {session?.mode === 'script_only' ? 'SCRIPT-ONLY MODE' : 'WORKSPACE'}
        </div>

        <nav className="sidebar-nav">

          {navItems.map((item) => {

            const Icon = item.icon

            const active = item.id === step

            const available =
              item.id === 0 ||
              item.id === 1 ||
              item.id === 5 ||
              item.id === 6 ||
              item.id === 7 ||
              item.id === 8 ||
              (item.id === 9 && session?.is_admin) ||
              (item.id === 2 && brand) ||
              (item.id === 3 && brand && ideas?.length > 0) ||
              (item.id === 4 && brand)

            return (
              <button
                key={item.id}
                type="button"
                aria-label={item.label}
                className={`sidebar-nav-item ${active ? 'active' : ''
                  }`}
                disabled={!available}
                onClick={() => {
                  if (available) {
                    onNavigate(item.id)
                  }
                }}
              >

                <Icon size={17} strokeWidth={1.9} />

                <span>
                  {item.label}
                </span>

                {active && (
                  <span className="sidebar-active-indicator" />
                )}

              </button>
            )
          })}

        </nav>

      </div>

      <div className="sidebar-bottom">

        <div className="sidebar-divider" />

        {ENABLE_PAUSED && (
          <button
            type="button"
            className="sidebar-nav-item"
            onClick={onSwitchMode}
          >
            <Repeat size={17} strokeWidth={1.9} />
            <span>{session?.mode === 'script_only' ? 'Switch to Full Suite' : 'Script-Only Mode'}</span>
          </button>
        )}

        <button
          type="button"
          className="sidebar-nav-item"
          onClick={onOpenPolicy}
        >
          <ShieldCheck size={17} strokeWidth={1.9} />
          <span>Content Policy</span>
        </button>

        <button
          type="button"
          className="sidebar-nav-item"
          onClick={onLogout}
        >
          <LogOut size={17} strokeWidth={1.9} />
          <span>Switch Customer</span>
        </button>

        {brand && (

          <div className="sidebar-brand-card">

            <div className="sidebar-brand-avatar">
              {brand.name?.charAt(0)?.toUpperCase() || 'B'}
            </div>

            <div className="sidebar-brand-info">

              <span className="sidebar-brand-label">
                ACTIVE BRAND
              </span>

              <strong>
                {brand.name}
              </strong>

            </div>

          </div>

        )}

      </div>
    </aside>
  )
}

// ============================================================
// TOPBAR
// ============================================================

function Topbar({ step, brand, onOpenGuard }) {

  const titles = [
    'Marketing intelligence',
    'Brand workspace',
    '30-day market trends',
    'AI content concepts',
    'Video production guide',
    'Direct Script Studio',
    'Data & Freshness Status',
    'Competitor Discovery',
    'ML Models & Evaluation',
    'Admin Pipeline',
  ]

  return (
    <header className="dashboard-topbar">

      <div className="topbar-page-title">

        <span className="topbar-eyebrow">
          {titles[step] || 'Overview'}
        </span>

        {brand && (
          <span className="topbar-brand">
            {brand.name}
          </span>
        )}

      </div>

      <div className="topbar-actions">

        <button
          type="button"
          onClick={onOpenGuard}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            padding: '6px 12px',
            borderRadius: 999,
            border: '1px solid rgba(74, 222, 128, 0.35)',
            background: 'rgba(74, 222, 128, 0.1)',
            color: '#4ade80',
            fontSize: 12,
            fontWeight: 600,
            cursor: 'pointer',
          }}
        >
          <ShieldCheck size={14} />
          <span>Guard Shield</span>
        </button>

        <div className="topbar-profile">

          <div className="topbar-avatar">
            {brand?.name?.charAt(0)?.toUpperCase() || 'B'}
          </div>

          <div className="topbar-profile-copy">

            <strong>
              Brand workspace
            </strong>

            <span>
              AI marketing
            </span>

          </div>

        </div>

      </div>

    </header>
  )
}

// ============================================================
// WORKFLOW PROGRESS
// ============================================================

function WorkflowProgress({ step }) {

  const stages = [
    'Overview',
    'Brand',
    'Signals',
    'Concepts',
    'Studio',
  ]

  return (
    <div className="workflow-progress">

      {stages.map((stage, index) => {

        const done = index < step
        const active = index === step

        return (
          <div
            key={stage}
            className="workflow-progress-item"
          >

            <div
              className={`workflow-progress-circle ${done ? 'done' : ''
                } ${active ? 'active' : ''}`}
            >

              {done ? (
                <Check
                  size={11}
                  strokeWidth={3}
                />
              ) : (
                index + 1
              )}

            </div>

            <span
              className={
                active
                  ? 'active'
                  : ''
              }
            >
              {stage}
            </span>

            {index < stages.length - 1 && (
              <div className="workflow-progress-line" />
            )}

          </div>
        )
      })}

    </div>
  )
}

// ============================================================
// OVERVIEW METRIC
// ============================================================

function OverviewMetric({
  icon,
  label,
  value,
  description,
  tone = 'cyan',
}) {

  return (
    <div className={`overview-metric overview-metric-${tone}`}>

      <div className="overview-metric-top">

        <div className="overview-metric-icon">
          {icon}
        </div>

        <ArrowUpRight size={15} />

      </div>

      <div className="overview-metric-value">
        {value}
      </div>

      <div className="overview-metric-label">
        {label}
      </div>

      <div className="overview-metric-description">
        {description}
      </div>

    </div>
  )
}

// ============================================================
// OVERVIEW
// ============================================================

function Overview({
  brand,
  trends,
  ideas,
  videoBlueprint,
  onNavigate,
}) {

  const trendSignals = Array.isArray(trends?.top_hashtags)
    ? trends.top_hashtags
    : []

  return (
    <div className="overview-page">

      {/* HERO */}

      <section className="overview-hero">
        <div className="overview-hero-copy">

          <div className="overview-kicker">
            <span className="overview-kicker-mark" />
            MARKETING INTELLIGENCE WORKSPACE
          </div>

          <h1>
            Marketing intelligence.
            <br />
            <span>Built for action.</span>
          </h1>

          <p>
            Discover opportunities, understand relevant trends and turn
            marketing insight into content your brand can execute.
          </p>

          <div className="overview-hero-actions">
            <button
              type="button"
              className="overview-primary-action"
              onClick={() => onNavigate(brand ? 2 : 1)}
            >
              <Plus size={16} />
              {brand ? 'Explore trends' : 'Set up your brand'}
              <ArrowUpRight size={14} />
            </button>
            <span>INSIGHT → CONCEPT → PRODUCTION</span>
          </div>
        </div>

        <div className="overview-hero-visual" aria-hidden="true">
          <div className="overview-hero-orbit overview-hero-orbit-one" />
          <div className="overview-hero-orbit overview-hero-orbit-two" />
          <svg viewBox="0 0 520 230" preserveAspectRatio="none">
            <path d="M0 151 C70 151 69 75 136 75 S200 179 263 179 322 54 390 54 451 150 520 150" />
            <path d="M0 173 C73 173 79 105 139 105 S202 198 263 198 330 79 390 79 455 172 520 172" />
          </svg>
          <span className="overview-hero-visual-tag">SIGNAL / 01</span>
          <span className="overview-hero-visual-tag overview-hero-visual-tag-bottom">STRATEGY BEFORE ACTION</span>
          <div className="overview-hero-visual-core">
            <Sparkles size={20} />
          </div>
        </div>
      </section>

      <section className="overview-radar-panel">
        <div className="overview-radar-copy">
          <span className="overview-card-eyebrow">THE BRANDPULSE METHOD</span>
          <h2>
            {brand
              ? `A clearer signal for ${brand.name}.`
              : 'Find the signal in the noise.'}
          </h2>
          <p>
            Brand context, audience signals and creative direction meet in one
            focused workspace. Start with what your market is responding to.
          </p>
          <div className="overview-radar-legend">
            <span><i /> Brand context</span>
            <span><i /> Market signals</span>
            <span><i /> Content direction</span>
          </div>
        </div>
        {ENABLE_PAUSED && IntelligenceRadar && (
          <Suspense fallback={null}>
            <IntelligenceRadar
              brandName={brand?.name}
              signals={trendSignals}
            />
          </Suspense>
        )}
        <div className="overview-radar-caption">
          {ENABLE_PAUSED ? 'DIAGNOSTIC RADAR / BRANDPULSE' : 'CORE WORKFLOW: COLLECT -> CLEAN -> CLASSIFY -> TRENDS -> IDEAS'}
        </div>
      </section>

      {/* METRICS */}

      <div className="overview-metrics">

        <OverviewMetric
          icon={<BarChart3 size={17} />}
          label="Posts analysed"
          value={trends?.total_posts ?? '—'}
          description={
            trends
              ? 'Instagram posts in latest analysis'
              : 'Set up your brand to analyse trends'
          }
          tone="cyan"
        />

        <OverviewMetric
          icon={<TrendingUp size={17} />}
          label="Market signals"
          value={
            trends
              ? trendSignals.length
              : '—'
          }
          description={
            trends
              ? 'Hashtag signals detected'
              : 'No trend analysis yet'
          }
          tone="purple"
        />

        <OverviewMetric
          icon={<WandSparkles size={17} />}
          label="Creative ideas"
          value={ideas.length || '—'}
          description={
            ideas.length
              ? 'AI concepts ready'
              : 'Generate from trends'
          }
          tone="green"
        />

        <OverviewMetric
          icon={<Play size={17} />}
          label="Production guide"
          value={videoBlueprint ? 'Ready' : '—'}
          description={
            videoBlueprint
              ? 'Your filming plan is prepared'
              : 'Select a concept to create a guide'
          }
          tone="coral"
        />

      </div>

      {/* MAIN GRID */}

      <div className="overview-grid">

        {/* WORKSPACE CARD */}

        <section className="overview-workspace-card">

          <div className="overview-card-header">

            <div>
              <span className="overview-card-eyebrow">
                WORKSPACE
              </span>

              <h2>
                {brand
                  ? 'Continue your workflow'
                  : 'Start with your brand'}
              </h2>
            </div>

            <Activity size={18} />

          </div>

          {brand ? (

            <div className="overview-workflow-list">

              <button
                type="button"
                onClick={() => onNavigate(1)}
              >
                <div className="overview-workflow-number">
                  01
                </div>

                <div>
                  <strong>
                    Brand profile
                  </strong>

                  <span>
                    Your brand context is ready
                  </span>
                </div>

                <ArrowUpRight size={17} />
              </button>

              <button
                type="button"
                onClick={() => onNavigate(2)}
              >
                <div className="overview-workflow-number">
                  02
                </div>

                <div>
                  <strong>
                    Market signals
                  </strong>

                  <span>
                    Explore what your audience is watching
                  </span>
                </div>

                <ArrowUpRight size={17} />
              </button>

              <button
                type="button"
                disabled={!ideas.length}
                onClick={() => onNavigate(3)}
              >
                <div className="overview-workflow-number">
                  03
                </div>

                <div>
                  <strong>
                    Creative ideas
                  </strong>

                  <span>
                    {ideas.length
                      ? `${ideas.length} concepts generated`
                      : 'Generate ideas from trends'}
                  </span>
                </div>

                <ArrowUpRight size={17} />
              </button>

              <button
                type="button"
                disabled={!ideas.length}
                onClick={() => onNavigate(4)}
              >
                <div className="overview-workflow-number">
                  04
                </div>

                <div>
                  <strong>
                    Video studio
                  </strong>

                  <span>
                    Turn a concept into a Reel
                  </span>
                </div>

                <ArrowUpRight size={17} />
              </button>

            </div>

          ) : (

            <div className="overview-empty-state">

              <div className="overview-empty-icon">
                <BriefcaseBusiness size={22} />
              </div>

              <div>
                <strong>
                  Your workspace is empty
                </strong>

                <p>
                  Tell BrandPulse about your brand to unlock
                  last 30 days of trends, AI concepts and video creation.
                </p>
              </div>

              <button
                type="button"
                onClick={() => onNavigate(1)}
              >
                Set up brand
                <ArrowUpRight size={15} />
              </button>

            </div>

          )}

        </section>

        {/* AI INSIGHT */}

        <section className="overview-insight-card">

          <div className="overview-insight-orb">
            <Sparkles size={20} />
          </div>

          <span className="overview-card-eyebrow">
            AI INSIGHT
          </span>

          <h2>
            Your creative intelligence layer.
          </h2>

          <p>
            BrandPulse connects 30-day market signals with
            your brand context to help you discover content
            opportunities before you create.
          </p>

          <div className="overview-funnel" aria-label="Marketing workflow from signals to concepts to production">
            <div className="overview-funnel-layer overview-funnel-layer-one">
              <span>01</span>
              <strong>Market signals</strong>
            </div>
            <div className="overview-funnel-layer overview-funnel-layer-two">
              <span>02</span>
              <strong>Content concepts</strong>
            </div>
            <div className="overview-funnel-layer overview-funnel-layer-three">
              <span>03</span>
              <strong>Production guide</strong>
            </div>
          </div>

        </section>

      </div>

      {/* QUICK ACTIONS */}

      <section className="overview-actions-section">

        <div className="overview-section-heading">

          <div>
            <span className="overview-card-eyebrow">
              QUICK ACTIONS
            </span>

            <h2>
              What do you want to do?
            </h2>
          </div>

        </div>

        <div className="overview-action-grid">

          <button
            type="button"
            onClick={() => onNavigate(1)}
          >
            <BriefcaseBusiness size={18} />

            <div>
              <strong>
                Manage brand
              </strong>

              <span>
                Update your brand context
              </span>
            </div>

            <ArrowUpRight size={16} />
          </button>

          <button
            type="button"
            disabled={!brand}
            onClick={() => onNavigate(2)}
          >
            <TrendingUp size={18} />

            <div>
              <strong>
                Explore trends
              </strong>

              <span>
                Analyse last 30 days trends
              </span>
            </div>

            <ArrowUpRight size={16} />
          </button>

          <button
            type="button"
            disabled={!brand}
            onClick={() => onNavigate(3)}
          >
            <Lightbulb size={18} />

            <div>
              <strong>
                Generate ideas
              </strong>

              <span>
                Turn signals into concepts
              </span>
            </div>

            <ArrowUpRight size={16} />
          </button>

          <button
            type="button"
            disabled={!ideas.length}
            onClick={() => onNavigate(4)}
          >
            <Clapperboard size={18} />

            <div>
              <strong>
                Open studio
              </strong>

              <span>
                Build your next Reel
              </span>
            </div>

            <ArrowUpRight size={16} />
          </button>

        </div>

      </section>

    </div>
  )
}

// ============================================================
// TOAST
// ============================================================

function Toast({ msg, type }) {

  if (!msg) return null

  return (

    <div
      className={`dashboard-toast ${type === 'error'
        ? 'error'
        : ''
        }`}
    >

      <div className="dashboard-toast-icon">

        {type === 'error'
          ? <Circle size={14} />
          : <Check size={14} />
        }

      </div>

      <span>
        {msg}
      </span>

    </div>
  )
}

// ============================================================
// LOADING OVERLAY
// ============================================================

function LoadingOverlay() {

  return (

    <div className="dashboard-loading">

      <div className="dashboard-loading-card">

        <div className="dashboard-loading-icon">

          <div className="loading-ring ring-one" />
          <div className="loading-ring ring-two" />

          <div className="loading-core">
            <Sparkles size={23} />
          </div>

        </div>

        <div className="dashboard-loading-copy">

          <div className="dashboard-eyebrow">
            <span className="live-dot" />
            LIVE DATA
          </div>

          <h2>
            Reading the market
          </h2>

          <p>
            Scanning Instagram signals via Apify...
          </p>

        </div>

      </div>

    </div>
  )
}

// ============================================================
// MAIN APP
// ============================================================

export default function App() {

  // 0 = Overview
  // 1 = Brand
  // 2 = Trends
  // 3 = Ideas
  // 4 = Video

  function readStored(key, fallback) {
    try {
      const raw = localStorage.getItem(key)
      return raw ? JSON.parse(raw) : fallback
    } catch {
      return fallback
    }
  }

  const [session, setSession] = useState(() => readStored('brandpulse_session', null))

  const customerKey = (session?.username || session?.customerName)
    ? (session.username || session.customerName).toLowerCase().replace(/[^a-z0-9]+/g, '_')
    : 'default'

  const [step, setStep] = useState(() => {
    if (typeof window !== 'undefined' && window.location.pathname === '/admin/pipeline' && session?.is_admin) {
      return 9
    }
    return session?.mode === 'script_only' ? 5 : 0
  })

  const [brand, setBrand] = useState(() => readStored(`brandpulse_brand_${customerKey}`, null))

  const [trends, setTrends] = useState(() => readStored(`brandpulse_trends_${customerKey}`, null))

  const [ideas, setIdeas] = useState(() => readStored(`brandpulse_ideas_${customerKey}`, []))

  useEffect(() => {
    try {
      if (session) localStorage.setItem('brandpulse_session', JSON.stringify(session))
      else localStorage.removeItem('brandpulse_session')
    } catch {}
  }, [session])

  useEffect(() => {
    if (!session || session.mode === 'script_only' || session.isNewAccount) return
    if (!brand) {
      api.getBrand()
        .then((saved) => {
          if (
            saved &&
            saved.name &&
            saved.name.trim().toLowerCase() === session.customerName.trim().toLowerCase()
          ) {
            setBrand(saved)
          }
        })
        .catch(() => {})
    }
  }, [session])

  useEffect(() => {
    if (!session) return
    try {
      if (brand) localStorage.setItem(`brandpulse_brand_${customerKey}`, JSON.stringify(brand))
    } catch {}
  }, [brand, customerKey, session])

  useEffect(() => {
    if (!session) return
    try {
      if (trends) localStorage.setItem(`brandpulse_trends_${customerKey}`, JSON.stringify(trends))
    } catch {}
  }, [trends, customerKey, session])

  useEffect(() => {
    if (!session) return
    try {
      if (Array.isArray(ideas) && ideas.length > 0) {
        localStorage.setItem(`brandpulse_ideas_${customerKey}`, JSON.stringify(ideas))
      }
    } catch {}
  }, [ideas, customerKey, session])

  function handleLogin({ customerName, username, brand_id, is_admin, mode, isNewAccount }) {
    const key = (username || customerName).toLowerCase().replace(/[^a-z0-9]+/g, '_')
    setSession({
      customerName,
      username,
      brand_id,
      is_admin: Boolean(is_admin),
      mode,
      isNewAccount: Boolean(isNewAccount),
    })
    if (isNewAccount) {
      try {
        localStorage.removeItem(`brandpulse_brand_${key}`)
        localStorage.removeItem(`brandpulse_trends_${key}`)
        localStorage.removeItem(`brandpulse_ideas_${key}`)
      } catch {}
      setBrand(null)
      setTrends(null)
      setIdeas([])
      setSelectedIdea(null)
      setVideoBlueprint(null)
      setStep(mode === 'script_only' ? 5 : 1)
    } else {
      setBrand(readStored(`brandpulse_brand_${key}`, null))
      setTrends(readStored(`brandpulse_trends_${key}`, null))
      setIdeas(readStored(`brandpulse_ideas_${key}`, []))
      setSelectedIdea(null)
      setVideoBlueprint(null)
      setStep(mode === 'script_only' ? 5 : 0)
    }
  }

  function handleSwitchMode() {
    if (!session) return
    const nextMode = session.mode === 'script_only' ? 'full' : 'script_only'
    setSession({ ...session, mode: nextMode })
    setStep(nextMode === 'script_only' ? 5 : 0)
  }

  function handleLogout() {
    setAuthToken('')
    setSession(null)
    setBrand(null)
    setTrends(null)
    setIdeas([])
    setSelectedIdea(null)
    setVideoBlueprint(null)
    setStep(0)
  }

  // Backend returns 401 for expired/invalid JWTs: api.js clears the token and fires this event.
  useEffect(() => {
    const onExpired = () => handleLogout()
    window.addEventListener(AUTH_EXPIRED_EVENT, onExpired)
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, onExpired)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const [jobId, setJobId] = useState(null)

  const [selectedIdea, setSelectedIdea] = useState(null)

  const [videoBlueprint, setVideoBlueprint] = useState(null)

  const [loadingTrends, setLoadingTrends] =
    useState(false)

  const [loadingIdeas, setLoadingIdeas] =
    useState(false)

  const [loadingVideo, setLoadingVideo] =
    useState(false)

  const [regenerating, setRegenerating] =
    useState(false)

  const [toast, setToast] =
    useState(null)

  const [policyOpen, setPolicyOpen] = useState(false)

  // ==========================================================
  // TOAST
  // ==========================================================

  function showToast(
    msg,
    type = 'success'
  ) {

    setToast({
      msg,
      type,
    })

    setTimeout(() => {
      setToast(null)
    }, 3500)
  }

  async function handleRefreshTrends() {
    if (!brand || loadingTrends) return
    setLoadingTrends(true)
    try {
      const res = await api.getTrends(brand)
      setTrends(res)
      showToast('30-day market trends updated.')
    } catch (err) {
      showToast(err.message || 'Could not fetch trends.', 'error')
    } finally {
      setLoadingTrends(false)
    }
  }

  // ==========================================================
  // BRAND → TRENDS
  // ==========================================================

  async function handleBrandComplete(config) {

    setBrand(config)

    setIdeas([])

    setSelectedIdea(null)

    setJobId(null)

    setVideoBlueprint(null)

    setLoadingTrends(true)

    try {

      await api.saveBrand(config)

      const liveTrends =
        await api.getTrends(config)

      setTrends(liveTrends)

      showToast(
        'Brand saved. Analysing market trends from the last 30 days...'
      )

      setStep(2)

    } catch (e) {

      showToast(
        e.message ||
        'Failed to fetch trends',
        'error'
      )

      setTrends(null)

    } finally {

      setLoadingTrends(false)

    }
  }

  // ==========================================================
  // TRENDS → IDEAS
  // ==========================================================

  async function handleGenerateIdeas() {

    setLoadingIdeas(true)

    try {

      const result =
        await api.generateIdeas(
          brand,
          trends
        )

      setIdeas(
        result.ideas || []
      )

      setStep(3)

      showToast(
        'Creative concepts generated'
      )

    } catch (e) {

      showToast(
        e.message ||
        'Idea generation failed',
        'error'
      )

    } finally {

      setLoadingIdeas(false)

    }
  }

  // ==========================================================
  // REGENERATE IDEAS
  // ==========================================================

  async function handleRegenerate() {

    setRegenerating(true)

    try {

      const excludeTitles = (ideas || [])
        .map((item) => item?.title)
        .filter(Boolean)

      const result =
        await api.generateIdeas(
          brand,
          trends,
          excludeTitles
        )

      setIdeas(
        result.ideas || []
      )

      showToast(
        'Fresh concepts generated'
      )

    } catch (e) {

      showToast(
        e.message ||
        'Failed to regenerate ideas',
        'error'
      )

    } finally {

      setRegenerating(false)

    }
  }

  // ==========================================================
  // IDEA → VIDEO
  // ==========================================================

  async function handleSelectIdea(idea) {
    setSelectedIdea(idea)
    setVideoBlueprint(null)
    setJobId(null)
    setLoadingVideo(true)

    try {
      const result = await api.studioGenerate({
        brand_id: brand?.brand_id || brand?.name || 'default',
        mode: 'direct',
        user_idea: idea?.concept || idea?.title || '',
      })

      if (!result?.script) {
        throw new Error('The production script was empty.')
      }

      setVideoBlueprint(result.script)
      setStep(ENABLE_PAUSED ? 4 : 5)

      showToast('Your Reel production script is ready.')
    } catch (e) {
      showToast(
        e.message || 'Failed to prepare your production blueprint',
        'error'
      )
    } finally {
      setLoadingVideo(false)
    }
  }

  // ==========================================================
  // NAVIGATION
  // ==========================================================

  function handleNavigate(target) {
    if (typeof window !== 'undefined' && window.scrollTo) {
      window.scrollTo(0, 0)
    }

    // Overview
    if (target === 0) {
      setStep(0)
      return
    }

    // Brand
    if (target === 1) {
      setStep(1)
      return
    }

    // Trends
    if (target === 2 && brand) {
      setStep(2)
      return
    }

    // Ideas
    if (target === 3 && ideas.length > 0) {
      setStep(3)
      return
    }

    // Video
    if (target === 4 && selectedIdea && videoBlueprint) {
      setStep(4)
      return
    }

    // Script Studio, Data Status, Competitors, Models
    // (these were enabled in the sidebar but ignored here, so the clicks did nothing)
    if (target === 5 || target === 6 || target === 7 || target === 8) {
      setStep(target)
      return
    }

    if (target === 9 && session?.is_admin) {
      setStep(9)
      if (typeof window !== 'undefined' && window.history?.pushState) {
        window.history.pushState({}, '', '/admin/pipeline')
      }
      return
    }
  }

  // ==========================================================
  // START OVER
  // ==========================================================

  function handleStartOver() {

    setStep(0)

    setBrand(null)

    setTrends(null)

    setIdeas([])

    setJobId(null)

    setSelectedIdea(null)

    setVideoBlueprint(null)
  }

  // ==========================================================
  // CURRENT PAGE
  // ==========================================================

  function renderPage() {

    // --------------------------------------------------------
    // OVERVIEW
    // --------------------------------------------------------

    if (step === 0) {

      return (
        <Overview
          brand={brand}
          trends={trends}
          ideas={ideas}
          videoBlueprint={videoBlueprint}
          onNavigate={handleNavigate}
        />
      )
    }

    // --------------------------------------------------------
    // BRAND
    // --------------------------------------------------------

    if (step === 1) {

      return (
        <div>
          <BrandOnboarding
            brandId={brand?.brand_id || session?.brand_id}
            defaultBrandName={brand?.name || session?.customerName || ''}
            onConfirmed={(confirmedBrand) => {
              handleBrandComplete(confirmedBrand)
            }}
          />
          <BrandSetup
            key={customerKey}
            brand={brand}
            onComplete={(cfg) =>
              handleBrandComplete({ ...cfg, brand_id: brand?.brand_id || session?.brand_id })
            }
          />
        </div>
      )
    }

    // --------------------------------------------------------
    // TRENDS
    // --------------------------------------------------------

    if (step === 2 && brand) {

      return (
        <TrendFeed
          brand={brand}
          trends={trends}
          onGenerate={handleGenerateIdeas}
          generating={loadingIdeas}
          onRefreshTrends={handleRefreshTrends}
          refreshingTrends={loadingTrends}
        />
      )
    }

    // --------------------------------------------------------
    // IDEAS
    // --------------------------------------------------------

    if (step === 3) {

      return (
        <IdeaCards
          brand={brand}
          ideas={ideas}
          onSelectIdea={handleSelectIdea}
          loading={loadingVideo}
          onRegenerate={handleRegenerate}
          regenerating={regenerating}
        />
      )
    }

    // --------------------------------------------------------
    // VIDEO
    // --------------------------------------------------------

    if (step === 4 && ENABLE_PAUSED && VideoStudio) {

      return (
        <VideoStudio
          brand={brand}
          idea={selectedIdea}
          blueprint={videoBlueprint}
          onStartOver={handleStartOver}
        />
      )
    }

    if (step === 5) {
      return (
        <div className="space-y-6">
          <CreatorStudioPanel
            brand={{
              ...(brand || {}),
              brand_id: brand?.brand_id || session?.brand_id || 'default_brand',
              name: brand?.name || session?.customerName || '',
            }}
            opportunities={trends?.opportunities || []}
          />
        </div>
      )
    }

    if (step === 6) {
      return (
        <DataStatusPage
          brand={brand}
          brandId={brand?.brand_id || session?.brand_id}
        />
      )
    }

    if (step === 7 && ENABLE_PAUSED && CompetitorsPage) {
      return (
        <CompetitorsPage
          brand={brand}
          brandId={brand?.brand_id || session?.brand_id}
        />
      )
    }

    if (step === 8) {
      return <ModelPage brand={brand} />
    }

    if (step === 9 && session?.is_admin) {
      return <AdminPipelinePage />
    }

    return null
  }

  // ==========================================================
  // RENDER
  // ==========================================================

  if (!session) {
    return <LoginScreen onLogin={handleLogin} />
  }

  return (
    <div className="brandpulse-dashboard">

      <Sidebar
        step={step}
        onNavigate={
          handleNavigate
        }
        brand={brand || (session ? { name: session.customerName } : null)}
        ideas={ideas}
        session={session}
        onSwitchMode={handleSwitchMode}
        onLogout={handleLogout}
        onOpenPolicy={() => setPolicyOpen(true)}
      />

      <ContentPolicyModal open={policyOpen} onClose={() => setPolicyOpen(false)} />

      <div className="dashboard-main">

        <Topbar
          step={step}
          brand={brand || (session ? { name: session.customerName } : null)}
          onOpenGuard={() => setPolicyOpen(true)}
        />

        <main className="dashboard-content">

          {step > 0 && step <= 5 && (
            <WorkflowProgress
              step={step}
            />
          )}

          <Suspense fallback={<div style={{ padding: 24, color: '#94a3b8' }}>Loading...</div>}>
            {renderPage()}
          </Suspense>

        </main>

      </div>

      {loadingTrends && (
        <LoadingOverlay />
      )}

      {toast && (
        <Toast
          msg={toast.msg}
          type={toast.type}
        />
      )}

    </div>
  )
}