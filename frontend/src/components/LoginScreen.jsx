import { useState } from 'react'
import {
  ArrowRight,
  Camera,
  FileText,
  Film,
  Instagram,
  Layers,
  Lock,
  ShieldCheck,
  Sparkles,
  UserCheck,
  Youtube,
  Zap,
} from 'lucide-react'
import { api, setAuthToken } from '../api.js'

const FLOATING_BADGES = [
  { Icon: Instagram, label: 'Instagram Reels', top: '12%', left: '8%', delay: '0s', color: '#E1306C' },
  { Icon: Youtube, label: 'YouTube Shorts', top: '18%', right: '9%', delay: '1.2s', color: '#FF0000' },
  { Icon: Camera, label: 'Creator Shoots', bottom: '16%', left: '10%', delay: '0.6s', color: '#6D65AD' },
  { Icon: Film, label: 'Long-Form Scripts', bottom: '14%', right: '10%', delay: '1.8s', color: '#DB4751' },
  { Icon: Sparkles, label: 'AI Opportunity Engine', top: '52%', left: '5%', delay: '0.9s', color: '#B8639E' },
]

export default function LoginScreen({ onLogin }) {
  const [authTab, setAuthTab] = useState('login') // 'login' | 'signup'
  const [emailOrUsername, setEmailOrUsername] = useState('')
  const [password, setPassword] = useState('')
  const [brandName, setBrandName] = useState('')
  const [workspaceMode, setWorkspaceMode] = useState('full') // 'full' | 'script_only'
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    const idVal = emailOrUsername.trim()
    if (idVal.length < 3) {
      setError('Enter a valid email or username (at least 3 characters).')
      return
    }
    const minPwLen = 8
    if (password.length < minPwLen) {
      setError(`Password must be at least ${minPwLen} characters.`)
      return
    }
    if (authTab === 'signup' && (!/[A-Za-z]/.test(password) || !/\d/.test(password))) {
      setError('Password must include at least one letter and one digit.')
      return
    }
    if (authTab === 'signup' && brandName.trim().length < 2) {
      setError('Enter your brand or workspace name (at least 2 characters).')
      return
    }

    setLoading(true)
    try {
      const res =
        authTab === 'signup'
          ? await api.signup({
              email_or_username: idVal,
              password,
              brand_name: brandName.trim(),
            })
          : await api.login({
              email_or_username: idVal,
              password,
            })

      if (res?.access_token) {
        setAuthToken(res.access_token)
      }
      onLogin({
        customerName: res.brand_name,
        username: res.email_or_username,
        brand_id: res.brand_id,
        is_admin: Boolean(res?.is_admin),
        access_token: res.access_token,
        mode: workspaceMode,
        isNewAccount: authTab === 'signup',
      })
    } catch (err) {
      setError(err.message || 'Authentication failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div
      style={{
        minHeight: '100vh',
        position: 'relative',
        overflow: 'hidden',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 24,
        background:
          'radial-gradient(circle at 15% 20%, rgba(109,101,173,0.18), transparent 40%), radial-gradient(circle at 85% 80%, rgba(219,71,81,0.18), transparent 42%), #0b0d17',
        color: '#f8fafc',
      }}
    >
      <style>{`
        @keyframes bpFloat {
          0%, 100% { transform: translateY(0px) rotate(0deg); }
          50% { transform: translateY(-12px) rotate(2deg); }
        }
      `}</style>

      {FLOATING_BADGES.map((badge, idx) => {
        const Icon = badge.Icon
        return (
          <div
            key={idx}
            aria-hidden="true"
            style={{
              position: 'absolute',
              top: badge.top,
              bottom: badge.bottom,
              left: badge.left,
              right: badge.right,
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              padding: '10px 14px',
              borderRadius: 999,
              background: 'rgba(255,255,255,0.04)',
              border: `1px solid ${badge.color}44`,
              boxShadow: `0 8px 28px ${badge.color}22`,
              color: '#f8fafc',
              fontSize: 12,
              fontWeight: 600,
              opacity: 0.78,
              pointerEvents: 'none',
              animation: `bpFloat 5.5s ease-in-out ${badge.delay} infinite`,
            }}
          >
            <Icon size={16} style={{ color: badge.color }} />
            <span>{badge.label}</span>
          </div>
        )
      })}

      <div
        style={{
          position: 'relative',
          zIndex: 2,
          width: '100%',
          maxWidth: 680,
          padding: 32,
          borderRadius: 20,
          border: '1px solid rgba(255,255,255,0.12)',
          background: 'rgba(19, 22, 36, 0.94)',
          boxShadow: '0 24px 60px rgba(0,0,0,0.45)',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 18 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div className="dashboard-brand-mark">
              <Zap size={16} strokeWidth={2.7} />
            </div>
            <div>
              <div style={{ fontWeight: 800, fontSize: 20 }}>
                Brand<span style={{ color: '#db4751' }}>Pulse</span>
              </div>
              <div style={{ fontSize: 11, letterSpacing: '0.08em', opacity: 0.65 }}>
                WORKSPACE AUTHENTICATION
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 6, background: 'rgba(255,255,255,0.05)', padding: 4, borderRadius: 10 }}>
            <button
              type="button"
              onClick={() => { setAuthTab('login'); setError('') }}
              style={{
                padding: '6px 14px',
                borderRadius: 8,
                border: 'none',
                cursor: 'pointer',
                fontSize: 12,
                fontWeight: 600,
                background: authTab === 'login' ? '#db4751' : 'transparent',
                color: '#f8fafc',
              }}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => { setAuthTab('signup'); setError('') }}
              style={{
                padding: '6px 14px',
                borderRadius: 8,
                border: 'none',
                cursor: 'pointer',
                fontSize: 12,
                fontWeight: 600,
                background: authTab === 'signup' ? '#db4751' : 'transparent',
                color: '#f8fafc',
              }}
            >
              Create Account
            </button>
          </div>
        </div>

        <h1 style={{ fontSize: 23, fontWeight: 700, marginBottom: 6 }}>
          {authTab === 'login' ? 'Sign in to your brand workspace' : 'Create a new brand workspace'}
        </h1>
        <p style={{ fontSize: 13.5, opacity: 0.78, marginBottom: 20 }}>
          Keep each customer&apos;s brand setup, trends, and scripts separate, then choose Full Marketing Suite or Script Studio Only.
        </p>

        <form onSubmit={handleSubmit}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12, marginBottom: 14 }}>
            <div>
              <label style={{ display: 'block', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                Email or Username
              </label>
              <input
                className="brand-edit-input"
                value={emailOrUsername}
                maxLength={80}
                onChange={(e) => { setEmailOrUsername(e.target.value); setError('') }}
                placeholder="e.g. team@samsung.com"
              />
            </div>

            <div>
              <label style={{ display: 'block', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                Password
              </label>
              <input
                type="password"
                className="brand-edit-input"
                value={password}
                maxLength={100}
                onChange={(e) => { setPassword(e.target.value); setError('') }}
                placeholder={authTab === 'signup' ? 'Enter password (min 8 chars)' : 'Enter password (min 4 chars)'}
              />
            </div>
          </div>

          {authTab === 'signup' && (
            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                Brand / Company Name
              </label>
              <input
                className="brand-edit-input"
                value={brandName}
                maxLength={60}
                onChange={(e) => { setBrandName(e.target.value); setError('') }}
                placeholder="e.g. Samsung, Aether Skin, Nykaa"
              />
            </div>
          )}

          <div style={{ marginBottom: 20 }}>
            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 8 }}>
              Choose Your Workspace Mode
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 12 }}>
              <button
                type="button"
                onClick={() => setWorkspaceMode('full')}
                style={{
                  textAlign: 'left',
                  padding: 15,
                  borderRadius: 14,
                  cursor: 'pointer',
                  border: workspaceMode === 'full' ? '1.5px solid #db4751' : '1px solid rgba(255,255,255,0.12)',
                  background: workspaceMode === 'full' ? 'rgba(219, 71, 81, 0.14)' : 'rgba(255,255,255,0.03)',
                  color: 'inherit',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, marginBottom: 5 }}>
                  <Layers size={16} />
                  <span>Full Marketing Suite</span>
                </div>
                <p style={{ fontSize: 12, opacity: 0.78, lineHeight: 1.5, margin: 0 }}>
                  Brand setup, 30-day trend analysis, Opportunity Map, AI campaign ideas, and Video Studio.
                </p>
              </button>

              <button
                type="button"
                onClick={() => setWorkspaceMode('script_only')}
                style={{
                  textAlign: 'left',
                  padding: 15,
                  borderRadius: 14,
                  cursor: 'pointer',
                  border: workspaceMode === 'script_only' ? '1.5px solid #6d65ad' : '1px solid rgba(255,255,255,0.12)',
                  background: workspaceMode === 'script_only' ? 'rgba(109, 101, 173, 0.18)' : 'rgba(255,255,255,0.03)',
                  color: 'inherit',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, marginBottom: 5 }}>
                  <FileText size={16} />
                  <span>Script Studio Only</span>
                </div>
                <p style={{ fontSize: 12, opacity: 0.78, lineHeight: 1.5, margin: 0 }}>
                  No brand profile, hashtags, or trend sharing needed. Jump straight to guided script generation.
                </p>
              </button>
            </div>
          </div>

          {error && (
            <div className="brand-edit-error" style={{ marginBottom: 14 }}>
              {error}
            </div>
          )}

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, opacity: 0.7 }}>
              <ShieldCheck size={14} />
              <Lock size={12} />
              Salted PBKDF2 local auth + BrandPulse Guard
            </span>

            <button type="submit" disabled={loading} className="trends-hero-button">
              <UserCheck size={15} />
              {loading
                ? 'Please wait...'
                : authTab === 'login'
                  ? 'Sign In & Enter'
                  : 'Create Account & Enter'}
              <ArrowRight size={15} />
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
