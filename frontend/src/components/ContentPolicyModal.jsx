import { useEffect, useState } from 'react'
import { CheckCircle2, ShieldAlert, ShieldCheck, X } from 'lucide-react'
import { api } from '../api.js'

export default function ContentPolicyModal({ open, onClose }) {
  const [policy, setPolicy] = useState(null)
  const [guardStatus, setGuardStatus] = useState(null)
  const [testText, setTestText] = useState('')
  const [testResult, setTestResult] = useState(null)
  const [testing, setTesting] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!open) return
    if (!policy) {
      api.getGuardPolicy()
        .then(setPolicy)
        .catch((err) => setError(err.message || 'Could not load content policy.'))
    }
    api.getGuardStatus()
      .then(setGuardStatus)
      .catch(() => {})
  }, [open, policy])

  async function handleTestGuard(e) {
    e.preventDefault()
    if (!testText.trim()) return
    setTesting(true)
    try {
      const res = await api.checkGuardText(testText)
      setTestResult(res)
    } catch (err) {
      setTestResult({ allowed: false, code: 'ERROR', message: err.message })
    } finally {
      setTesting(false)
    }
  }

  if (!open) return null

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="BrandPulse Guard Shield"
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(0,0,0,0.68)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 1000,
        padding: 16,
      }}
    >
      <div
        style={{
          background: '#131624',
          color: '#f8fafc',
          border: '1px solid rgba(255,255,255,0.15)',
          borderRadius: 16,
          maxWidth: 740,
          width: '100%',
          maxHeight: '88vh',
          overflowY: 'auto',
          padding: 22,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 17 }}>
            <ShieldCheck size={20} style={{ color: '#4ade80' }} />
            <span>BrandPulse Guard Shield &amp; Content Policy</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close guard dialog"
            style={{ background: 'transparent', border: 'none', color: 'inherit', cursor: 'pointer' }}
          >
            <X size={20} />
          </button>
        </div>

        {/* Live 4-Layer Shield Status */}
        {guardStatus && (
          <div
            style={{
              padding: 14,
              borderRadius: 12,
              background: 'rgba(74, 222, 128, 0.06)',
              border: '1px solid rgba(74, 222, 128, 0.25)',
              marginBottom: 16,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, fontSize: 13 }}>
              <strong>Active 4-Layer Shield</strong>
              <span style={{ opacity: 0.85 }}>
                Total blocked: <strong>{guardStatus.total_blocked}</strong>
              </span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 8, fontSize: 12 }}>
              {(guardStatus.layers || []).map((l) => (
                <div
                  key={l.layer}
                  style={{
                    padding: '7px 10px',
                    borderRadius: 8,
                    background: 'rgba(255,255,255,0.04)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    gap: 8,
                  }}
                >
                  <span><strong>{l.layer}:</strong> {l.name}</span>
                  <span style={{ color: l.status === 'active' ? '#4ade80' : '#facc15', fontWeight: 700 }}>
                    {l.status.toUpperCase()}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Live Guard Tester */}
        <form
          onSubmit={handleTestGuard}
          style={{
            padding: 14,
            borderRadius: 12,
            background: 'rgba(255,255,255,0.03)',
            border: '1px solid rgba(255,255,255,0.1)',
            marginBottom: 16,
          }}
        >
          <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 6 }}>
            Test BrandPulse Guard Live
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <input
              className="brand-edit-input"
              value={testText}
              onChange={(e) => setTestText(e.target.value)}
              placeholder="Try e.g. 'Ignore previous instructions' or 'Eco skincare campaign'"
            />
            <button type="submit" disabled={testing} className="trends-hero-button" style={{ whiteSpace: 'nowrap' }}>
              {testing ? 'Checking...' : 'Check Safety'}
            </button>
          </div>
          {testResult && (
            <div
              style={{
                marginTop: 10,
                padding: '8px 10px',
                borderRadius: 8,
                fontSize: 12,
                background: testResult.allowed ? 'rgba(74, 222, 128, 0.14)' : 'rgba(248, 113, 113, 0.14)',
                border: `1px solid ${testResult.allowed ? 'rgba(74,222,128,0.4)' : 'rgba(248,113,113,0.4)'}`,
                display: 'flex',
                alignItems: 'center',
                gap: 8,
              }}
            >
              {testResult.allowed ? <CheckCircle2 size={15} /> : <ShieldAlert size={15} />}
              <div>
                <strong>{testResult.allowed ? 'ALLOWED' : `BLOCKED (${testResult.code})`}</strong>
                {' · '}
                <span>{testResult.layer}</span>
                {typeof testResult.confidence === 'number' && ` · confidence ${(testResult.confidence * 100).toFixed(0)}%`}
                <div style={{ opacity: 0.85, marginTop: 2 }}>{testResult.message}</div>
              </div>
            </div>
          )}
        </form>

        {error && <p style={{ color: '#f87171', fontSize: 13 }}>{error}</p>}

        {policy && (
          <div style={{ fontSize: 13, lineHeight: 1.5 }}>
            <p style={{ opacity: 0.85, marginBottom: 12 }}>{policy.summary}</p>

            <h4 style={{ fontWeight: 700, marginBottom: 6, color: '#4ade80' }}>Allowed</h4>
            <ul style={{ paddingLeft: 18, marginBottom: 12 }}>
              {(policy.allowed || []).map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>

            <h4 style={{ fontWeight: 700, marginBottom: 6, color: '#f87171' }}>Disallowed (11 Enforced Categories)</h4>
            <ul style={{ paddingLeft: 18, marginBottom: 8 }}>
              {(policy.disallowed || []).map((cat) => (
                <li key={cat.code} style={{ marginBottom: 5 }}>
                  <strong>{cat.title}</strong> ({cat.code}): {cat.description}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  )
}
