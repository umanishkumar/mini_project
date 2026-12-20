import { useEffect, useState } from 'react'
import { Clock, Database, RefreshCw } from 'lucide-react'
import { api } from '../api.js'

export default function DataStatusPage({ brand, brandId }) {
  const [status, setStatus] = useState(null)
  const [running, setRunning] = useState(false)
  const [message, setMessage] = useState('')

  function loadStatus() {
    api.getDataStatus(brandId)
      .then(setStatus)
      .catch(() => {})
  }

  useEffect(() => {
    loadStatus()
  }, [brandId])

  async function handleRunCollector() {
    if (!brand) {
      setMessage('Save a brand profile with hashtags first to run the incremental collector.')
      return
    }
    setRunning(true)
    setMessage('')
    try {
      const res = await api.runCollector(brand)
      setMessage(
        `Collector finished: ${res.fetched} fetched, ${res.new_posts} new, ${res.deduped_skipped} deduped, ${res.snapshots_added} snapshots.`
      )
      loadStatus()
    } catch (err) {
      setMessage(err.message || 'Collector failed.')
    } finally {
      setRunning(false)
    }
  }

  const collections = status?.collections || {}

  return (
    <div className="page-container" style={{ maxWidth: 1040, margin: '0 auto', padding: 24 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12, marginBottom: 20 }}>
        <div>
          <div className="ideas-kicker">
            <Database size={13} />
            STORAGE &amp; DATA FRESHNESS STATUS
          </div>
          <h1 style={{ fontSize: 26, fontWeight: 700, marginTop: 6 }}>
            BrandPulse Data Pipeline Status
          </h1>
          <p style={{ opacity: 0.78, fontSize: 13.5, marginTop: 4 }}>
            Active store: <strong>{(status?.backend || 'json').toUpperCase()}</strong> · Scheduler:{' '}
            <strong>
              {status?.scheduler?.running
                ? `Active (every ${status.scheduler.interval_hours}h)`
                : `Configured (${status?.scheduler?.interval_hours || 6}h)`}
            </strong>
            {' · '}Worker Last Run: <strong>{status?.worker?.last_run || 'Not run yet'}</strong>
            {' · '}Next Run: <strong>{status?.worker?.next_run || 'N/A'}</strong>
          </p>
        </div>

        <button
          type="button"
          onClick={handleRunCollector}
          disabled={running}
          className="trends-hero-button"
        >
          <RefreshCw size={14} className={running ? 'animate-spin' : ''} />
          {running ? 'Collecting...' : 'Run Incremental Collector'}
        </button>
      </div>

      {message && (
        <div
          style={{
            padding: 12,
            borderRadius: 10,
            background: 'rgba(109, 101, 173, 0.16)',
            border: '1px solid rgba(109, 101, 173, 0.4)',
            marginBottom: 16,
            fontSize: 13,
          }}
        >
          {message}
        </div>
      )}

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: 12,
          marginBottom: 20,
        }}
      >
        <div style={{ padding: 16, borderRadius: 14, background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.1)' }}>
          <div style={{ fontSize: 11, opacity: 0.65 }}>LAST REFRESH</div>
          <div style={{ fontWeight: 700, fontSize: 14, marginTop: 4 }}>
            <Clock size={13} style={{ display: 'inline', marginRight: 6 }} />
            {status?.last_refresh ? new Date(status.last_refresh).toLocaleString() : 'Not collected yet'}
          </div>
        </div>

        <div style={{ padding: 16, borderRadius: 14, background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.1)' }}>
          <div style={{ fontSize: 11, opacity: 0.65 }}>NEWEST POST</div>
          <div style={{ fontWeight: 700, fontSize: 14, marginTop: 4 }}>
            {status?.newest_post || 'No posts yet'}
          </div>
        </div>

        <div style={{ padding: 16, borderRadius: 14, background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.1)' }}>
          <div style={{ fontSize: 11, opacity: 0.65 }}>OLDEST POST</div>
          <div style={{ fontWeight: 700, fontSize: 14, marginTop: 4 }}>
            {status?.oldest_post || 'No posts yet'}
          </div>
        </div>
      </div>

      <div
        style={{
          padding: 18,
          borderRadius: 16,
          background: 'rgba(255,255,255,0.03)',
          border: '1px solid rgba(255,255,255,0.1)',
        }}
      >
        <h2 style={{ fontSize: 15, fontWeight: 700, marginBottom: 12 }}>Collection Row Counts</h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 10 }}>
          {Object.entries(collections).map(([name, count]) => (
            <div
              key={name}
              style={{
                padding: '10px 12px',
                borderRadius: 10,
                background: 'rgba(255,255,255,0.04)',
                display: 'flex',
                justifyContent: 'space-between',
                fontSize: 13,
              }}
            >
              <span>{name}</span>
              <strong>{count}</strong>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
