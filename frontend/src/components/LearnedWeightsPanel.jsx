import { useEffect, useState } from 'react'
import { SlidersHorizontal } from 'lucide-react'
import { api } from '../api.js'

const AXIS_LABELS = {
  momentum: "What's Trending Now",
  fit: 'Matches Your Brand',
  whitespace: 'Low Competition',
}

const MODE_LABELS = {
  default: 'Starter Balance',
  blended: 'Learning Your Style',
  learned: 'Personalized for You',
}

export default function LearnedWeightsPanel({ brandName, brandId, refreshKey = 0 }) {
  const [data, setData] = useState(null)

  useEffect(() => {
    let active = true
    api.getModelWeights(brandName, brandId)
      .then((res) => {
        if (active) setData(res)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [brandName, brandId, refreshKey])

  if (!data) return null

  const current = data.weights_map || { momentum: 0.4, fit: 0.3, whitespace: 0.3 }
  const defaults = data.default_weights_map || { momentum: 0.4, fit: 0.3, whitespace: 0.3 }
  const count = Number(data.event_count || 0)

  let helperText = 'Personalized from your Approve / Reject feedback.'
  if (count < 8) {
    const left = 8 - count
    helperText = `Using starter balance. Approve or Reject ${left} more idea${left === 1 ? '' : 's'} below so BrandPulse learns what you prefer.`
  } else if (count < 20) {
    const left = 20 - count
    helperText = `Adapting to your choices! Rate ${left} more idea${left === 1 ? '' : 's'} for full personalization.`
  }

  return (
    <div
      style={{
        padding: 16,
        borderRadius: 14,
        border: '1px solid rgba(255,255,255,0.1)',
        background: 'rgba(255,255,255,0.03)',
        marginBottom: 20,
      }}
    >
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 8,
          marginBottom: 6,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 14 }}>
          <SlidersHorizontal size={16} />
          <span>What BrandPulse Prioritizes for You</span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12 }}>
          <span
            style={{
              padding: '2px 9px',
              borderRadius: 999,
              background: 'rgba(109, 101, 173, 0.25)',
              fontSize: 11,
              fontWeight: 600,
            }}
          >
            {MODE_LABELS[data.mode] || data.mode}
          </span>
          <span style={{ opacity: 0.8 }}>{count} ratings</span>
          {data.seeded_count > 0 && (
            <span
              style={{
                padding: '2px 8px',
                borderRadius: 999,
                background: 'rgba(219, 71, 81, 0.2)',
                fontSize: 11,
              }}
            >
              {data.seeded_count} seeded
            </span>
          )}
        </div>
      </div>

      <p style={{ fontSize: 12, opacity: 0.75, marginBottom: 12 }}>
        {helperText}
      </p>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
        {Object.keys(AXIS_LABELS).map((key) => {
          const curVal = Number(current[key] ?? 0)
          const defVal = Number(defaults[key] ?? 0)
          return (
            <div key={key} style={{ fontSize: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <span>{AXIS_LABELS[key]}</span>
                <strong>
                  {(curVal * 100).toFixed(0)}%{' '}
                  <span style={{ opacity: 0.55, fontWeight: 400 }}>
                    (starter {(defVal * 100).toFixed(0)}%)
                  </span>
                </strong>
              </div>
              <div
                style={{
                  height: 6,
                  borderRadius: 999,
                  background: 'rgba(255,255,255,0.1)',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${Math.min(100, curVal * 100)}%`,
                    height: '100%',
                    background: 'linear-gradient(90deg, #db4751, #6d65ad)',
                  }}
                />
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
