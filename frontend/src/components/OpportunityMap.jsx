import { useState } from 'react'
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { Sparkles, Target } from 'lucide-react'

function getPlainBadge(value, highLabel, midLabel, lowLabel) {
  if (value >= 0.65) return highLabel
  if (value >= 0.4) return midLabel
  return lowLabel
}

function CustomTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null
  const item = payload[0]?.payload
  if (!item) return null

  return (
    <div
      style={{
        background: 'rgba(18, 20, 32, 0.96)',
        border: '1px solid rgba(255,255,255,0.14)',
        borderRadius: 10,
        padding: '10px 12px',
        color: '#f8fafc',
        fontSize: 12,
        maxWidth: 270,
      }}
    >
      <div style={{ fontWeight: 700, marginBottom: 4 }}>{item.label}</div>
      <div>Overall Opportunity: {(item.opportunity * 100).toFixed(0)}%</div>
      <div>Trend Speed (Rising): {(item.momentum * 100).toFixed(0)}%</div>
      <div>Open Space (Low Competition): {(item.whitespace * 100).toFixed(0)}%</div>
      <div>Brand Match: {(item.fit * 100).toFixed(0)}%</div>
      <div style={{ marginTop: 4, opacity: 0.75 }}>Click bubble for full story & posts</div>
    </div>
  )
}

function SimpleMeter({ label, value, hint, color }) {
  const pct = Math.round(Number(value || 0) * 100)
  return (
    <div
      style={{
        padding: '8px 10px',
        borderRadius: 10,
        background: 'rgba(255,255,255,0.04)',
        border: '1px solid rgba(255,255,255,0.07)',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4 }}>
        <span style={{ fontWeight: 600 }}>{label}</span>
        <span>{pct}%</span>
      </div>
      <div style={{ height: 6, borderRadius: 999, background: 'rgba(255,255,255,0.1)', overflow: 'hidden' }}>
        <div style={{ width: `${Math.min(100, pct)}%`, height: '100%', background: color }} />
      </div>
      <div style={{ fontSize: 11, opacity: 0.75, marginTop: 4 }}>{hint}</div>
    </div>
  )
}

export default function OpportunityMap({ opportunities = [] }) {
  const [selectedId, setSelectedId] = useState(
    opportunities[0]?.topic_id || null
  )

  if (!opportunities.length) {
    return (
      <div className="trends-panel-card" style={{ padding: 20, marginBottom: 20 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600 }}>
          <Target size={18} />
          <span>Where You Should Post Next</span>
        </div>
        <p style={{ marginTop: 8, opacity: 0.75, fontSize: 13 }}>
          Analyse the last 30 days of trends with your target hashtags to see which topics are rising fast this week and where competitors are quiet.
        </p>
      </div>
    )
  }

  const topTopicId = opportunities[0]?.topic_id
  const selected =
    opportunities.find((o) => o.topic_id === selectedId) || opportunities[0]

  const chartData = opportunities.map((o) => ({
    ...o,
    x: Number((o.momentum * 100).toFixed(1)),
    y: Number((o.whitespace * 100).toFixed(1)),
    z: Math.max(140, Math.round(o.fit * 900)),
  }))

  return (
    <section
      className="trends-panel-card"
      style={{
        padding: 20,
        marginBottom: 24,
        borderRadius: 16,
        border: '1px solid rgba(255,255,255,0.1)',
      }}
    >
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 12,
          marginBottom: 14,
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 16 }}>
            <Sparkles size={18} />
            <span>Where You Should Post Next (Opportunity Map)</span>
          </div>
          <p style={{ fontSize: 12, opacity: 0.8, marginTop: 3 }}>
            Top-right bubbles are your sweet spot: <strong>Rising fast</strong> (right) + <strong>Low competition</strong> (top) · Bigger bubble = stronger fit with your brand
          </p>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {opportunities.map((opp) => {
            const isRec = opp.topic_id === topTopicId
            const isSel = opp.topic_id === selected?.topic_id
            return (
              <button
                key={opp.topic_id}
                type="button"
                onClick={() => setSelectedId(opp.topic_id)}
                style={{
                  padding: '5px 10px',
                  borderRadius: 999,
                  fontSize: 12,
                  cursor: 'pointer',
                  border: isSel
                    ? '1px solid #db4751'
                    : '1px solid rgba(255,255,255,0.15)',
                  background: isRec
                    ? 'rgba(219, 71, 81, 0.22)'
                    : 'rgba(255,255,255,0.05)',
                  color: 'inherit',
                  fontWeight: isRec ? 700 : 500,
                }}
              >
                {isRec ? '★ Best Bet: ' : ''}
                {opp.label} ({Math.round(opp.opportunity * 100)}%)
              </button>
            )
          })}
        </div>
      </div>

      <div style={{ width: '100%', height: 270 }}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 12, right: 20, bottom: 20, left: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
            <XAxis
              type="number"
              dataKey="x"
              name="Trend Speed"
              domain={[0, 100]}
              unit="%"
              tick={{ fontSize: 11 }}
              label={{ value: 'Trend Speed (Rising Now →)', position: 'bottom', fontSize: 11 }}
            />
            <YAxis
              type="number"
              dataKey="y"
              name="Open Space"
              domain={[0, 100]}
              unit="%"
              tick={{ fontSize: 11 }}
              label={{ value: 'Open Space (Less Competition ↑)', angle: -90, position: 'insideLeft', fontSize: 11 }}
            />
            <ZAxis type="number" dataKey="z" range={[140, 950]} name="Brand Match" />
            <Tooltip content={<CustomTooltip />} />
            <Scatter
              data={chartData}
              onClick={(node) => {
                if (node?.topic_id) setSelectedId(node.topic_id)
              }}
              style={{ cursor: 'pointer' }}
            >
              {chartData.map((entry) => {
                const isRec = entry.topic_id === topTopicId
                const isSel = entry.topic_id === selected?.topic_id
                return (
                  <Cell
                    key={entry.topic_id}
                    fill={isRec ? '#db4751' : isSel ? '#b8639e' : '#6d65ad'}
                    fillOpacity={isSel || isRec ? 0.9 : 0.65}
                    stroke={isSel ? '#ffffff' : 'transparent'}
                    strokeWidth={isSel ? 2 : 0}
                  />
                )
              })}
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      {selected && (
        <div
          style={{
            marginTop: 14,
            padding: 16,
            borderRadius: 12,
            background: 'rgba(255,255,255,0.04)',
            border: '1px solid rgba(255,255,255,0.08)',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <strong style={{ fontSize: 15 }}>
              {selected.topic_id === topTopicId ? '★ Top Pick: ' : 'Topic: '}
              {selected.label}
            </strong>
            <span style={{ fontSize: 12, opacity: 0.85 }}>
              Opportunity Score: <strong>{(selected.opportunity * 100).toFixed(0)}%</strong> · {selected.post_count} real posts
            </span>
          </div>

          <p style={{ marginTop: 8, fontSize: 13.5, lineHeight: 1.5 }}>{selected.why}</p>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
              gap: 10,
              marginTop: 12,
            }}
          >
            <SimpleMeter
              label="Trend Speed"
              value={selected.momentum}
              hint={getPlainBadge(selected.momentum, 'Rising fast this week', 'Steady engagement', 'Cooling down')}
              color="#db4751"
            />
            <SimpleMeter
              label="Open Space"
              value={selected.whitespace}
              hint={getPlainBadge(selected.whitespace, 'Wide open — low competition!', 'Room to stand out', 'Crowded by competitors')}
              color="#4ade80"
            />
            <SimpleMeter
              label="Brand Match"
              value={selected.fit}
              hint={getPlainBadge(selected.fit, 'Strong match with your brand', 'Good brand alignment', 'Fresh adjacent angle')}
              color="#6d65ad"
            />
            {selected.sentiment_signal != null && (
              <SimpleMeter
                label="Sentiment Mood"
                value={selected.sentiment_signal}
                hint={selected.score_explanations?.sentiment || getPlainBadge(selected.sentiment_signal, 'Positive audience mood', 'Mixed/neutral mood', 'Critical mood')}
                color="#38bdf8"
              />
            )}
            {selected.audience_interest != null && (
              <SimpleMeter
                label="Audience Interest"
                value={selected.audience_interest}
                hint={selected.score_explanations?.audience_interest || getPlainBadge(selected.audience_interest, 'High comment & share curiosity', 'Steady conversation', 'Passive scrolling')}
                color="#f59e0b"
              />
            )}
            {selected.preference_signal != null && (
              <SimpleMeter
                label="Preference Match"
                value={selected.preference_signal}
                hint={selected.score_explanations?.preference_signal || 'Matches your saved brand preferences'}
                color="#a78bfa"
              />
            )}
          </div>

          {Array.isArray(selected.example_captions) && selected.example_captions.length > 0 && (
            <div style={{ marginTop: 12 }}>
              <div style={{ fontSize: 11, textTransform: 'uppercase', opacity: 0.65, marginBottom: 4 }}>
                What people are posting in this topic
              </div>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12, opacity: 0.85 }}>
                {selected.example_captions.slice(0, 3).map((cap, idx) => (
                  <li key={idx} style={{ marginBottom: 3 }}>{cap}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
