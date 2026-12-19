import { useState } from 'react'
import { ArrowRight, Check, Sparkles, Wand2 } from 'lucide-react'
import { api } from '../api.js'

const ONBOARDING_INDUSTRIES = [
  'Beauty & Skincare',
  'Tech & Gadgets',
  'Fashion & Apparel',
  'Food & Beverage',
  'Fitness & Wellness',
  'Education',
  'Home & Lifestyle',
  'Finance & Retail',
  'Other',
]

const TONES = ['Bold', 'Playful', 'Professional', 'Gen-Z', 'Inclusive', 'Luxury', 'Minimal', 'Friendly']

export default function BrandOnboarding({ brandId, defaultBrandName = '', onConfirmed }) {
  const [brandName, setBrandName] = useState(defaultBrandName)
  const [freeText, setFreeText] = useState('')
  const [extracting, setExtracting] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const [error, setError] = useState('')
  const [dna, setDna] = useState(null)

  async function handleExtract(e) {
    e.preventDefault()
    setError('')
    if (brandName.trim().length < 2) {
      setError('Enter a brand name (2-60 characters).')
      return
    }
    if (freeText.trim().length < 15) {
      setError('Describe your brand in at least 15 characters.')
      return
    }
    setExtracting(true)
    try {
      const res = await api.extractOnboarding(brandName.trim(), freeText.trim(), brandId)
      setDna(res.dna)
    } catch (err) {
      setError(err.message || 'Could not extract Brand DNA.')
    } finally {
      setExtracting(false)
    }
  }

  async function handleConfirm(e) {
    e.preventDefault()
    if (!dna) return
    setError('')
    setConfirming(true)
    try {
      const payload = {
        brand_id: brandId || null,
        brand_name: dna.brand_name,
        industry: dna.industry,
        subcategory: dna.subcategory || '',
        products: Array.isArray(dna.products) ? dna.products : [],
        audience: dna.audience,
        market: dna.market || 'Global / Online',
        niche: dna.niche || '',
        tone: dna.tone,
        goals: Array.isArray(dna.goals) ? dna.goals : [],
        description: freeText.trim() || `${dna.brand_name} in ${dna.industry} serving ${dna.audience}`,
        hashtags: Array.isArray(dna.hashtags) ? dna.hashtags : [],
        competitors: Array.isArray(dna.competitors) ? dna.competitors : [],
      }
      const res = await api.confirmOnboarding(payload)
      if (onConfirmed) {
        onConfirmed({
          brand_id: res.brand_id,
          name: payload.brand_name,
          industry: payload.industry,
          tone: payload.tone,
          audience: payload.audience,
          description: payload.description,
          hashtags: payload.hashtags,
          competitors: payload.competitors,
        })
      }
    } catch (err) {
      setError(err.message || 'Could not confirm Brand DNA.')
    } finally {
      setConfirming(false)
    }
  }

  return (
    <div
      style={{
        padding: 20,
        borderRadius: 16,
        border: '1px solid rgba(109, 101, 173, 0.35)',
        background: 'rgba(109, 101, 173, 0.08)',
        marginBottom: 22,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 15, marginBottom: 6 }}>
        <Wand2 size={17} />
        <span>Quick AI Brand Onboarding (Free-Text &rarr; Brand DNA)</span>
      </div>
      <p style={{ fontSize: 12.5, opacity: 0.8, marginBottom: 14 }}>
        Describe your brand in plain English. BrandPulse extracts your Industry (9 categories), Subcategory, Products, Audience, Market, Niche, Tone, and Goals for you to review and confirm.
      </p>

      <form onSubmit={handleExtract}>
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(180px, 240px) 1fr', gap: 12, marginBottom: 10 }}>
          <input
            className="brand-edit-input"
            value={brandName}
            maxLength={60}
            onChange={(e) => setBrandName(e.target.value)}
            placeholder="Brand name (e.g. Samsung)"
          />
          <input
            className="brand-edit-input"
            value={freeText}
            maxLength={2000}
            onChange={(e) => setFreeText(e.target.value)}
            placeholder="Describe what you sell, who buys it, your market, and campaign goals (min 15 chars)..."
          />
        </div>
        <button type="submit" disabled={extracting} className="trends-hero-button">
          <Sparkles size={14} />
          {extracting ? 'Extracting Brand DNA...' : 'Extract Brand DNA'}
        </button>
      </form>

      {error && <div className="brand-edit-error" style={{ marginTop: 10 }}>{error}</div>}

      {dna && (
        <form
          onSubmit={handleConfirm}
          style={{
            marginTop: 16,
            padding: 16,
            borderRadius: 12,
            background: 'rgba(19, 22, 36, 0.7)',
            border: '1px solid rgba(255,255,255,0.1)',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 12, fontSize: 12 }}>
            <strong>Review &amp; Edit Extracted Brand DNA</strong>
            <span style={{ opacity: 0.78 }}>
              Source: <strong>{dna.extraction_source}</strong> · Confidence: <strong>{Math.round((dna.confidence || 0.7) * 100)}%</strong>
            </span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 10, fontSize: 12 }}>
            <div>
              <label style={{ display: 'block', marginBottom: 4 }}>Industry (9 categories)</label>
              <select
                className="brand-edit-input"
                value={dna.industry}
                onChange={(e) => setDna({ ...dna, industry: e.target.value })}
              >
                {ONBOARDING_INDUSTRIES.map((ind) => (
                  <option key={ind} value={ind}>{ind}</option>
                ))}
              </select>
            </div>
            <div>
              <label style={{ display: 'block', marginBottom: 4 }}>Subcategory</label>
              <input
                className="brand-edit-input"
                value={dna.subcategory || ''}
                onChange={(e) => setDna({ ...dna, subcategory: e.target.value })}
              />
            </div>
            <div>
              <label style={{ display: 'block', marginBottom: 4 }}>Market</label>
              <input
                className="brand-edit-input"
                value={dna.market || ''}
                onChange={(e) => setDna({ ...dna, market: e.target.value })}
              />
            </div>
            <div>
              <label style={{ display: 'block', marginBottom: 4 }}>Niche</label>
              <input
                className="brand-edit-input"
                value={dna.niche || ''}
                onChange={(e) => setDna({ ...dna, niche: e.target.value })}
              />
            </div>
            <div>
              <label style={{ display: 'block', marginBottom: 4 }}>Products (comma-separated)</label>
              <input
                className="brand-edit-input"
                value={(dna.products || []).join(', ')}
                onChange={(e) =>
                  setDna({ ...dna, products: e.target.value.split(',').map((s) => s.trim()).filter(Boolean) })
                }
              />
            </div>
            <div>
              <label style={{ display: 'block', marginBottom: 4 }}>Tone ({TONES.join(' / ')})</label>
              <input
                className="brand-edit-input"
                value={dna.tone || ''}
                onChange={(e) => setDna({ ...dna, tone: e.target.value })}
              />
            </div>
          </div>

          <div style={{ marginTop: 10, fontSize: 12 }}>
            <label style={{ display: 'block', marginBottom: 4 }}>Target Audience</label>
            <input
              className="brand-edit-input"
              value={dna.audience || ''}
              onChange={(e) => setDna({ ...dna, audience: e.target.value })}
            />
          </div>

          <div style={{ marginTop: 10, fontSize: 12 }}>
            <label style={{ display: 'block', marginBottom: 4 }}>Goals (comma-separated)</label>
            <input
              className="brand-edit-input"
              value={(dna.goals || []).join(', ')}
              onChange={(e) =>
                setDna({ ...dna, goals: e.target.value.split(',').map((s) => s.trim()).filter(Boolean) })
              }
            />
          </div>

          <button type="submit" disabled={confirming} className="trends-hero-button" style={{ marginTop: 14 }}>
            <Check size={14} />
            {confirming ? 'Confirming...' : 'Confirm & Save Brand Profile'}
            <ArrowRight size={14} />
          </button>
        </form>
      )}
    </div>
  )
}
