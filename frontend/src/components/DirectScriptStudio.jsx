import { useState } from 'react'
import { Check, Copy, Download, FileText, Film, Sparkles } from 'lucide-react'
import { api } from '../api.js'

const TONES = ['Professional', 'Bold', 'Playful', 'Gen-Z', 'Inclusive', 'Luxury', 'Minimal', 'Friendly']
const FORMATS = [
  'YouTube / Long-Form Brand Film',
  'Influencer Product Demo & Review',
  'Instagram Reel / Short-Form Series',
  'Launch Keynote / Commercial Script',
]
const DURATIONS = ['60-90 seconds', '2-3 minutes', '4-6 minutes', '8-10 minutes']

export default function DirectScriptStudio({ defaultBrandName = '' }) {
  const [brandName, setBrandName] = useState(defaultBrandName || '')
  const [topicOrBrief, setTopicOrBrief] = useState('')
  const [format, setFormat] = useState(FORMATS[0])
  const [tone, setTone] = useState('Professional')
  const [targetDuration, setTargetDuration] = useState(DURATIONS[2])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [scriptData, setScriptData] = useState(null)
  const [copied, setCopied] = useState(false)

  async function handleGenerate(e) {
    e.preventDefault()
    setError('')
    if (!brandName.trim() || brandName.trim().length < 2) {
      setError('Enter a brand name (2-60 characters).')
      return
    }
    if (!topicOrBrief.trim() || topicOrBrief.trim().length < 10) {
      setError('Describe what the script should cover (at least 10 characters).')
      return
    }

    setLoading(true)
    try {
      const res = await api.generateDirectScript({
        brand_name: brandName.trim(),
        topic_or_brief: `${topicOrBrief.trim()} (Format: ${format})`,
        tone,
        target_duration: targetDuration,
      })
      setScriptData(res)
    } catch (err) {
      setError(err.message || 'Could not generate script.')
    } finally {
      setLoading(false)
    }
  }

  // Backend /api/script/direct currently returns a brief (status, brief, scene_range, word_range).
  // When it later returns full_script_document, that is preferred automatically.
  const exportText = scriptData
    ? scriptData.full_script_document ||
      `${scriptData.brand_name || ''} - script brief\nTone: ${scriptData.tone || ''}\nScenes: ${scriptData.scene_range || ''}\nWords: ${scriptData.word_range || ''}\n\n${scriptData.brief || ''}`
    : ''
  const isBriefOnly = !!scriptData && !scriptData.full_script_document

  function handleCopy() {
    if (!exportText) return
    navigator.clipboard.writeText(exportText)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  function handleDownload() {
    if (!exportText) return
    const blob = new Blob([exportText], { type: 'text/plain;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${(brandName || 'brandpulse').toLowerCase().replace(/\s+/g, '-')}-script.txt`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="page-container" style={{ maxWidth: 1040, margin: '0 auto', padding: 24 }}>
      <div style={{ marginBottom: 20 }}>
        <div className="ideas-kicker">
          <FileText size={13} />
          DIRECT SCRIPT STUDIO (NO FULL SETUP REQUIRED)
        </div>
        <h1 style={{ fontSize: 28, fontWeight: 700, marginTop: 6 }}>
          Generate a full long-form production script.
        </h1>
        <p style={{ opacity: 0.78, marginTop: 6, fontSize: 14 }}>
          Prefer not to share hashtags, competitors, or trend data? Just enter your brand name and what you want to shoot — BrandPulse generates a detailed 12–15 scene studio script (~10-page depth).
        </p>
      </div>

      <form
        onSubmit={handleGenerate}
        style={{
          padding: 20,
          borderRadius: 16,
          border: '1px solid rgba(255,255,255,0.12)',
          background: 'rgba(255,255,255,0.03)',
          marginBottom: 24,
        }}
      >
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14 }}>
          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
              Brand name ({brandName.length}/60)
            </label>
            <input
              className="brand-edit-input"
              maxLength={60}
              value={brandName}
              onChange={(e) => setBrandName(e.target.value)}
              placeholder="e.g. Samsung"
            />
          </div>

          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
              Format
            </label>
            <select
              className="brand-edit-input"
              value={format}
              onChange={(e) => setFormat(e.target.value)}
            >
              {FORMATS.map((f) => (
                <option key={f} value={f}>{f}</option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
              Tone
            </label>
            <select
              className="brand-edit-input"
              value={tone}
              onChange={(e) => setTone(e.target.value)}
            >
              {TONES.map((t) => (
                <option key={t} value={t}>{t}</option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
              Target duration
            </label>
            <select
              className="brand-edit-input"
              value={targetDuration}
              onChange={(e) => setTargetDuration(e.target.value)}
            >
              {DURATIONS.map((d) => (
                <option key={d} value={d}>{d}</option>
              ))}
            </select>
          </div>
        </div>

        <div style={{ marginTop: 14 }}>
          <label style={{ display: 'block', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
            What should the script cover? ({topicOrBrief.length}/1000, min 10)
          </label>
          <textarea
            className="brand-edit-input brand-edit-textarea"
            rows={3}
            maxLength={1000}
            value={topicOrBrief}
            onChange={(e) => setTopicOrBrief(e.target.value)}
            placeholder="e.g. Launch film with a tech influencer demonstrating night-mode camera clarity and live translation features in a real street market..."
          />
        </div>

        {error && (
          <div className="brand-edit-error" style={{ marginTop: 12 }}>
            {error}
          </div>
        )}

        <div style={{ marginTop: 16 }}>
          <button
            type="submit"
            disabled={loading}
            className="trends-hero-button"
          >
            <Sparkles size={15} />
            {loading ? 'Preparing script brief...' : 'Generate Long-Form Script'}
          </button>
        </div>
      </form>

      {scriptData && (
        <div
          style={{
            padding: 22,
            borderRadius: 16,
            border: '1px solid rgba(255,255,255,0.12)',
            background: 'rgba(255,255,255,0.03)',
          }}
        >
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 12, marginBottom: 16 }}>
            <div>
              <h2 style={{ fontSize: 21, fontWeight: 700 }}>{scriptData.title || `${scriptData.brand_name || 'Script'} brief`}</h2>
              <p style={{ fontSize: 13, opacity: 0.8, marginTop: 4 }}>{scriptData.logline || scriptData.brief}</p>
              {isBriefOnly && (
                <p data-testid="brief-only-note" style={{ fontSize: 12, opacity: 0.7, marginTop: 8 }}>
                  Planned length: {scriptData.scene_range} scenes, about {scriptData.word_range} words, tone "{scriptData.tone}".
                  The server returned a brief only; full script text is not generated by this endpoint yet.
                </p>
              )}
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
              <button type="button" onClick={handleCopy} className="shoot-copy-button">
                {copied ? <Check size={13} /> : <Copy size={13} />}
                {copied ? 'Copied' : isBriefOnly ? 'Copy Brief' : 'Copy Full Script'}
              </button>
              <button type="button" onClick={handleDownload} className="shoot-copy-button">
                <Download size={13} />
                Download .txt
              </button>
            </div>
          </div>

          {Array.isArray(scriptData.scenes) && scriptData.scenes.length > 0 && (
            <div style={{ display: 'grid', gap: 12, marginBottom: 22 }}>
              {scriptData.scenes.map((sc) => (
                <div
                  key={sc.scene_number}
                  style={{
                    padding: 14,
                    borderRadius: 12,
                    border: '1px solid rgba(255,255,255,0.08)',
                    background: 'rgba(255,255,255,0.02)',
                    fontSize: 13,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 700, marginBottom: 6 }}>
                    <span>
                      <Film size={13} style={{ display: 'inline', marginRight: 6 }} />
                      Scene {sc.scene_number}: {sc.act}
                    </span>
                    <span style={{ opacity: 0.7 }}>{sc.duration}</span>
                  </div>
                  <div style={{ opacity: 0.8, marginBottom: 4 }}>
                    <strong>Camera & Footage:</strong> {sc.camera_angle} — {sc.framing_and_footage}
                  </div>
                  <div style={{ opacity: 0.85, marginBottom: 4 }}>
                    <strong>Action & Blocking:</strong> {sc.action_and_blocking}
                  </div>
                  <div style={{ marginBottom: 4 }}>
                    <strong>Dialogue:</strong> &ldquo;{sc.dialogue}&rdquo;
                  </div>
                  <div style={{ opacity: 0.75, fontSize: 12 }}>
                    <strong>On-Screen Text:</strong> {sc.on_screen_text} · <strong>Audio:</strong> {sc.audio_and_sfx}
                  </div>
                </div>
              ))}
            </div>
          )}

          {scriptData.full_script_document && (
            <div>
              <h3 style={{ fontSize: 15, fontWeight: 700, marginBottom: 8 }}>
                Complete Master Script Document
              </h3>
              <pre
                style={{
                  whiteSpace: 'pre-wrap',
                  fontFamily: 'inherit',
                  fontSize: 13,
                  lineHeight: 1.7,
                  padding: 16,
                  borderRadius: 12,
                  background: 'rgba(0,0,0,0.35)',
                  border: '1px solid rgba(255,255,255,0.08)',
                  maxHeight: 540,
                  overflowY: 'auto',
                }}
              >
                {scriptData.full_script_document}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
