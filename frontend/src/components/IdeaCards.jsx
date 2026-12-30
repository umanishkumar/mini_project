import { lazy, Suspense, useState } from 'react'
import {
  ArrowRight,
  ChevronDown,
  Hash,
  Play,
  RotateCcw,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from 'lucide-react'
import { api } from '../api.js'
const ENABLE_PAUSED = import.meta.env.VITE_ENABLE_PAUSED === 'true'
const LearnedWeightsPanel = ENABLE_PAUSED ? lazy(() => import('./LearnedWeightsPanel.jsx')) : null
const PreferencePanel = ENABLE_PAUSED ? lazy(() => import('./PreferencePanel.jsx')) : null

function IdeaCard({
  idea,
  index,
  brand,
  onSelect,
  loading,
  onFeedbackRecorded,
}) {
  const [showPrompt, setShowPrompt] = useState(false)
  const [feedbackState, setFeedbackState] = useState(null)
  const [submittingFeedback, setSubmittingFeedback] = useState(false)

  const originality = Number(idea.originality ?? 0)
  const voiceMatch = Number(idea.voice_match ?? 0)
  const opportunityScore = Number(idea.opportunity_score ?? 0)

  const title =
    idea.title ||
    idea.concept ||
    idea.hook ||
    `Creative Idea ${index + 1}`

  const caption =
    idea.caption ||
    idea.description ||
    idea.concept ||
    ''

  const rationale =
    idea.why_it_fits ||
    idea.rationale ||
    idea.why_it_works ||
    idea.reason ||
    ''

  const prompt =
    idea.image_prompt ||
    idea.visual_direction ||
    idea.video_prompt ||
    idea.prompt ||
    ''

  const hashtags = idea.hashtags || []

  const accent =
    index === 0
      ? 'var(--accent)'
      : index === 1
        ? 'var(--purple)'
        : 'var(--coral)'

  async function handleFeedback(action) {
    if (submittingFeedback) return
    setSubmittingFeedback(true)
    try {
      await api.submitFeedback({
        idea_id: idea.id || `idea-${index + 1}`,
        topic_id: idea.topic_id || 'general',
        action,
        brand_id: brand?.brand_id || null,
        brand_name: brand?.name || 'default',
        momentum: opportunityScore || 0.5,
        fit: voiceMatch || 0.5,
        whitespace: originality || 0.5,
      })
      setFeedbackState(action)
      if (onFeedbackRecorded) onFeedbackRecorded()
    } catch {
      // Safe fallback: ignore UI crash
    } finally {
      setSubmittingFeedback(false)
    }
  }

  return (
    <article
      className={`idea-workspace-card ${index === 0 ? 'idea-featured' : ''}`}
    >
      {/* Visual header */}
      <div
        className="idea-visual"
        style={{
          background: `linear-gradient(135deg, ${accent}18, var(--surface-soft))`,
        }}
      >
        <div className="idea-number">
          {String(index + 1).padStart(2, '0')}
        </div>

        <div
          className="idea-visual-icon"
          style={{
            color: accent,
            background: `${accent}18`,
          }}
        >
          <Sparkles size={index === 0 ? 26 : 20} />
        </div>

        <div className="idea-score">
          <span>{Math.round(opportunityScore * 100)}%</span>
          <small>opportunity</small>
        </div>
      </div>

      {/* Content */}
      <div className="idea-content">
        {(idea.topic_label || idea.generation_mode || idea.checks) && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, fontSize: 10.5, fontWeight: 600, marginBottom: 6 }}>
            {idea.topic_label && (
              <span style={{ opacity: 0.78 }}>Topic: {idea.topic_label}</span>
            )}
            {idea.generation_mode && (
              <span style={{
                padding: '2px 7px',
                borderRadius: 999,
                background: idea.generation_mode === 'fallback' ? 'rgba(245, 158, 11, 0.2)' : 'rgba(16, 185, 129, 0.18)',
                color: idea.generation_mode === 'fallback' ? '#b45309' : '#047857',
              }}>
                {idea.generation_mode === 'fallback' ? 'Safe fallback' : 'Live Groq'}
              </span>
            )}
            {idea.checks?.check1_passed !== undefined && (
              <span style={{
                padding: '2px 7px',
                borderRadius: 999,
                background: idea.checks.check1_passed ? 'rgba(16, 185, 129, 0.15)' : 'rgba(244, 63, 94, 0.15)',
                color: idea.checks.check1_passed ? '#047857' : '#be123c',
              }}>
                Check 1: {idea.checks.check1_passed ? 'pass' : 'flagged'}
              </span>
            )}
            {idea.checks?.check2_passed !== null && idea.checks?.check2_passed !== undefined && (
              <span style={{
                padding: '2px 7px',
                borderRadius: 999,
                background: idea.checks.check2_passed ? 'rgba(16, 185, 129, 0.15)' : 'rgba(245, 158, 11, 0.2)',
                color: idea.checks.check2_passed ? '#047857' : '#b45309',
              }}>
                Check 2: {idea.checks.check2_passed ? 'verified' : 'unverified'}
              </span>
            )}
          </div>
        )}
        {Array.isArray(idea.evidence_refs) && idea.evidence_refs.length > 0 && (
          <div style={{ fontSize: 11, opacity: 0.85, marginBottom: 6 }}>
            <strong>Grounded in:</strong> {idea.evidence_refs.join(', ')}
          </div>
        )}

        <h2 className="idea-title">{title}</h2>

        {caption && <p className="idea-description">{caption}</p>}
        {rationale && <p className="idea-rationale">{rationale}</p>}

        {/* Critic scores */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: 8,
            marginBottom: 10,
            fontSize: 11,
          }}
        >
          <span
            style={{
              padding: '3px 8px',
              borderRadius: 999,
              background: 'rgba(109, 101, 173, 0.2)',
            }}
          >
            Originality: {(originality * 100).toFixed(0)}%
          </span>
          <span
            style={{
              padding: '3px 8px',
              borderRadius: 999,
              background: 'rgba(184, 99, 158, 0.2)',
            }}
          >
            Voice Match: {(voiceMatch * 100).toFixed(0)}%
          </span>
        </div>

        {idea.critic_note && (
          <p style={{ fontSize: 11, opacity: 0.7, marginBottom: 10 }}>
            {idea.critic_note}
          </p>
        )}

        {/* Phase 3 Structured Recommendation Details */}
        <div style={{ fontSize: 11.5, opacity: 0.85, marginBottom: 10, display: 'grid', gap: 4 }}>
          {idea.supporting_trend && <div><strong>Supporting Trend:</strong> {idea.supporting_trend}</div>}
          {idea.hook && <div><strong>Hook:</strong> {idea.hook}</div>}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {idea.format && <span><strong>Format:</strong> {idea.format}</span>}
            {idea.audience && <span><strong>Audience:</strong> {idea.audience}</span>}
            {idea.objective && <span><strong>Objective:</strong> {idea.objective}</span>}
          </div>
        </div>

        {/* Hashtags */}
        {hashtags.length > 0 && (
          <div className="idea-tags">
            {hashtags.slice(0, 4).map((tag, tagIndex) => (
              <span key={`${tag}-${tagIndex}`}>
                <Hash size={10} />
                {String(tag).replace('#', '')}
              </span>
            ))}
          </div>
        )}

        {/* Prompt */}
        {prompt && (
          <div className="idea-prompt">
            <button type="button" onClick={() => setShowPrompt(!showPrompt)}>
              <span>
                <Sparkles size={11} />
                Visual / Image prompt
              </span>
              <ChevronDown
                size={14}
                style={{
                  transform: showPrompt ? 'rotate(180deg)' : 'rotate(0deg)',
                }}
              />
            </button>

            {showPrompt && <div className="idea-prompt-text">{prompt}</div>}
          </div>
        )}

        {/* Approve / Reject feedback (only when paused learned-weights feature is enabled) */}
        {ENABLE_PAUSED && (
          <div style={{ display: 'flex', gap: 8, marginBottom: 10 }}>
          <button
            type="button"
            disabled={submittingFeedback}
            onClick={() => handleFeedback('approve')}
            style={{
              flex: 1,
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 6,
              padding: '6px 10px',
              borderRadius: 8,
              fontSize: 12,
              cursor: 'pointer',
              border: '1px solid rgba(74, 222, 128, 0.4)',
              background:
                feedbackState === 'approve'
                  ? 'rgba(74, 222, 128, 0.25)'
                  : 'transparent',
              color: 'inherit',
            }}
          >
            <ThumbsUp size={13} />
            Approve
          </button>

          <button
            type="button"
            disabled={submittingFeedback}
            onClick={() => handleFeedback('reject')}
            style={{
              flex: 1,
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 6,
              padding: '6px 10px',
              borderRadius: 8,
              fontSize: 12,
              cursor: 'pointer',
              border: '1px solid rgba(248, 113, 113, 0.4)',
              background:
                feedbackState === 'reject'
                  ? 'rgba(248, 113, 113, 0.25)'
                  : 'transparent',
              color: 'inherit',
            }}
          >
            <ThumbsDown size={13} />
            Reject
          </button>
          </div>
        )}

        {/* Action */}
        <button
          type="button"
          onClick={() => onSelect(idea)}
          disabled={loading}
          className="idea-create-button"
        >
          <span>
            <Play size={14} />
            {loading ? 'Preparing guide...' : 'Build production guide'}
          </span>
          <ArrowRight size={16} />
        </button>
      </div>
    </article>
  )
}

export default function IdeaCards({
  brand,
  ideas,
  onSelectIdea,
  loading,
  onRegenerate,
  regenerating,
}) {
  const [weightsRefreshKey, setWeightsRefreshKey] = useState(0)

  return (
    <div className="page-container ideas-page">
      {/* Hero */}
      <div className="ideas-hero">
        <div>
          <div className="ideas-kicker">
            <Sparkles size={13} />
            AI CONTENT CONCEPTS
            {ideas?.[0]?.data_mode && ideas[0].data_mode !== 'live' && (
              <span
                style={{
                  marginLeft: 8,
                  padding: '2px 8px',
                  borderRadius: 999,
                  fontSize: 11,
                  fontWeight: 600,
                  background: 'rgba(245,158,11,0.2)',
                  color: '#fbbf24',
                }}
              >
                {ideas[0].data_mode === 'limited' ? 'LIMITED DATA' : 'SIMULATED / LLM ESTIMATED'}
              </span>
            )}
          </div>

          <h1>
            Turn a signal into
            <br />
            creative direction.
          </h1>

          <p>
            A few creative directions built around{' '}
            <strong>{brand?.name || 'your brand'}</strong>.
          </p>
        </div>

        <button
          type="button"
          onClick={onRegenerate}
          disabled={regenerating || loading}
          className="ideas-refresh"
        >
          <RotateCcw
            size={14}
            className={regenerating ? 'animate-spin' : ''}
          />
          {regenerating ? 'Creating...' : 'Try new ideas'}
        </button>
      </div>

      {ENABLE_PAUSED && LearnedWeightsPanel && (
        <Suspense fallback={null}>
          <LearnedWeightsPanel
            brandName={brand?.name}
            brandId={brand?.brand_id}
            refreshKey={weightsRefreshKey}
          />
        </Suspense>
      )}

      {ENABLE_PAUSED && PreferencePanel && (
        <Suspense fallback={null}>
          <PreferencePanel brand={brand} />
        </Suspense>
      )}

      {/* Ideas */}
      {ideas?.length > 0 ? (
        <div className="ideas-grid">
          {ideas.map((idea, index) => (
            <IdeaCard
              key={idea.id || index}
              idea={idea}
              index={index}
              brand={brand}
              onSelect={onSelectIdea}
              loading={loading}
              onFeedbackRecorded={() => setWeightsRefreshKey((k) => k + 1)}
            />
          ))}
        </div>
      ) : (
        <div className="ideas-empty">
          <div className="ideas-empty-icon">
            <Sparkles size={24} />
          </div>

          <h2>No concepts to display yet.</h2>

          <p>
            Generate concepts from your brand context and
            available Instagram trend signals.
          </p>

          <button
            type="button"
            className="ideas-empty-action"
            onClick={onRegenerate}
            disabled={regenerating || loading}
          >
            <Sparkles size={14} />
            {regenerating ? 'Creating concepts...' : 'Generate concepts'}
          </button>
        </div>
      )}
    </div>
  )
}
