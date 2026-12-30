const BASE = '/api'

export function setAuthToken(token) {
  if (typeof window !== 'undefined' && window.localStorage) {
    if (token) {
      window.localStorage.setItem('brandpulse_token', token)
    } else {
      window.localStorage.removeItem('brandpulse_token')
    }
  }
}

export function getAuthToken() {
  if (typeof window !== 'undefined' && window.localStorage) {
    return window.localStorage.getItem('brandpulse_token') || ''
  }
  return ''
}

export const AUTH_EXPIRED_EVENT = 'brandpulse:auth-expired'

async function req(path, options = {}) {
  const token = getAuthToken()
  const authHeader = token ? { Authorization: `Bearer ${token}` } : {}
  const res = await fetch(`${BASE}${path}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...authHeader,
      ...options.headers,
    },
  })

  if (!res.ok) {
    // Expired / invalid JWT: drop the token and let the app return to the login screen.
    if (res.status === 401 && token && !path.startsWith('/auth/')) {
      setAuthToken('')
      if (typeof window !== 'undefined' && window.dispatchEvent) {
        window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT))
      }
    }
    let message = `HTTP ${res.status}`
    let code = null
    let field = null
    let hint = null

    try {
      const errorData = await res.json()
      const payload = errorData.detail && typeof errorData.detail === 'object'
        ? errorData.detail
        : errorData

      message =
        payload.message ||
        (typeof errorData.detail === 'string' ? errorData.detail : null) ||
        message
      code = payload.code || null
      field = payload.field || null
      hint = payload.hint || null
    } catch {
      message = await res.text().catch(() => message)
    }

    const err = new Error(hint ? `${message} (${hint})` : message)
    err.status = res.status
    err.code = code
    err.field = field
    err.hint = hint
    err.rawMessage = message
    throw err
  }

  return res.json()
}

export const api = {
  // Brand
  saveBrand: (config) =>
    req('/brand', {
      method: 'POST',
      body: JSON.stringify(config),
    }),

  getBrand: (brandId) =>
    req(`/brand${brandId ? `?brand_id=${encodeURIComponent(brandId)}` : ''}`),

  // Trends
  getTrends: (brand) =>
    req('/trends', {
      method: 'POST',
      body: JSON.stringify(brand),
    }),

  // AI Content Ideas
  generateIdeas: (brand, trends, excludeTitles = [], creativeAngle = null) => {
    const rawTrends = trends && typeof trends === 'object' ? trends : {}
    const sanitizedPosts = Array.isArray(rawTrends.posts)
      ? rawTrends.posts.map((post) => {
          if (!post || typeof post !== 'object' || !Array.isArray(post.hashtags)) return post
          const seen = new Set()
          const cleanedTags = []
          for (const tag of post.hashtags) {
            const trimmed = String(tag || '').trim()
            const key = trimmed.replace(/^#+/, '').toLowerCase()
            if (!key || seen.has(key)) continue
            seen.add(key)
            cleanedTags.push(trimmed.slice(0, 80))
            if (cleanedTags.length >= 20) break
          }
          return { ...post, hashtags: cleanedTags }
        })
      : rawTrends.posts
    const sanitizedTrends = Array.isArray(rawTrends.posts)
      ? { ...rawTrends, posts: sanitizedPosts }
      : rawTrends
    return req('/generate', {
      method: 'POST',
      body: JSON.stringify({
        brand,
        trends: sanitizedTrends,
        exclude_titles: excludeTitles,
        ...(creativeAngle ? { creative_angle: creativeAngle } : {}),
      }),
    })
  },

  // Guardrails & Opportunity Engine
  getGuardPolicy: () =>
    req('/guard/policy'),

  getGuardStatus: () =>
    req('/guard/status'),

  checkGuardText: (text) =>
    req('/guard/check', {
      method: 'POST',
      body: JSON.stringify({ text }),
    }),

  submitFeedback: (payload) =>
    req('/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getModelWeights: (brandName, brandId) => {
    const params = new URLSearchParams()
    if (brandName) params.set('brand_name', brandName)
    if (brandId) params.set('brand_id', brandId)
    const qs = params.toString()
    return req(`/model/weights${qs ? `?${qs}` : ''}`)
  },

  // Onboarding
  extractOnboarding: (brandName, description, brandId) =>
    req('/onboarding/extract', {
      method: 'POST',
      body: JSON.stringify({
        brand_id: brandId || null,
        brand_name: brandName,
        description,
      }),
    }),

  confirmOnboarding: (payload) =>
    req('/onboarding/confirm', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Data Status & Incremental Collector
  getDataStatus: (brandId) =>
    req(`/data/status${brandId ? `?brand_id=${encodeURIComponent(brandId)}` : ''}`),

  getDataFreshness: (brandId) =>
    req(`/data/freshness${brandId ? `?brand_id=${encodeURIComponent(brandId)}` : ''}`),

  runCollector: (brand) =>
    req('/collector/run', {
      method: 'POST',
      body: JSON.stringify(brand),
    }),

  // Local Customer Auth
  signup: (payload) =>
    req('/auth/signup', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  login: (payload) =>
    req('/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Phase 2: Domains, Competitors, Windowed Trends & Model Cards
  getDomains: () =>
    req('/domains'),

  discoverCompetitors: (brandId) =>
    req('/competitors/discover', {
      method: 'POST',
      body: JSON.stringify({ brand_id: brandId }),
    }),

  confirmCompetitor: (payload) =>
    req('/competitors/confirm', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getCompetitors: (brandId) =>
    req(`/competitors?brand_id=${encodeURIComponent(brandId)}`),

  getWindowedTrends: (domainOrBrand, window = '7d') =>
    req(`/trends/${encodeURIComponent(domainOrBrand)}?window=${encodeURIComponent(window)}`),

  serveAndRefreshTrends: (payload) =>
    req('/trends/serve-refresh', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getRefreshStatus: (brandId) =>
    req(`/trends/refresh-status/${encodeURIComponent(brandId)}`),

  getHealth: () =>
    req('/health'),

  // Intelligence planner (POST /api/intelligence/plan)
  planIntelligence: (payload) =>
    req('/intelligence/plan', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getSystemStatus: () =>
    req('/system/status'),

  // Phase 4: Creator Studio & Content Management
  studioGenerate: (payload) =>
    req('/studio/generate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  studioListScripts: (brandId, campaign = '', contentStatus = '') => {
    const params = new URLSearchParams({ brand_id: brandId })
    if (campaign) params.set('campaign', campaign)
    if (contentStatus) params.set('content_status', contentStatus)
    return req(`/studio/scripts?${params.toString()}`)
  },

  studioGetScript: (scriptId) =>
    req(`/studio/scripts/${encodeURIComponent(scriptId)}`),

  studioUpdateScript: (scriptId, payload) =>
    req(`/studio/scripts/${encodeURIComponent(scriptId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  studioFeedback: (payload) =>
    req('/studio/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getHookPerformance: (domain = '') =>
    req(`/hooks/performance${domain ? `?domain=${encodeURIComponent(domain)}` : ''}`),

  // Admin Pipeline Dashboard
  getAdminPipelineOverview: () =>
    req('/admin/pipeline/overview'),

  startAdminPipeline: () =>
    req('/admin/pipeline/start', { method: 'POST' }),

  stopAdminPipeline: () =>
    req('/admin/pipeline/stop', { method: 'POST' }),

  runAdminPipelineSlot: (domain = null) =>
    req('/admin/pipeline/run-slot', {
      method: 'POST',
      body: JSON.stringify({ domain }),
    }),

  forceAdminRetrain: (task) =>
    req('/admin/pipeline/retrain', {
      method: 'POST',
      body: JSON.stringify({ task, force: true }),
    }),

  resolveAdminReview: (itemId, verifiedLabel, annotatorId = 'admin') =>
    req(`/admin/pipeline/review/${encodeURIComponent(itemId)}`, {
      method: 'POST',
      body: JSON.stringify({ verified_label: verifiedLabel, annotator_id: annotatorId }),
    }),

  dismissAdminReview: (itemId) =>
    req(`/admin/pipeline/review/${encodeURIComponent(itemId)}/dismiss`, {
      method: 'POST',
    }),

  labelPendingWithLLM: (maxPosts = 25) =>
    req('/admin/pipeline/label-pending', {
      method: 'POST',
      body: JSON.stringify({ max_posts: maxPosts }),
    }),

  getReviewQueue: (status = 'pending') =>
    req(`/models/review-queue?status=${encodeURIComponent(status)}`),

  resolveReviewItem: (itemId, verifiedLabel) =>
    req(`/models/review-queue/${encodeURIComponent(itemId)}`, {
      method: 'POST',
      body: JSON.stringify({ verified_label: verifiedLabel }),
    }),

  getModelDrift: () =>
    req('/models/drift'),

  getModelCards: () =>
    req('/models/cards'),

  predictModel: (payload) =>
    req('/models/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Phase 3: Preference Profile & Offline Replay Evaluation
  getPreferences: (brandId) =>
    req(`/preferences/${encodeURIComponent(brandId)}`),

  recordPreferenceSignal: (brandId, payload) =>
    req(`/preferences/${encodeURIComponent(brandId)}/signal`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  updatePreferences: (brandId, preferences, confirm = true) =>
    req(`/preferences/${encodeURIComponent(brandId)}`, {
      method: 'PUT',
      body: JSON.stringify({ preferences, confirm }),
    }),

  resetPreferences: (brandId) =>
    req(`/preferences/${encodeURIComponent(brandId)}/reset`, {
      method: 'POST',
    }),

  getReplayEvaluation: (k = 5) =>
    req(`/evaluation/replay?k=${encodeURIComponent(k)}`),
}
