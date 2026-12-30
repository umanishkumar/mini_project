// Frontend <-> backend contract test.
// Calls every method of src/api.js with a mocked fetch and verifies that each request
// (method, path, required JSON body fields) exists in the backend's OpenAPI schema.
// Refresh the schema first:  python ../scripts/export_openapi.py
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const spec = JSON.parse(readFileSync(new URL('../contract/openapi.json', import.meta.url)))

const store = {}
globalThis.window = {
  localStorage: {
    getItem: (k) => store[k] ?? null,
    setItem: (k, v) => { store[k] = String(v) },
    removeItem: (k) => { delete store[k] },
  },
  dispatchEvent: (e) => { events.push(e.type); return true },
}
globalThis.Event = class { constructor(t) { this.type = t } }
const events = []

let calls = []
let nextStatus = 200
globalThis.fetch = async (url, opts = {}) => {
  calls.push({ url: String(url), method: (opts.method || 'GET').toUpperCase(), body: opts.body ? JSON.parse(opts.body) : null })
  return {
    ok: nextStatus < 400,
    status: nextStatus,
    json: async () => (nextStatus < 400 ? {} : { detail: 'Invalid or expired token' }),
    text: async () => '',
  }
}

const { api, AUTH_EXPIRED_EVENT, setAuthToken } = await import('../src/api.js')

const resolve = (s) => (s?.$ref ? spec.components.schemas[s.$ref.split('/').pop()] : s)

function findOperation(method, urlPath) {
  for (const [tpl, ops] of Object.entries(spec.paths)) {
    const re = new RegExp('^' + tpl.replace(/\{[^}]+\}/g, '[^/]+') + '$')
    if (re.test(urlPath) && ops[method.toLowerCase()]) return ops[method.toLowerCase()]
  }
  return null
}

const brand = { name: 'ChaiLab', tone: 'Friendly', audience: 'Students', description: 'Tea brand', industry: 'food_beverage', hashtags: ['chai'] }
const idea = { title: 'x', hook: 'y' }
const samples = {
  saveBrand: [brand], getBrand: ['b1'], getTrends: [brand],
  generateIdeas: [brand, {}, ['t'], 'angle'],
  getGuardPolicy: [], getGuardStatus: [], checkGuardText: ['hello brand'],
  submitFeedback: [{ idea_id: 'i1', action: 'approve' }],
  getModelWeights: ['ChaiLab', 'b1'],
  extractOnboarding: ['ChaiLab', 'Tea brand', 'b1'],
  confirmOnboarding: [{ brand_name: 'ChaiLab' }],
  getDataStatus: ['b1'], getDataFreshness: ['b1'], runCollector: [brand],
  signup: [{ email_or_username: 'a@b.co', password: 'pass1234', brand_name: 'ChaiLab' }],
  login: [{ email_or_username: 'a@b.co', password: 'pass1234' }],
  getDomains: [], discoverCompetitors: ['b1'],
  confirmCompetitor: [{ brand_id: 'b1', handle: '@rival' }],
  getCompetitors: ['b1'], getWindowedTrends: ['food_beverage', '7d'],
  serveAndRefreshTrends: [{ brand_id: 'b1' }], getRefreshStatus: ['b1'],
  getHealth: [], planIntelligence: [{ user_request: 'Plan a launch campaign' }],
  getSystemStatus: [],
  studioGenerate: [{ brand_id: 'b1' }], studioListScripts: ['b1', 'c', 'draft'],
  studioGetScript: ['s1'], studioUpdateScript: ['s1', { status: 'approved' }],
  studioFeedback: [{ brand_id: 'b1', script_id: 's1' }],
  getHookPerformance: ['food_beverage'], getReviewQueue: ['pending'],
  resolveReviewItem: ['r1', 'educational'], getModelDrift: [], getModelCards: [],
  predictModel: [{ text: 'hello' }], getPreferences: ['b1'],
  recordPreferenceSignal: ['b1', { signal: 'like' }], updatePreferences: ['b1', {}, true],
  resetPreferences: ['b1'], getReplayEvaluation: [5],
  getAdminPipelineOverview: [], startAdminPipeline: [], stopAdminPipeline: [],
  runAdminPipelineSlot: ['tech_gadgets'], forceAdminRetrain: ['category'],
  resolveAdminReview: ['r1', 'educational', 'admin'], dismissAdminReview: ['r1'],
  labelPendingWithLLM: [25],
}

const PAUSED_API_METHODS = new Set([
  'submitFeedback',
  'getModelWeights',
  'discoverCompetitors',
  'confirmCompetitor',
  'getCompetitors',
  'planIntelligence',
  'getPreferences',
  'recordPreferenceSignal',
  'updatePreferences',
  'resetPreferences',
  'getReplayEvaluation',
])

const ENABLE_PAUSED = process.env.VITE_ENABLE_PAUSED === 'true'

for (const [name, fn] of Object.entries(api)) {
  if (!ENABLE_PAUSED && PAUSED_API_METHODS.has(name)) {
    test(`api.${name} matches backend contract`, { skip: 'paused feature' }, () => {})
    continue
  }
  test(`api.${name} matches backend contract`, async () => {
    assert.ok(samples[name], `no sample args for api.${name} - add one to this test`)
    calls = []
    nextStatus = 200
    await fn(...samples[name])
    assert.equal(calls.length, 1)
    const { url, method, body } = calls[0]
    const urlPath = url.split('?')[0]
    const op = findOperation(method, urlPath)
    assert.ok(op, `${method} ${urlPath} does not exist in backend OpenAPI`)
    const schema = resolve(op.requestBody?.content?.['application/json']?.schema)
    if (schema?.required) {
      for (const field of schema.required) {
        assert.ok(body && field in body, `${method} ${urlPath}: required field "${field}" missing from request body`)
      }
    }
    if (schema?.properties) {
      for (const field of schema.required || []) {
        const nested = resolve(schema.properties[field])
        if (nested?.required && body[field] && typeof body[field] === 'object') {
          for (const nf of nested.required) assert.ok(nf in body[field], `${urlPath}: ${field}.${nf} missing`)
        }
      }
    }
  })
}

test('every backend /api route is reachable from api.js', async () => {
  const seen = new Set()
  for (const [name, fn] of Object.entries(api)) {
    if (name === 'downloadUrl') continue
    if (!ENABLE_PAUSED && PAUSED_API_METHODS.has(name)) continue
    calls = []
    await fn(...samples[name])
    seen.add(`${calls[0].method} ${calls[0].url.split('?')[0]}`)
  }
  const unreachable = []
  for (const [tpl, ops] of Object.entries(spec.paths)) {
    if (!tpl.startsWith('/api')) continue
    for (const m of Object.keys(ops)) {
      const re = new RegExp('^' + tpl.replace(/\{[^}]+\}/g, '[^/]+') + '$')
      const hit = [...seen].some((s) => s.startsWith(m.toUpperCase() + ' ') && re.test(s.split(' ')[1]))
      if (!hit) unreachable.push(`${m.toUpperCase()} ${tpl}`)
    }
  }
  assert.deepEqual(unreachable, [], 'backend routes with no frontend client method')
})

test('generateIdeas only sends creative_angle when provided', async () => {
  calls = []
  await api.generateIdeas(brand, {}, [])
  assert.ok(!('creative_angle' in calls[0].body))
  calls = []
  await api.generateIdeas(brand, {}, [], 'funny')
  assert.equal(calls[0].body.creative_angle, 'funny')
})

test('401 on an authed call clears token and fires auth-expired event', async () => {
  setAuthToken('abc')
  events.length = 0
  nextStatus = 401
  await assert.rejects(() => api.getCompetitors('b1'), /expired/i)
  assert.equal(store.brandpulse_token, undefined)
  assert.deepEqual(events, [AUTH_EXPIRED_EVENT])
  nextStatus = 200
})

test('401 from /auth/login (bad password) does not trigger session-expired logout', async () => {
  setAuthToken('abc')
  events.length = 0
  nextStatus = 401
  await assert.rejects(() => api.login(samples.login[0]))
  assert.deepEqual(events, [])
  nextStatus = 200
  setAuthToken('')
})

test('Authorization header is sent when a token exists', async () => {
  setAuthToken('tok')
  let seen
  const orig = globalThis.fetch
  globalThis.fetch = async (u, o) => { seen = o.headers; return { ok: true, status: 200, json: async () => ({}) } }
  await api.getDomains()
  globalThis.fetch = orig
  assert.equal(seen.Authorization, 'Bearer tok')
  setAuthToken('')
})
