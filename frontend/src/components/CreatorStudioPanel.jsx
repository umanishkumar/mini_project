import { useEffect, useState } from 'react'
import {
  AlertTriangle,
  Calendar,
  CheckCircle2,
  Copy,
  FileText,
  Film,
  Layers,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { api } from '../api.js'

export default function CreatorStudioPanel({ brand, opportunities = [] }) {
  const brandId = brand?.brand_id || 'default_brand'
  const [mode, setMode] = useState('direct')
  const [opportunityId, setOpportunityId] = useState('')
  const [userIdea, setUserIdea] = useState('')
  const [campaign, setCampaign] = useState('General')
  const [targetDuration, setTargetDuration] = useState(45)
  const [templateId, setTemplateId] = useState('')

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [savedScripts, setSavedScripts] = useState([])
  const [schedDate, setSchedDate] = useState('')
  const [planResult, setPlanResult] = useState(null)
  const [planLoading, setPlanLoading] = useState(false)

  async function handleGeneratePlan() {
    setPlanLoading(true)
    setError('')
    try {
      const res = await api.planIntelligence({
        brand_id: brandId,
        brand_name: brandName || 'Brand',
        industry: industry || 'Beauty & Skincare',
        topic: topic || campaign || 'Product launch',
        platform,
      })
      setPlanResult(res)
    } catch (err) {
      setError(err.message || 'Failed to generate campaign plan.')
    } finally {
      setPlanLoading(false)
    }
  }

  async function handleOpenSavedScript(s) {
    try {
      const res = await api.studioGetScript(s.script_id)
      const loaded = res?.record || (res && typeof res === 'object' ? res : null) || s
      setResult(loaded)
    } catch {
      setResult(s)
    }
  }

  async function loadScripts() {
    try {
      const res = await api.studioListScripts(brandId)
      setSavedScripts(res?.scripts || [])
    } catch {
      // ignore if unauthenticated or empty
    }
  }

  useEffect(() => {
    loadScripts()
  }, [brandId])

  async function handleGenerate(e) {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      const oppObj = opportunities.find((o) => (o.opportunity_id || o.topic) === opportunityId) || null
      const res = await api.studioGenerate({
        brand_id: brandId,
        mode,
        opportunity_id: mode === 'opportunity' ? opportunityId || null : null,
        opportunity_data: mode === 'opportunity' ? oppObj : null,
        user_idea: userIdea.trim() || null,
        target_duration_sec: Number(targetDuration) || 45,
        campaign: campaign.trim() || 'General',
        template_script_id: templateId || null,
      })
      setResult(res)
      setSchedDate(res.scheduled_date || '')
      loadScripts()
    } catch (err) {
      setError(err.message || 'Could not generate script.')
    } finally {
      setLoading(false)
    }
  }

  async function handleUpdateMeta(scriptId, patch) {
    try {
      const res = await api.studioUpdateScript(scriptId, patch)
      // Approve / un-approve is also a learning signal: POST /api/studio/feedback logs it to
      // ml/data/feedback.jsonl (the update route alone only records an "edit" preference signal).
      if (patch.content_status === 'approved' && (res?.record?.brand_id || brandId)) {
        api.studioFeedback({
          brand_id: res?.record?.brand_id || brandId,
          script_id: scriptId,
          action: 'approve',
        }).catch(() => {})
      }
      if (result && result.script_id === scriptId) {
        setResult(res.record)
      }
      loadScripts()
    } catch (err) {
      setError(err.message || 'Failed to update script.')
    }
  }

  const brief = result?.brief
  const script = result?.script
  const report = result?.verification_report

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200/80 bg-white/95 p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
              <Film size={19} className="text-indigo-600" />
              Creator Studio (Grounded Brief + 2-Check Verification)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Every scene explains why (purpose &amp; Brief evidence) and how (camera, action, voiceover, duration).
            </p>
          </div>
          {templateId && (
            <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700">
              <Copy size={12} /> Reusing template: {templateId}
              <button type="button" onClick={() => setTemplateId('')} className="ml-1 underline">clear</button>
            </span>
          )}
        </div>

        <form onSubmit={handleGenerate} className="grid gap-4 md:grid-cols-2">
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">Mode</label>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value)}
              className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
            >
              <option value="direct">Direct Idea / Collaboration (works with empty DB)</option>
              <option value="opportunity">From Opportunity Engine</option>
            </select>
          </div>

          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">Campaign</label>
            <input
              type="text"
              value={campaign}
              onChange={(e) => setCampaign(e.target.value)}
              placeholder="e.g. Summer SPF Launch"
              className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
            />
          </div>

          {mode === 'opportunity' && (
            <div className="md:col-span-2 space-y-1">
              <label className="text-xs font-medium text-slate-700">Select Opportunity</label>
              <select
                value={opportunityId}
                onChange={(e) => setOpportunityId(e.target.value)}
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
              >
                <option value="">-- Choose an opportunity --</option>
                {opportunities.map((o, idx) => (
                  <option key={o.opportunity_id || idx} value={o.opportunity_id || o.topic}>
                    {o.topic || o.label} (Score: {o.score ?? 'n/a'})
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="md:col-span-2 space-y-1">
            <label className="text-xs font-medium text-slate-700">Your Idea / Collaboration Details</label>
            <textarea
              rows={2}
              value={userIdea}
              onChange={(e) => setUserIdea(e.target.value)}
              placeholder="Describe the product angle, creator collaboration, or filming goal..."
              className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
            />
          </div>

          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">Target Duration (seconds)</label>
            <input
              type="number"
              min={15}
              max={180}
              value={targetDuration}
              onChange={(e) => setTargetDuration(e.target.value)}
              className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
            />
          </div>

          <div className="flex items-end">
            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              <Sparkles size={16} />
              {loading ? 'Generating & Verifying...' : 'Generate Verified Script'}
            </button>
          </div>
        </form>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800">
            {error}
          </div>
        )}
      </div>

      {/* What this script is based on (Creative Brief) */}
      {brief && (
        <div className="rounded-2xl border border-slate-200/80 bg-white/95 p-5 shadow-sm space-y-3">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
            <Layers size={16} className="text-indigo-600" />
            What this script is based on (Creative Brief)
          </h3>
          <div className="grid gap-2 md:grid-cols-2 text-xs">
            {[
              ['Brand DNA', brief.brand_dna],
              ['Selected Opportunity', brief.selected_opportunity],
              ['Matching Trend', brief.matching_trend],
              ['Competitor Insights', brief.competitor_insights],
              ['Audience Sentiment', brief.audience_sentiment],
              ['Preference Profile', brief.preference_profile],
              ['Top Hook Types', brief.top_hook_types],
              ['Style Examples (Untrusted Data)', brief.style_examples],
            ].map(([label, val]) => (
              <div key={label} className="rounded-xl bg-slate-50 p-3 border border-slate-100">
                <div className="font-semibold text-slate-700 mb-1">{label}</div>
                <pre className="whitespace-pre-wrap text-[11px] text-slate-600 font-sans">
                  {typeof val === 'string' ? val : JSON.stringify(val, null, 2)}
                </pre>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Script & Verification Report */}
      {script && (
        <div className="rounded-2xl border border-slate-200/80 bg-white/95 p-6 shadow-sm space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              {result.status === 'verified' ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-3 py-1 text-xs font-semibold text-emerald-800">
                  <ShieldCheck size={14} /> Verified (Check 1 + Check 2 Passed)
                </span>
              ) : result.status === 'fallback' ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-3 py-1 text-xs font-semibold text-amber-800">
                  <AlertTriangle size={14} /> Deterministic Fallback (LLM unavailable)
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-orange-100 px-3 py-1 text-xs font-semibold text-orange-800">
                  <AlertTriangle size={14} /> Needs Review (Retries: {report?.retries ?? 0})
                </span>
              )}
              <span className="text-xs text-slate-500">Total: {script.total_duration_sec}s</span>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <button
                type="button"
                onClick={() => handleUpdateMeta(result.script_id, {
                  content_status: result.content_status === 'approved' ? 'draft' : 'approved',
                })}
                className={`rounded-lg px-3 py-1.5 font-medium border ${
                  result.content_status === 'approved'
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
                    : 'bg-slate-50 border-slate-200 text-slate-700'
                }`}
              >
                Status: {result.content_status || 'draft'} (toggle)
              </button>
              <input
                type="date"
                value={schedDate}
                onChange={(e) => {
                  setSchedDate(e.target.value)
                  handleUpdateMeta(result.script_id, { scheduled_date: e.target.value })
                }}
                className="rounded-lg border border-slate-200 px-2 py-1 text-xs"
              />
            </div>
          </div>

          <div className="grid gap-3 md:grid-cols-2 text-xs bg-slate-50 p-3.5 rounded-xl">
            <div><strong>Objective:</strong> {script.objective}</div>
            <div><strong>Audience:</strong> {script.audience}</div>
          </div>

          {/* 3 Hook Options */}
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-2">3 Hook Options</h4>
            <div className="grid gap-2 md:grid-cols-3">
              {(script.hook_options || []).map((h, i) => (
                <div key={i} className="rounded-xl border border-slate-200 p-3 text-xs space-y-1">
                  <span className="inline-block rounded bg-indigo-50 px-2 py-0.5 text-[10px] font-semibold text-indigo-700">
                    {h.hook_type}
                  </span>
                  <div className="font-medium text-slate-900">&ldquo;{h.text}&rdquo;</div>
                  <div className="text-slate-500">{h.rationale} (evidence: {h.evidence})</div>
                </div>
              ))}
            </div>
          </div>

          {/* Scenes */}
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-2">Filming Blueprint (Scenes)</h4>
            <div className="space-y-2.5">
              {(script.scenes || []).map((sc, i) => (
                <div key={i} className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5">
                  <div className="flex items-center justify-between font-semibold text-slate-900">
                    <span>Scene {sc.scene_number || i + 1} ({sc.duration_sec}s) — {sc.purpose}</span>
                    <span className="text-[11px] font-normal text-indigo-700 bg-indigo-50 px-2 py-0.5 rounded">
                      evidence: {sc.evidence}
                    </span>
                  </div>
                  <div className="text-slate-700"><strong>How (Camera/Shot):</strong> {sc.shot_and_camera}</div>
                  <div className="text-slate-700"><strong>Voiceover:</strong> {sc.voiceover}</div>
                  <div className="text-slate-600"><strong>On-screen text:</strong> {sc.on_screen_text}</div>
                  <div className="text-slate-500"><strong>Preference applied:</strong> {sc.preference_applied}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-xl bg-slate-50 p-3 text-xs space-y-1">
            <div><strong>CTA:</strong> {script.cta}</div>
            <div><strong>Caption:</strong> {script.caption}</div>
          </div>

          {/* Verification Report */}
          {report && (
            <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5">
              <div className="font-semibold text-slate-800 flex items-center gap-1.5">
                <CheckCircle2 size={14} className="text-indigo-600" />
                Verification Report (Retries: {report.retries ?? 0})
              </div>
              <div>Check 1 (Deterministic): <strong>{report.check1?.passed ? 'PASS' : 'FAIL'}</strong></div>
              <div>
                Check 2 (LLM Review): <strong>{report.check2?.passed ? 'PASS' : 'FAIL'}</strong>
                {report.check2?.average_score != null && ` (avg: ${report.check2.average_score}/5)`}
              </div>
              {(report.failures || []).length > 0 && (
                <ul className="list-disc pl-5 text-rose-700">
                  {report.failures.map((f, idx) => <li key={idx}>{f}</li>)}
                </ul>
              )}
            </div>
          )}
        </div>
      )}

      {/* Saved Scripts / Content Calendar (4E) */}
      <div className="rounded-2xl border border-slate-200/80 bg-white/95 p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
            <Sparkles size={16} className="text-indigo-600" />
            Campaign Plan
          </h3>
          <button
            type="button"
            onClick={handleGeneratePlan}
            disabled={planLoading}
            className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
          >
            {planLoading ? 'Planning...' : 'Generate Campaign Plan'}
          </button>
        </div>
        {planResult && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs space-y-1">
            <div className="font-semibold text-slate-800">{planResult.summary || planResult.strategy || 'Campaign Plan Ready'}</div>
            {Array.isArray(planResult.steps) && planResult.steps.map((st, idx) => (
              <div key={idx} className="text-slate-600">• {typeof st === 'string' ? st : st.title || JSON.stringify(st)}</div>
            ))}
          </div>
        )}
      </div>

      <div className="rounded-2xl border border-slate-200/80 bg-white/95 p-5 shadow-sm space-y-3">
        <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
          <Calendar size={16} className="text-indigo-600" />
          Content Calendar &amp; Saved Scripts ({savedScripts.length})
        </h3>
        {savedScripts.length === 0 ? (
          <p className="text-xs text-slate-500">No saved scripts yet. Generate one above to start your campaign calendar.</p>
        ) : (
          <div className="divide-y divide-slate-100 text-xs">
            {savedScripts.map((s) => (
              <div key={s.script_id} className="py-2.5 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-semibold text-slate-800">{s.campaign || 'General'}</span>
                  <span className="mx-2 text-slate-300">|</span>
                  <span className="text-slate-600">{s.script?.objective?.slice(0, 70) || s.script_id}</span>
                  <span className="ml-2 rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium">
                    {s.content_status || 'draft'}
                  </span>
                  {s.scheduled_date && (
                    <span className="ml-2 text-[11px] text-indigo-600">{s.scheduled_date}</span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleOpenSavedScript(s)}
                    className="rounded-lg border border-slate-200 px-2.5 py-1 hover:bg-slate-50"
                  >
                    Open
                  </button>
                  <button
                    type="button"
                    onClick={() => setTemplateId(s.script_id)}
                    className="rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-indigo-700 hover:bg-indigo-100"
                  >
                    Reuse as Template
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
