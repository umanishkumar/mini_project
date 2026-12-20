// @vitest-environment jsdom
import { describe, it, expect, beforeAll, vi } from 'vitest'
import { render, waitFor, cleanup } from '@testing-library/react'
import React from 'react'

const realFetch = globalThis.fetch
beforeAll(() => {
  globalThis.fetch = (u, o) => realFetch(String(u).startsWith('/') ? 'http://localhost:8000' + u : u, o)
})
const brand = { brand_id: 'b1', name: 'ChaiLab', industry: 'food_beverage', hashtags: ['chai'], tone: 'Friendly', audience: 'Students', description: 'Tea brand' }

async function load(path) { return (await import(path)).default }
const cases = [
  ['CompetitorsPage', '../src/components/CompetitorsPage.jsx', { brand }],
  ['CompetitorsPage(no brand)', '../src/components/CompetitorsPage.jsx', { brand: null }],
  ['DataStatusPage', '../src/components/DataStatusPage.jsx', { brand, brandId: 'b1' }],
  ['DataStatusPage(no brand)', '../src/components/DataStatusPage.jsx', { brand: null, brandId: undefined }],
  ['ModelPage', '../src/components/ModelPage.jsx', { brand }],
  ['ModelPage(no brand)', '../src/components/ModelPage.jsx', { brand: null }],
  ['PreferencePanel', '../src/components/PreferencePanel.jsx', { brand }],
]
describe('pages render without crashing against the real backend', () => {
  for (const [name, path, props] of cases) {
    it(name, async () => {
      const errs = []
      const onErr = (e) => errs.push(e.error?.message || e.message)
      window.addEventListener('error', onErr)
      const C = await load(path)
      let crashed = null
      try {
        const { container } = render(React.createElement(C, props))
        await new Promise((r) => setTimeout(r, 2500))
        console.log(`[${name}] text length:`, container.textContent.length, '| sample:', container.textContent.slice(0, 120).replace(/\s+/g, ' '))
        expect(container.textContent.length).toBeGreaterThan(20)
      } catch (e) { crashed = e }
      window.removeEventListener('error', onErr)
      cleanup()
      if (errs.length) console.log(`[${name}] RUNTIME ERRORS:`, errs.slice(0, 3))
      if (crashed) throw crashed
      expect(errs).toEqual([])
    }, 15000)
  }
})
