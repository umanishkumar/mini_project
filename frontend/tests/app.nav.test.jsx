// @vitest-environment jsdom
import { describe, it, expect, beforeAll } from 'vitest'
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react'
import React from 'react'

const realFetch = globalThis.fetch
beforeAll(() => {
  globalThis.fetch = (u, o) => realFetch(String(u).startsWith('/') ? 'http://localhost:8000' + u : u, o)
  window.HTMLElement.prototype.scrollIntoView = () => {}
  window.scrollTo = () => {}
  window.matchMedia = window.matchMedia || (() => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} }))
  globalThis.ResizeObserver = globalThis.ResizeObserver || class { observe() {} unobserve() {} disconnect() {} }
  localStorage.setItem('brandpulse_session', JSON.stringify({ customerName: 'ChaiLab', username: 'chailab', brand_id: 'b1', mode: 'full', is_admin: true }))
})

const ENABLE_PAUSED = process.env.VITE_ENABLE_PAUSED === 'true'
const pages = [
  ['Script Studio', /Direct Idea \/ Collaboration/i],
  ['Data Status', /Data Pipeline Status/i],
  ...(ENABLE_PAUSED ? [['Competitors', /Competitor Discovery/i]] : []),
  ['Models', /Evaluation Cards/i],
  ['Admin Pipeline', /Live Pipeline Status|Admin Pipeline Access Error/i],
]

describe('sidebar navigation opens every page', () => {
  for (const [label, expected] of pages) {
    it(`clicking "${label}" opens its page`, async () => {
      const { default: App } = await import('../src/App.jsx')
      render(React.createElement(App))
      const btn = (await screen.findAllByText(label)).map((n) => n.closest('button')).find(Boolean)
      expect(btn, `sidebar button "${label}" exists`).toBeTruthy()
      expect(btn.disabled).toBe(false)
      fireEvent.click(btn)
      await waitFor(() => expect(document.body.textContent).toMatch(expected), { timeout: 8000 })
      cleanup()
    }, 20000)
  }
})
