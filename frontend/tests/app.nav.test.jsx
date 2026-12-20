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
  localStorage.setItem('brandpulse_session', JSON.stringify({ customerName: 'ChaiLab', username: 'chailab', brand_id: 'b1', mode: 'full' }))
})

const pages = [
  ['Script Studio', /Generate Long-Form Script/i],
  ['Data Status', /Data Pipeline Status/i],
  ['Competitors', /Competitor Discovery/i],
  ['Models', /Evaluation Cards/i],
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
