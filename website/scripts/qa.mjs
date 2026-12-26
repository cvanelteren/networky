import { chromium } from 'playwright-core'
import { preview } from 'astro'
import { mkdirSync, writeFileSync } from 'node:fs'
import { strict as assert } from 'node:assert'
const out = '.qa-screenshots'
mkdirSync(out, { recursive: true })
const paths = [
  '/',
  '/getting-started/',
  '/architecture/',
  '/benchmarks/',
  '/ai-policy/',
  '/migration/',
  '/how-about/',
  '/layouts/',
  '/centrality/',
  ...[
    'degree',
    'betweenness',
    'closeness',
    'eigenvector',
    'pagerank',
    'harmonic',
    'katz',
    'coreness',
  ].map((id) => '/centrality/' + id + '/'),
  '/insights/',
  '/insights/centrality-disagreement/',
  '/insights/hypergraphs-beyond-cliques/',
  '/insights/layouts-and-illusions/',
  '/cookbook/',
  '/api/',
  '/api/python-layout-force_atlas2/',
  '/api/rust-networky-network/',
  '/api/rust-networky-hyper-edge_s_connected_components/',
  '/api/python-network-betweenness/',
  '/api/rust-networky-io-read_str/',
]
// Set QA_BASE to test a server that is already running instead of a local preview.
const server = process.env.QA_BASE
  ? null
  : await preview({ server: { port: 4617, host: '127.0.0.1' }, logLevel: 'error' })
const base = process.env.QA_BASE?.replace(/\/+$/, '') ?? 'http://127.0.0.1:' + server.port
const topnav = 'header :is(.plt-top-nav, .plt-topnav-links)'
const browsers = []
async function checkNav(page, path, device, title, shot, audit) {
  const items = page.locator(topnav + ' > a, ' + topnav + ' > .plt-nav-dropdown > button')
  assert.equal(await items.count(), 6)
  if (path !== '/' && device === 'mobile') {
    // Docs pages move the links into a drawer.
    const drawer = page.locator('[data-sidebar]')
    const toggle = page.locator('[data-sidebar-toggle]')
    assert.equal(await drawer.isVisible(), false)
    await toggle.click()
    await page.waitForSelector('[data-sidebar][data-open="true"]')
    assert.equal(await toggle.getAttribute('aria-expanded'), 'true')
    assert.equal(await drawer.locator('.plt-sidebar-link:not(.plt-toc-link):visible').count(), 11)
    await page.waitForTimeout(300)
    await shot(title + '-drawer')
    await audit()
    await page.keyboard.press('Escape')
    await drawer.waitFor({ state: 'hidden' })
    assert(await toggle.evaluate((el) => document.activeElement === el))
    await toggle.click()
    await drawer.waitFor({ state: 'visible' })
    await page.click('[data-sidebar-backdrop]', { position: { x: 10, y: 300 } })
    await drawer.waitFor({ state: 'hidden' })
    return
  }
  const { width, height } = page.viewportSize()
  if (device === 'mobile') {
    // The homepage link row scrolls sideways. Every link must be reachable.
    for (const item of await items.all()) {
      await item.scrollIntoViewIfNeeded()
      const box = await item.boundingBox()
      assert(box.x >= 0 && box.x + box.width <= width + 1, 'Nav link off screen')
    }
    await page.locator(topnav).evaluate((el) => (el.scrollLeft = 0))
  } else {
    for (const w of [1041, 1280, width]) {
      await page.setViewportSize({ width: w, height })
      assert.equal(
        await page
          .locator(topnav + ' > a:visible, ' + topnav + ' > .plt-nav-dropdown > button:visible')
          .count(),
        6,
      )
      const state = await page.evaluate((nav) => {
        const links = [
          ...document.querySelectorAll(
            'header :is(.plt-brand, .plt-topnav-brand, .plt-pkg-link, .plt-topnav-ext)',
          ),
          ...document.querySelectorAll(nav + ' > a, ' + nav + ' > .plt-nav-dropdown > button'),
        ].filter((el) => el.offsetWidth)
        const centers = links.map((el) => {
          const r = el.getBoundingClientRect()
          return r.top + r.height / 2
        })
        const row = document.querySelector(nav).parentElement
        return {
          spread: Math.max(...centers) - Math.min(...centers),
          fits:
            row.scrollWidth <= row.clientWidth &&
            document.documentElement.scrollWidth <= innerWidth,
        }
      }, topnav)
      assert(
        state.spread <= 4 && state.fits,
        'Header wraps or overflows at ' + w + ' ' + JSON.stringify(state),
      )
      if (w === 1280) await shot(title + '-1280')
    }
  }
  await page.click(topnav + ' [data-nav-dropdown-trigger]')
  const menu = page.locator(topnav + ' [data-nav-dropdown-menu] a')
  await menu.first().waitFor({ state: 'visible' })
  assert.equal(await menu.count(), 4)
  await page.waitForTimeout(250)
  for (const item of await menu.all())
    assert(
      await item.evaluate((el) => {
        const r = el.getBoundingClientRect()
        return el.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2))
      }),
      'Guides menu is covered or clipped',
    )
  await shot(title + '-guides')
  await page.keyboard.press('Escape')
  const trigger = page.locator(topnav + ' [data-nav-dropdown-trigger]')
  assert.equal(await trigger.getAttribute('aria-expanded'), 'false')
  // The menu also opens on hover, so move the pointer away.
  await page.mouse.move(5, height - 5)
  await menu.first().waitFor({ state: 'hidden' })
  // Keyboard: ArrowDown opens the menu on its first link, Escape returns to the button.
  await trigger.press('ArrowDown')
  await page.waitForFunction(() => document.activeElement?.role === 'menuitem')
  await page.keyboard.press('Escape')
  await menu.first().waitFor({ state: 'hidden' })
  assert(await trigger.evaluate((el) => document.activeElement === el))
}
const issues = [],
  results = [],
  links = new Set()
try {
  const run = async ([device, width, height, paths]) => {
    // Each group gets its own browser, so the clipboard checks cannot collide.
    const b = await chromium.launch({
      executablePath: process.env.CHROMIUM_PATH || '/usr/bin/chromium',
      args: ['--no-sandbox'],
    })
    browsers.push(b)
    const context = await b.newContext({
      viewport: { width, height },
      colorScheme: 'dark',
      permissions: ['clipboard-read', 'clipboard-write'],
    })
    const page = await context.newPage()
    page.setDefaultTimeout(8000)
    const shot = async (name, fullPage = false) =>
      page.screenshot({ path: out + '/' + name + '.png', fullPage })
    const copy = async (button, source) => {
      const expected = (await source.textContent()).trimEnd()
      assert(expected.trim())
      await page.evaluate(() => navigator.clipboard.writeText(''))
      await button.click()
      await page.waitForFunction(
        async (value) => (await navigator.clipboard.readText()) === value,
        expected,
      )
    }
    page.on('console', (m) => {
      if (m.type() === 'error') issues.push(m.text())
    })
    page.on('pageerror', (e) => issues.push(e.message))
    page.on('response', (r) => {
      if (r.status() >= 400) issues.push(r.url() + ' ' + r.status())
    })
    page.on('requestfailed', (r) =>
      issues.push({ page: page.url(), url: r.url(), reason: r.failure()?.errorText }),
    )
    const check = async (path) => {
      const title = (path.split('/').filter(Boolean).pop() || 'home') + '-' + device + '-dark'
      console.log('Checking', title)
      const response = await page.goto(base + path)
      assert.equal(response.status(), 200)
      await page.evaluate(async () => {
        const favicon = new Image()
        favicon.src = document.querySelector('link[rel=icon]').href
        await Promise.all([document.fonts.ready, favicon.decode()])
      })
      assert.equal(await page.getAttribute('link[rel="icon"]', 'href'), '/favicon.svg')
      assert.match(
        await page.getAttribute('meta[property="og:image"]', 'content'),
        /\/og-card\.png$/,
      )
      const audit = async () => {
        const state = await page.evaluate(async () => ({
          width: document.documentElement.scrollWidth,
          scheme: document.documentElement.dataset.theme,
          background: getComputedStyle(document.body).backgroundColor,
          colorScheme: getComputedStyle(document.documentElement).colorScheme,
          toggle: !!document.getElementById('theme'),
          brand: [
            ...document.querySelectorAll(
              'header :is(.plt-brand, .plt-topnav-brand), .plt-footer-title, .plt-closing-mark',
            ),
          ].map((a) => [
            a.querySelector('span, strong')?.textContent.trim(),
            a.querySelector('img')?.getAttribute('src'),
            a.querySelector('img')?.getBoundingClientRect().width > 0,
          ]),
          // Hidden tabs load their images late, so decode every source that is not ready.
          images: (
            await Promise.all(
              [...document.images]
                .filter((el) => !el.complete || !el.naturalWidth)
                // The zoom dialog has no picture until it opens.
                .filter((el) => !el.matches('dialog:not([open]) [data-lightbox-img]'))
                .map(async (el) => {
                  const copy = new Image()
                  copy.src = el.src
                  return copy.decode().then(
                    () => null,
                    () => el.src.slice(0, 200) || 'empty src',
                  )
                }),
            )
          ).filter(Boolean),
          broken: [...document.querySelectorAll('svg')].filter(
            (s) => !s.firstElementChild || /NaN|undefined|Infinity/.test(s.outerHTML),
          ).length,
          links: [...document.links].map((a) => a.href),
        }))
        assert.equal(state.scheme, 'dark', title)
        assert.equal(state.colorScheme, 'dark', title)
        assert.equal(state.background, 'rgb(14, 22, 30)', title)
        assert(!state.toggle, title)
        assert.deepEqual(state.brand, Array(2).fill(['Networky', '/logo-dark.svg', true]), title)
        // Long lines may scroll inside their own block, but the block must stay on screen.
        const badCode = await page.evaluate(() =>
          [...document.querySelectorAll('pre')]
            .filter((pre) => {
              const text = [...pre.childNodes]
                .filter((n) => !n.classList?.contains('plt-code-copy'))
                .map((n) => n.textContent)
                .join('')
              const box = pre.getBoundingClientRect()
              const scrolls = ['auto', 'scroll'].includes(getComputedStyle(pre).overflowX)
              return !(
                pre.classList.contains('astro-code') &&
                pre.querySelector(
                  'code span[style*="--shiki-dark"], code span[style^="color:#"]',
                ) &&
                text === pre.querySelector('code').textContent &&
                (pre.scrollWidth <= pre.clientWidth + 1 || scrolls) &&
                (!box.width || (box.left >= 0 && box.right <= innerWidth + 1))
              )
            })
            .map((pre) => pre.textContent.slice(0, 60)),
        )
        assert.deepEqual(badCode, [], title + ' code layout')
        if (state.width > width || state.images.length || state.broken)
          issues.push({ title, width: state.width, images: state.images, broken: state.broken })
        state.links.forEach((url) => links.add(url))
        return state.width
      }
      const scrollWidth = await audit()
      // A squeezed column makes a row taller than it is useful. Wide tables scroll instead.
      const tall = await page
        .locator('main tr')
        .evaluateAll((rows) => rows.filter((r) => r.offsetHeight > 260).map((r) => r.innerText))
      assert.deepEqual(tall, [], title + ' squeezed table')
      const blocks = await page.locator('pre.astro-code').count()
      if (!path.startsWith('/insights/') || path === '/insights/')
        assert(blocks > 0, title + ' missing highlighted code')
      const styled = await page.evaluate(() =>
        [...document.body.querySelectorAll('*')]
          .filter((el) => {
            const s = getComputedStyle(el)
            const [l, r] = [parseFloat(s.borderLeftWidth), parseFloat(s.borderRightWidth)]
            return s.textTransform === 'uppercase' || (l >= 2 && r === 0)
          })
          .map((el) => el.localName + '.' + el.className),
      )
      assert.deepEqual(styled, [], title + ' kicker or section bar')
      const checkTheme = async () => {
        const correct = await page
          .locator('pre.astro-code:visible code :is([style*="--shiki-dark"], [style^="color:#"])')
          .first()
          .evaluate((el) => {
            const sample = document.createElement('span')
            sample.style.color = el.style.getPropertyValue('--shiki-dark') || el.style.color
            document.body.append(sample)
            const same = getComputedStyle(sample).color === getComputedStyle(el).color
            sample.remove()
            return same
          })
        assert(correct, title + ' theme')
      }
      if (blocks && path !== '/layouts/') await checkTheme()
      await shot(title, path !== '/api/')
      results.push({ title, scrollWidth, blocks })
      if (path === '/' || path === '/getting-started/')
        await checkNav(page, path, device, title, shot, audit)
      if (path === '/') {
        await shot(title + '-hero')
        assert.equal(await page.innerText('.plt-hero h1'), 'Networky')
        assert.equal(
          await page.innerText('.plt-hero-slogan'),
          'Network analysis in Python and Rust.',
        )
        assert.equal(await page.getAttribute('.plt-stage-btn-primary', 'href'), '/getting-started/')
        await page.locator('#graph').waitFor()
        assert.equal(await page.locator('#layouts [data-layout]').count(), 5)
        assert.equal(await page.locator('#metrics [data-metric]').count(), 5)
        assert.equal(await page.locator('[data-example]').count(), 5)
        assert.match(await page.innerText('#annotations'), /Node 181, rank 142/)
        await page.click('[data-metric="1"]')
        assert.match(await page.innerText('#annotations'), /Node 181, rank 1\b/)
        await page.waitForTimeout(720)
        await shot(title + '-bridge')
        const canvas = page.locator('#graph')
        assert(
          await canvas.evaluate(
            (c) =>
              c.width > 0 &&
              c
                .getContext('2d')
                .getImageData(0, 0, c.width, c.height)
                .data.some((v) => v > 0),
          ),
        )
        await canvas.press('ArrowRight')
        assert.match(await page.innerText('#annotations'), /Node 0, rank /)
        await canvas.press('Escape')
        for (const tab of await page.locator('#layouts button,#metrics button').all()) {
          await tab.click()
          assert.equal(await tab.getAttribute('aria-pressed'), 'true')
          assert.doesNotMatch(await page.innerText('#annotations'), /undefined|NaN|Infinity/)
        }
        for (const tab of await page.locator('[data-install-cmd]').all()) {
          await tab.click()
          assert.equal(
            await page.innerText('[data-install-code]'),
            await tab.getAttribute('data-install-cmd'),
          )
          await copy(page.locator('[data-install-copy]'), page.locator('[data-install-code]'))
          await audit()
        }
        await page.mouse.move(0, 0)
        await page.locator('#gallery').evaluate((el) => el.scrollIntoView())
        await shot(title + '-gallery')
        assert.equal(await page.locator('#showcase .card').count(), 36)
        await page.click('#autoplay')
        assert.equal(await page.innerText('#autoplay'), 'Play')
        await page.click('#forward')
        await page.waitForFunction(
          () => document.querySelector('#caption').textContent === '2 / 36',
        )
        await page.locator('#showcase .card').nth(1).press('ArrowRight')
        await page.waitForFunction(
          () => document.querySelector('#caption').textContent === '3 / 36',
        )
        await page.keyboard.press('Enter')
        await page.locator('dialog[open] #preview svg').waitFor()
        await page.keyboard.press('Escape')
        for (const [key, n] of Object.entries({ 0: 24, 1: 4, 2: 4, 3: 4, all: 36 })) {
          await page.click('[data-topic="' + key + '"]')
          assert.equal(await page.locator('#showcase .card svg:not(.icon)').count(), n)
          await audit()
        }
        await page.click('#back')
        assert.equal(await page.innerText('#caption'), '36 / 36')
        await page.locator('[data-example="2"]').click()
        await page.waitForSelector('#metrics [data-metric="2"][aria-pressed="true"]')
        const tabs = await page.locator('[data-wb-tab]').all()
        assert.equal(tabs.length, 5)
        for (const tab of tabs) {
          const id = await tab.getAttribute('data-wb-tab')
          await tab.click()
          assert.equal(await tab.getAttribute('aria-selected'), 'true')
          const panel = page.locator('[data-wb-panel]:visible')
          assert.equal(await panel.count(), 1)
          assert.equal(await panel.getAttribute('data-wb-panel'), id)
          // Every example shows Python beside Rust.
          assert.equal(await panel.locator('pre').count(), 2)
          await audit()
          for (const pre of await panel.locator('pre').all())
            await copy(pre.locator('.plt-code-copy'), pre.locator('code'))
        }
      }
      if (path === '/getting-started/') {
        for (const id of [
          'rust-quickstart',
          'python-quickstart',
          'install',
          'build-and-measure',
          'layout',
          'communities',
          'graph-io',
          'hypergraphs',
          'directed-weighted',
        ])
          assert.equal(await page.locator('main #' + id).count(), 1, id)
        // Seven Python and Rust pairs, the source checkout, and six outputs.
        assert.equal(await page.locator('main pre').count(), 21)
        const groups = page.locator('main [data-et-sync]')
        assert.equal(await groups.count(), 7)
        for (const [i, group] of (await groups.all()).entries()) {
          for (const lang of ['rust', 'python']) {
            const tab = group.locator('[data-et-tab="' + lang + '"]')
            await tab.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }))
            const before = (await tab.boundingBox()).y
            await tab.click()
            assert(Math.abs((await tab.boundingBox()).y - before) < 2, 'tab moved ' + i)
            // Every group follows the chosen language.
            assert.equal(await page.locator('main [data-et-panel="' + lang + '"]:visible').count(), 7)
            assert.equal(await page.locator('main [data-et-panel]:visible').count(), 7)
            const pre = group.locator('pre:visible')
            await copy(pre.locator('.plt-code-copy'), pre.locator('code'))
            await audit()
          }
        }
        await groups.first().locator('[data-et-tab="python"]').press('ArrowRight')
        assert.equal(await page.locator('main [data-et-panel="rust"]:visible').count(), 7)
        await shot(title + '-rust')
        await page.goto(base + path + '#install')
        // Anchor jumps scroll smoothly, so wait until the page stops moving.
        await page.waitForFunction(
          () => {
            const same = scrollY > 0 && window.lastY === scrollY
            window.lastY = scrollY
            return same
          },
          null,
          { polling: 150 },
        )
        const top = await page.locator('#install').evaluate((el) => el.getBoundingClientRect().top)
        assert(top > 60 && top < height / 2, 'Install anchor hidden behind the header')
      }
      if (path === '/architecture/') {
        for (const [row, count] of [2, 2, 3, 1].entries()) {
          await page.click('[data-row="' + row + '"]')
          assert.equal(await page.locator('[data-neighbor].is-linked').count(), count)
        }
      }
      if (path === '/benchmarks/') {
        assert.equal(await page.locator('[data-task]').count(), 5)
        for (const task of await page.locator('[data-task]').all()) {
          const index = await task.getAttribute('data-task')
          await task.click()
          const panel = page.locator('#timing-' + index)
          assert(await panel.isVisible())
          assert.equal(await page.locator('[data-bm-view]:visible').count(), 1)
          await panel.locator('a[href="#measure-' + index + '"]').click()
          assert.equal(await page.locator('#measure-' + index + ' tbody tr:visible').count(), 5)
          await audit()
        }
      }
      if (path === '/ai-policy/') {
        assert.equal(await page.locator('main .plt-diagram-plate svg').count(), 2)
        for (const details of await page.locator('main details').all()) {
          const open = await details.evaluate((el) => el.open)
          await details.locator('summary').click()
          assert.equal(await details.evaluate((el) => el.open), !open)
        }
      }
      if (path === '/migration/') {
        for (const tab of await page.locator('[data-source]').all()) {
          await tab.click()
          assert.equal(
            await page.getAttribute('[data-panel]:visible', 'data-panel'),
            await tab.getAttribute('data-source'),
          )
          await audit()
        }
      }
      if (path === '/migration/' || path === '/cookbook/') {
        const [filter, key] =
          path === '/migration/' ? ['data-topic', 'data-row'] : ['data-filter', 'data-category']
        const rows = page.locator('main [' + key + ']')
        for (const tab of (await page.locator('button[' + filter + ']').all()).reverse()) {
          await tab.click()
          const value = await tab.getAttribute(filter)
          const shown = await rows.evaluateAll(
            (els, key) => els.filter((el) => el.offsetWidth).map((el) => el.getAttribute(key)),
            key,
          )
          assert(shown.length > 0)
          if (value === 'all') assert.equal(shown.length, await rows.count())
          else assert(shown.every((v) => v === value))
        }
      }
      if (['/migration/', '/how-about/', '/cookbook/'].includes(path)) {
        const box = page.locator('[data-embed-tabs]:has([role=tab]):visible').first()
        const tabs = await box.locator('[role=tab]').all()
        assert.equal(tabs.length, 2)
        for (const tab of tabs) {
          await tab.click()
          assert.equal(await tab.getAttribute('aria-selected'), 'true')
          if (path !== '/migration/') {
            const language = await tab.getAttribute('data-et-tab')
            const groups = page.locator('main [data-et-sync]')
            assert.equal(await groups.count(), path === '/how-about/' ? 7 : 9)
            const selected = groups.locator('[aria-selected=true][data-et-tab="' + language + '"]')
            assert.equal(await selected.count(), await groups.count())
          }
          await copy(box.locator('.pc-copy'), box.locator('[data-run]:visible code'))
          await audit()
        }
      }
      if (path === '/layouts/') {
        assert.equal(await page.locator('.mini svg').count(), 24)
        assert.equal(await page.locator('[data-ly-card]').count(), 24)
        assert.equal(await page.locator('main .plt-doc-lead').count(), 0)
        const cards = page.locator('[data-ly-card]')
        const columns = await page.locator('#gallery-grid').evaluate(
          el => getComputedStyle(el).gridTemplateColumns.split(' ').length,
        )
        assert(device === 'mobile' ? columns === 1 : columns >= 3)
        assert.equal(await cards.locator('.tile-use').count(), 24)
        const gallery = () => cards.locator('.mini').evaluateAll((els) => els.map(el => el.innerHTML))
        const cases = await page.locator('#sample option').count()
        assert(cases > 1)
        for (let i = 1; i <= cases; i++) {
          const previous = await gallery()
          await page.selectOption('#sample', { index: i % cases })
          const current = await gallery()
          assert.equal(current.length, 24)
          assert(current.every((svg, k) => svg.includes('<svg') && svg !== previous[k]))
          await audit()
        }
        const guide = page.locator('dialog[open]')
        const sources = new Set()
        for (const card of await cards.all()) {
          await card.click()
          if (!sources.size) {
            await checkTheme()
            await shot(title + '-example')
          }
          assert(await guide.evaluate(el => el.scrollWidth <= el.clientWidth + 1))
          const name = await card.locator('.tile-name').evaluate(el => el.firstChild.textContent)
          assert((await guide.locator('h3').innerText()).startsWith(name))
          assert.doesNotMatch(await guide.locator('.stats').innerText(), /undefined|NaN|Infinity/)
          assert.equal(await guide.locator('.stats strong').count(), 3)
          for (const lang of ['Python', 'Rust']) {
            await guide.locator('button[data-lang=' + lang + ']').click()
            const code = guide.locator('[data-code=' + lang + ']')
            assert(await code.isVisible())
            sources.add(await code.textContent())
            await copy(guide.locator('button.copy'), code)
          }
          await audit()
          await page.keyboard.press('Escape')
          assert.equal(await guide.count(), 0)
        }
        assert.equal(sources.size, 48)
        const families = await page
          .locator('[data-ly-cat] option')
          .evaluateAll((els) => els.map((el) => el.value).filter(Boolean))
        let total = 0
        for (const family of families) {
          await page.selectOption('[data-ly-cat]', family)
          const shown = await page
            .locator('[data-ly-card]:visible')
            .evaluateAll((els) => els.map((el) => el.dataset.family))
          assert(shown.length > 0 && shown.every((v) => v === family), family)
          total += shown.length
        }
        assert.equal(total, 24)
        await page.fill('[data-ly-search]', 'no_such_layout')
        await page.click('.plt-pt-reset')
        assert.equal(await page.locator('[data-ly-card]:visible').count(), 24)
        assert.equal(await page.locator('[data-hg-card] svg').count(), 2)
        for (const mode of ['clique', 'incidence']) {
          const old = await page.locator('[data-hg-stage]').first().innerHTML()
          await page.click('[data-hg-mode=' + mode + ']')
          assert.notEqual(await page.locator('[data-hg-stage]').first().innerHTML(), old)
          await audit()
        }
        await page.locator('main summary').click()
        await audit()
      }
      if (path.includes('centrality-disagreement')) {
        for (let i = 0; i < 2; i++) {
          await page.selectOption('#sample', { index: i })
          for (const button of await page.locator('.plt-exp-choices button').all())
            await button.click()
          await page.locator('#scores button').nth(1).click()
          await audit()
        }
      }
      if (path.includes('hypergraphs')) {
        const result = page.locator('#result')
        const old = await result.innerText()
        await page.selectOption('#threshold', '1')
        assert.notEqual(await result.innerText(), old)
        await page.locator('.plt-exp-choices button').last().click()
        assert(await page.isDisabled('#threshold'))
        await audit()
      }
      if (path.includes('illusions')) {
        await page.selectOption('#seed', '7')
        await page.check('#mirror')
        await page.locator('[type=range]').press('ArrowRight')
        await page.locator('.plt-exp-choices button').nth(3).click()
        assert(await page.isDisabled('#seed'))
        await page.click('#reset')
        assert.equal(await page.locator('[type=range]').inputValue(), '0')
        assert.equal(await page.isChecked('#mirror'), false)
        await audit()
      }
      if (path === '/centrality/') {
        await page.locator('.plt-footer').evaluate((el) => el.scrollIntoView())
        await shot(title + '-footer')
        assert.equal(await page.locator('.plt-footer .plt-footer-cols > div').count(), 3)
        assert.equal(await page.locator('.plt-footer .plt-footer-heart').count(), 1)
      }
      if (path.startsWith('/centrality/')) {
        assert.equal(await page.locator('.plt-ct-code figure').count(), 2)
        for (const figure of await page.locator('.plt-ct-code figure').all())
          await copy(figure.locator('.plt-ct-copy'), figure.locator('pre code'))
      }
      if (path === '/centrality/') {
        assert.equal(await page.locator('.plt-ct-card svg:has([data-node])').count(), 8)
      } else if (path.startsWith('/centrality/')) {
        await page.selectOption('#member', '17')
        assert.equal(await page.locator('#club .selected').getAttribute('data-node'), '17')
        await page.locator('[data-member]').first().click()
        assert.match(await page.innerText('#score'), /Rank 1,/)
        await audit()
      }
      if (path === '/api/') {
        const net = page.locator('[data-non-explorer]')
        const level = (id) => net.locator('[data-non-level=' + id + ']')
        assert.equal(await net.locator('[data-open-cluster]').count(), 7)
        assert.equal(await net.locator('a.plt-non-leaf').count(), 97)
        assert.equal(await level('meta').locator('line').count(), 13)
        // Lines between symbols, without the spokes to each hub.
        assert.equal(
          await net.locator('line:not([data-edge-a=hub], [data-edge-b=hub])').count(),
          118 + 13,
        )
        await net.evaluate((el) => el.scrollIntoView())
        await shot(title + '-explorer')
        // No two nodes may overlap, and every node must stay inside the frame.
        const tidy = async (id) => {
          const bad = await level(id).evaluate((layer) => {
            const frame = layer.closest('[data-non-explorer]').getBoundingClientRect()
            const boxes = [...layer.querySelectorAll('[data-node-id], .plt-non-subhub')]
              .filter((el) => el.offsetWidth)
              .map((el) => [el.textContent.trim().slice(0, 30), el.getBoundingClientRect()])
            const out = boxes.filter(
              ([, r]) =>
                r.left < frame.left - 1 || r.right > frame.right + 1 || r.bottom > frame.bottom + 1,
            )
            const hits = boxes.flatMap(([a, p], i) =>
              boxes
                .slice(i + 1)
                .filter(
                  ([, q]) =>
                    Math.min(p.right, q.right) - Math.max(p.left, q.left) > 2 &&
                    Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top) > 2,
                )
                .map(([b]) => a + ' / ' + b),
            )
            return [...out.map(([a]) => a), ...hits]
          })
          assert.deepEqual(bad, [], title + ' ' + id + ' nodes')
        }
        await tidy('meta')
        const clusters = await net
          .locator('[data-open-cluster]')
          .evaluateAll((els) => els.map((el) => el.dataset.openCluster))
        let total = 0
        for (const [i, id] of clusters.entries()) {
          const opener = net.locator('[data-open-cluster=' + id + ']')
          if (i % 2) {
            await page.mouse.move(0, 0)
            await opener.press('Enter')
          } else await opener.click()
          await level(id).waitFor({ state: 'visible' })
          assert.equal(await net.locator('[data-non-level]:visible').count(), 1)
          assert.equal(new URL(page.url()).searchParams.get('net'), id)
          const leaves = await level(id).locator('a.plt-non-leaf:visible').count()
          assert(leaves > 0)
          total += leaves
          // A click leaves the pointer over a symbol, which then fills the card instead.
          if (i % 2)
            assert.equal(
              await net.locator('[data-status-meta]').innerText(),
              leaves + ' linked pages',
            )
          await page.waitForTimeout(250)
          await tidy(id)
          await shot(title + '-net-' + id)
          await audit()
          if (i % 2) await page.keyboard.press('Escape')
          else await net.locator('[data-non-back]').click()
          await level('meta').waitFor({ state: 'visible' })
          assert.equal(new URL(page.url()).searchParams.get('net'), null)
        }
        assert.equal(total, 97)
        // Focus fills the symbol card. The link opens the page, and Back restores the network.
        await net.locator('[data-open-cluster=core]').click()
        const symbol = level('core').locator('a[data-node-id=network]')
        await symbol.focus()
        assert.equal(await net.locator('[data-status-title]').innerText(), 'Network')
        assert((await net.locator('[data-status-desc]').innerText()).length > 10)
        assert.match(await symbol.getAttribute('href'), /^\/api\/[^/]+\/$/)
        assert((await level('core').locator('line.is-lit').count()) > 0)
        await net.locator('[data-non-status]').scrollIntoViewIfNeeded()
        await shot(title + '-symbol')
        const target = await symbol.getAttribute('href')
        await symbol.click()
        await page.waitForURL(base + target)
        await page.waitForLoadState('networkidle')
        await page.goBack()
        await level('core').waitFor({ state: 'visible' })
        await net.locator('.plt-non-crumb.is-root').click()
        await level('meta').waitFor({ state: 'visible' })

        const count = page.locator('[data-api-count]')
        assert.equal(await page.locator('[data-api-row]').count(), 896)
        for (const lang of ['rust', 'python']) {
          await page.click('[data-rosetta-tab=' + lang + ']')
          const panel = page.locator('[data-rosetta-panel]:visible')
          assert.equal(await panel.count(), 1)
          assert.equal(await panel.getAttribute('data-rosetta-panel'), lang)
          await copy(panel.locator('.plt-code-copy'), panel.locator('pre code'))
          await audit()
        }
        const shownRows = () =>
          page.locator('[data-api-row]').evaluateAll((els) => els.filter((el) => !el.hidden).length)
        for (const [lang, n] of [
          ['rust', 726],
          ['python', 170],
        ]) {
          await page.click('[data-api-lang=' + lang + ']')
          assert.equal(await count.innerText(), n + ' matches')
          assert.equal(await shownRows(), n)
        }
        await page.click('[data-api-domain=layout]')
        await page.fill('[data-api-search]', 'force_atlas2')
        assert((await page.locator('[data-api-row]:visible').count()) > 0)
        await audit()
        await page.fill('[data-api-search]', 'no_such_symbol_zz')
        assert(await page.isVisible('[data-api-empty]'))
        await page.click('[data-api-reset]')
        assert.equal(await count.innerText(), '896 symbols')
        assert.equal(await shownRows(), 896)
      } else if (path.startsWith('/api/')) {
        for (const id of ['example', 'source'])
          assert.equal(await page.locator('main #' + id).count(), 1, title + ' #' + id)
        const params = page.locator('[data-sig-item]')
        if (path === '/api/python-network-betweenness/') assert.equal(await params.count(), 4)
        const inspector = page.locator('[data-sig-inspector]')
        for (const param of await params.all()) {
          if (device === 'desktop') {
            await param.hover()
            const tip = page.locator('[data-sig-tooltip]')
            assert(await tip.isVisible())
            const box = await tip.boundingBox()
            assert(box.x >= 0 && box.x + box.width <= width, title + ' tooltip off screen')
          }
          await param.click()
          assert(await inspector.isVisible())
          assert((await inspector.locator('[data-insp-name]').innerText()).length > 0)
          assert((await inspector.locator('[data-insp-desc]').innerText()).length > 0)
          await audit()
          await inspector.locator('[data-insp-close]').click()
          assert(await inspector.isHidden())
        }
        if (await params.count()) {
          await page.locator('[data-all-params] > summary').click()
          assert(await page.locator('[data-all-params]').evaluate((el) => el.open))
          await params.first().click()
          await page.keyboard.press('Escape')
          assert(await inspector.isHidden())
        }
        await audit()
      }
      // Every visible copy button must copy exactly the code in its block.
      if (path !== '/') {
        for (const pre of await page.locator('pre:has(> .plt-code-copy):visible').all())
          await copy(pre.locator('.plt-code-copy'), pre.locator('code'))
      }
      await audit()
      // Let Chromium finish its own tab icon request before leaving short pages.
      await page.waitForLoadState('networkidle')
    }
    for (const path of paths) {
      try {
        await check(path)
      } catch (error) {
        issues.push({ path, device, error: String(error.stack).slice(0, 700) })
      }
    }
    await context.close()
  }
  const groups = 4
  await Promise.all(
    Array.from({ length: groups }, (_, i) => paths.filter((_, j) => j % groups === i)).flatMap(
      (group) => [run(['desktop', 1440, 900, group]), run(['mobile', 390, 844, group])],
    ),
  )
  assert.equal(results.length, paths.length * 2)
  for (const link of links) {
    const url = new URL(link)
    if (url.origin !== base) continue
    const r = await fetch(url)
    assert.equal(r.status, 200, link)
    if (url.hash)
      assert((await r.text()).includes('id="' + decodeURIComponent(url.hash.slice(1)) + '"'), link)
    else await r.arrayBuffer()
  }
  console.log('Unique URLs', links.size, 'page visits', results.length, 'issues', issues.length)
  writeFileSync(
    out + '/report.json',
    JSON.stringify({ results, issues, links: [...links] }, null, 2),
  )
  assert.deepEqual(issues, [])
} finally {
  await Promise.all(browsers.map((b) => b.close()))
  await server?.stop()
}
