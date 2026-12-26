import { engine } from '../../lib/shiki'
import { withBase } from '../../lib/url'

interface Options {
  /** Type name to API slug. */
  types?: Record<string, string | undefined>
  /** Parameter or field name to the anchor of its table row. */
  names?: Record<string, string>
  output?: boolean
}

export function highlight(source: string, lang: string, options: Options = {}) {
  const { types = {}, names = {}, output = false } = options
  const anchors = new Map<number, string>()
  for (const [name, anchor] of Object.entries(names)) {
    const at = source.search(new RegExp(`(?<![\\w.])${name}(?=\\s*:(?!:))`))
    if (at >= 0) anchors.set(at, anchor)
  }
  return engine.codeToHtml(source, {
    lang,
    themes: { dark: 'networky-dark' },
    defaultColor: false,
    transformers: [
      {
        pre(node) {
          this.addClassToHast(node, 'astro-code')
          if (output) this.addClassToHast(node, 'output')
          node.properties['data-language'] = output ? 'output' : lang
        },
        line(node) {
          node.properties.class = 'syntax-line'
        },
        span(node, _line, _column, _parent, token) {
          let at = token.offset
          node.children = node.children.flatMap((child): typeof node.children => {
            if (child.type !== 'text') return [child]
            return child.value
              .split(/(\w+)/)
              .filter(Boolean)
              .map((value) => {
                const anchor = anchors.get(at)
                const slug = Object.hasOwn(types, value) ? types[value] : undefined
                const href = anchor ? '#' + anchor : slug && withBase(`/api/${slug}/`)
                at += value.length
                const text = { type: 'text' as const, value }
                return href
                  ? { type: 'element' as const, tagName: 'a', properties: { href }, children: [text] }
                  : text
              })
          })
        },
      },
    ],
  })
}
