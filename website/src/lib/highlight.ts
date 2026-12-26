import { engine } from './shiki'
import { withBase } from './url'

export function highlight(
  source: string,
  lang: string,
  options: {
    types?: Record<string, string | undefined>
    tab?: string
    hidden?: boolean
    output?: boolean
  } = {},
) {
  const links = options.types
  return engine.codeToHtml(source, {
    lang,
    themes: { dark: 'networky-dark' },
    defaultColor: false,
    transformers: [
      {
        pre(node) {
          this.addClassToHast(node, 'astro-code')
          if (options.output) this.addClassToHast(node, 'output')
          node.properties['data-language'] = lang
          if (options.hidden) node.properties.hidden = true
        },
        code(node) {
          if (options.tab) node.properties['data-code'] = options.tab
        },
        line(node) {
          node.properties.class = 'syntax-line'
        },
        span(node) {
          // Keep links to referenced API types inside the original syntax token.
          if (!links) return
          const parts: typeof node.children = []
          for (const child of node.children) {
            if (child.type !== 'text') {
              parts.push(child)
              continue
            }
            for (const text of child.value.split(/(\b[A-Z]\w*\b)/)) {
              if (!text) continue
              const token = { type: 'text' as const, value: text }
              const slug = Object.hasOwn(links, text) ? links[text] : undefined
              parts.push(
                slug
                  ? {
                      type: 'element',
                      tagName: 'a',
                      properties: { href: withBase('/api/' + slug + '/') },
                      children: [token],
                    }
                  : token,
              )
            }
          }
          node.children = parts
        },
      },
    ],
  })
}
