import { withBase } from '../../lib/url'
import { shortSignature, type Entry } from './_catalog'

export const escapeHtml = (text: string) =>
  text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')

/** Everything before the parameter list, or before the type of a property. */
export function signatureHead(entry: Entry) {
  const text = shortSignature(entry)
  if (entry.kind === 'property') return text.slice(0, text.indexOf(': '))
  let depth = 0
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '<') depth++
    // The arrow of a function type inside the generics does not close them.
    if (text[i] === '>' && text[i - 1] !== '-') depth--
    if (text[i] === '(' && depth === 0) return text.slice(0, i)
  }
  return text
}

/** What a call returns and how it fails, as HTML. */
export function describeReturn({ returns }: Entry) {
  const parts = [returns.desc_html]
  if (returns.error) {
    const name = '<code>' + escapeHtml(returns.error) + '</code>'
    const href = returns.error_slug && withBase('/api/' + returns.error_slug)
    parts.push('Fails with ' + (href ? '<a href="' + href + '">' + name + '</a>' : name) + '.')
  }
  return parts.filter(Boolean).join(' ')
}

const textOnly = (html: string) =>
  html
    .replace(/<[^>]+>/g, '')
    .replace(/\s+/g, ' ')
    .trim()

/** Whether the full text says more than the summary that the page header prints. */
export const bodyAddsMore = (entry: Entry) =>
  textOnly(entry.body_html) !== escapeHtml(entry.desc).trim()
