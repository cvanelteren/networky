import { createHighlighter } from 'shiki'
import { codeTheme } from './code-theme'

// Plotato highlights code with github-dark-dimmed. The surface comes from --bg-code.
const theme = { ...codeTheme, name: 'networky-dark' }

export const engine = await createHighlighter({
  themes: [theme],
  langs: ['rust', 'python', 'bash'],
})
