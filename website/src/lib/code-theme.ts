import dimmed from 'shiki/themes/github-dark-dimmed.mjs'

// Plotato's code theme, with lighter comments so they stay readable on the slate surface.
export const codeTheme: typeof dimmed = JSON.parse(
  JSON.stringify(dimmed).replaceAll('#768390', '#8694a2'),
)
