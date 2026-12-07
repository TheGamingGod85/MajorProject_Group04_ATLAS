import { renderToStaticMarkup } from 'react-dom/server'
import { AssistantMarkdown } from '../src/components/markdown'

const md = [
  '## Result',
  '**Bold** and *italic* with `inline code`.',
  '',
  '- one',
  '- two',
  '',
  '1. first',
  '2. second',
  '',
  '```py',
  'print("hi")',
  '```',
  '',
  '| a | b |',
  '| - | - |',
  '| 1 | 2 |',
  '',
  '[link](https://example.com)',
  '',
  '<img src=x onerror=alert(1)>',
].join('\n')

const html = renderToStaticMarkup(<AssistantMarkdown text={md} />)
const want = ['<h2', '<strong>Bold</strong>', '<ul', '<ol', '<code', '<pre', '<table', 'href="https://example.com"', 'target="_blank"']
const missing = want.filter((w) => !html.includes(w))
if (missing.length) throw new Error('missing: ' + missing.join(', '))
if (html.includes('<img')) throw new Error('raw HTML was rendered')
if (!html.includes('&lt;img')) throw new Error('raw HTML not escaped as text')
console.log('ok — markdown rendered, raw HTML escaped')
