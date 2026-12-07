import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

// Assistant replies arrive as Markdown. Raw HTML stays disabled (react-markdown's
// default), so the renderer can't inject markup into the Electron window.
export function AssistantMarkdown({ text }: { text: string }) {
  return (
    <div className="[&>:first-child]:mt-0 [&>:last-child]:mb-0">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          h1: (p) => <h1 className="mt-3 mb-1.5 text-base font-semibold" {...p} />,
          h2: (p) => <h2 className="mt-3 mb-1.5 text-[0.95rem] font-semibold" {...p} />,
          h3: (p) => <h3 className="mt-2.5 mb-1 text-sm font-semibold" {...p} />,
          h4: (p) => <h4 className="mt-2 mb-1 text-sm font-medium" {...p} />,
          p: (p) => <p className="my-1.5 leading-relaxed" {...p} />,
          ul: (p) => <ul className="my-1.5 list-disc space-y-1 pl-5" {...p} />,
          ol: (p) => <ol className="my-1.5 list-decimal space-y-1 pl-5" {...p} />,
          li: (p) => <li className="[&>p]:my-0" {...p} />,
          a: (p) => (
            <a
              className="underline underline-offset-2 hover:text-foreground"
              target="_blank"
              rel="noopener noreferrer"
              {...p}
            />
          ),
          code: ({ className, ...p }) =>
            className ? (
              <code className={className} {...p} />
            ) : (
              <code className="rounded bg-background/70 px-1 py-0.5 font-mono text-[0.85em]" {...p} />
            ),
          pre: (p) => (
            <pre
              className="my-2 overflow-x-auto rounded-md bg-background/70 p-2.5 font-mono text-xs [&>code]:bg-transparent [&>code]:p-0"
              {...p}
            />
          ),
          blockquote: (p) => (
            <blockquote className="my-2 border-l-2 border-border pl-3 text-muted-foreground" {...p} />
          ),
          hr: (p) => <hr className="my-3 border-border" {...p} />,
          table: (p) => (
            <div className="my-2 overflow-x-auto">
              <table className="w-full border-collapse text-xs" {...p} />
            </div>
          ),
          th: (p) => <th className="border border-border px-2 py-1 text-left font-medium" {...p} />,
          td: (p) => <td className="border border-border px-2 py-1 align-top" {...p} />,
        }}
      >
        {text}
      </Markdown>
    </div>
  )
}
