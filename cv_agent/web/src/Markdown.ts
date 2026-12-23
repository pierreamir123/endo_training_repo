// No JSX, so `node --test` can load it.
import { createElement as h, type ComponentPropsWithoutRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const PROSE = new Set(["task", "submit_decision", "inspect_original"]);
/** does this tool answer in Markdown? Everything else is data or code and keeps its spacing */
export const isMarkdown = (tool: string, path?: unknown) => PROSE.has(tool) || (tool === "read_file" && /\.md$/i.test(String(path ?? "")));

type P<T extends "table" | "a"> = ComponentPropsWithoutRef<T> & { node?: unknown };
const components = {
  // the text sits inside a panel that has its own h3
  h1: "h4", h2: "h4", h3: "h5", h4: "h5", h5: "h5", h6: "h5",
  table: ({ node: _, ...p }: P<"table">) => h("div", { className: "mdtable" }, h("table", p)),
  a: ({ node: _, ...p }: P<"a">) => h("a", { ...p, target: "_blank", rel: "noreferrer" }),
} as const;

/** Text the agents wrote. Raw HTML stays text and images are dropped: a model's note must not make the browser load an address. */
export default function Markdown({ text }: { text: string }) {
  const body = text.replace(/^@@ lines[^\n]*\n(---\n[\s\S]*?\n---\n)?/, "");
  return h("div", { className: "md" }, h(ReactMarkdown, {
    remarkPlugins: [[remarkGfm, { singleTilde: false }]], // "~18.6 mm" means about, not struck out
    disallowedElements: ["img"], components, children: body,
  }));
}
