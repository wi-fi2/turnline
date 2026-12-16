import { defineConfig, type Plugin } from "vite";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { charts } from "./scripts/charts.mjs";

// Fills {{key}} (plain text) and [[key]] (a figure linked to its source file at the commit SHA) in
// index.html from public/data/facts.json, which scripts/build-data.mjs writes from results/.
// An unknown key fails the build, so no number on the page is typed by hand.
function facts(): Plugin {
  return {
    name: "facts",
    transformIndexHtml(html) {
      const data = JSON.parse(readFileSync(resolve(__dirname, "public/data/facts.json"), "utf8"));
      const { facts: f, meta } = data;
      const svg = charts(data);
      const get = (k: string) => {
        if (k in meta) return String(meta[k]);
        if (k.startsWith("chart:")) {
          const c = svg[k.slice(6)];
          if (!c) throw new Error(`index.html: unknown chart ${k}`);
          return c;
        }
        if (!(k in f)) throw new Error(`index.html: unknown fact {{${k}}}`);
        return f[k].text;
      };
      return html
        .replace(/\[\[([\w:]+)\]\]/g, (_, k) => {
          if (!(k in f)) throw new Error(`index.html: unknown fact [[${k}]]`);
          return `<a class="fig" href="${f[k].src}" title="Source: ${f[k].file} at ${meta.sha7}">${f[k].text}</a>`;
        })
        .replace(/\{\{([\w:]+)\}\}/g, (_, k) => get(k));
    },
  };
}

export default defineConfig({
  base: "/turnline/",
  plugins: [facts()],
  build: { target: "es2020", assetsInlineLimit: 0 },
});
