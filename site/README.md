# IRON Lab site

SvelteKit static site. Pages are the markdown files listed in `content/manifest.yaml`.

```bash
just site            # vite dev
just site-build      # BASE_PATH=/iron-lab npm run build  (CI)
```

Add a page: write `content/foo.md` with `title`, `kicker`, `summary` frontmatter, then append `- foo.md` under `pages:` in the manifest.
