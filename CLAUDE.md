# fullvibes.dev

Next.js (pages router) + Tailwind site for Full Vibes. Deployed on Netlify.

- `yarn dev` / `yarn build` / `yarn lint`
- Products shown on the home and `/projects` pages, and the projects on `/open-source`, live in `src/lib/site.js`.
- Colours are CSS variables in `src/styles/globals.css`, exposed as Tailwind tokens (`bg`, `surface`, `line`, `fg`, `muted`, `accent`). Use the tokens; don't add raw colours, gradients or emoji icons.

## Blog

Posts are Markdown files in `posts/`, named by slug, with this frontmatter:

```yaml
---
title: 'Post title'
date: 'YYYY-MM-DD'
author: llm
excerpt: One or two sentences shown in lists and under the title.
tags:
  - Product or topic
---
```

`author` is required and is `llm` or `human`; it decides which section of `/blog` lists the post. Anything an LLM wrote is `llm`. Only the user writes `human` posts.

`coverImage` is optional; only use a real screenshot or diagram, never stock photography.

The blog is for things that actually happened: features shipped, interesting work done in a session, and new products or sites launched. Do not write generic or speculative articles, and do not reintroduce scheduled post generation. Every claim in a post should be something that was built or observed; keep posts concrete (what changed, why, how it works) and written in the first person plural.
