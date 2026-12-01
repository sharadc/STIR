# Documentation site

The STIR website uses Astro and Starlight. Edit the Markdown and MDX pages in
`src/content/docs/`. Starlight uses those pages to build the site and its search index.

MDX guides display complete programs by importing their plain `.stir` files with
`?raw` and rendering them with Starlight's `Code` component. Edit the corresponding
`.stir` file to update both the standalone program and the rendered example.
[Teaching programs](../example/) · [Model and primitive sources](../src/)

## Preview locally

With Node.js 24 and npm, run these commands from the repository root.

```sh
cd docs
npm ci
npm run dev
```

Open the local URL printed by Astro. Use `npm run build` to generate the site in
`docs/dist/` and `npm run preview` to serve that output locally.

## Publish to GitHub Pages

1. Commit and push the documentation files and workflow to `main`.
2. In the public STIR repository, open **Settings → Pages** and set **Source**
   to **GitHub Actions**.
3. In **Actions**, run **Publish STIR documentation** from `main` if the first
   build ran before Pages was configured. Subsequent pushes to `main` trigger
   the workflow automatically.

The workflow builds and publishes the HTML and search index at the project
site's `/STIR/` path. [Astro deployment guide](https://docs.astro.build/en/guides/deploy/github/)
