# Publishing (notes for the owner)

## Where the 8-bit model should live

**Decision: ship the 8-bit model and `dpdfnet.json` inside the npm package. Attach all three model files to a
GitHub Release. Keep the export script as the way to rebuild them. Keep the `.onnx` files out of git.**

The reasons:

- **The licence allows it.** Ceva's weights, fast-dpdfnet's export and the sherpa-onnx copy are all
  Apache-2.0. Redistribution is allowed with the licence, the NOTICE and a statement of changes. `LICENSE` and
  `NOTICE` ship in the package, and `NOTICE` states the changes (section 4(b)).
- **The size does not matter in practice.** The 8-bit model adds 3.1 MB unpacked (the whole package is 2.5 MB
  gzipped). Its required dependency, onnxruntime-web 1.31.1, unpacks to 150 MB, so the model adds about 2% to an
  install.
- **It makes the package work with no setup.**
  - `createDenoiser()` finds the model next to its own code.
  - Vite 8 copies it into the build with no configuration; this was tested in dev and in a production build.
  - Node's `denoiseFile` finds it on disk.
- **It is available from a CDN.** npm CDNs serve it with `access-control-allow-origin: *` (checked on jsDelivr),
  so a page on any origin can fetch it as `modelUrl`.
- **A GitHub Release alone is not enough.** Release downloads carry no CORS header (checked), so a browser on
  another origin cannot fetch them, and every user would have to download the file and host it themselves.
- **The export script alone is a heavy requirement.** Every user would need Python, a CPU build of torch and
  fast-dpdfnet, about 1.2 GB of tooling (measured), just to get a 3 MB file.
- **fp32 stays out of the package.** At 8.7 MB, against 3.1 MB for the 8-bit model, it would make the package
  about four times as large (10.5 MB gzipped instead of 2.5 MB). Its advantages in the browser:
  - faster chunks (5.0 against 6.0 ms per 100 ms in Chrome);
  - quicker loading (0.26 against 0.54 s);
  - through `dpdfnet-web/core`, chunks shorter than 100 ms, for lower latency.

  Its output quality is the same as the 8-bit model's (within 0.02 PESQ). Offer it as a Release asset, and keep
  the export script for it.
- **Git keeps the checksums, not the models.** The binaries stay out of git history; Release assets hold them.
  The committed `models/dpdfnet.json` holds every file's sha256, so anyone can check a download or an export
  against it.

The package's `files` list already reflects this decision: `src/`, `types/`, `models/dpdfnet.json`,
`models/dpdfnet_bt_t10_qint8.onnx`, `NOTICE`, `CHANGELOG.md`, plus the README, LICENSE and package.json that npm
always includes. `bench/`, `eval/`, `demo/`, `test/`, `scripts/` and `fixtures/` are not published.

## Before the first push

1. **Fill in the placeholders.**
   - `package.json`: replace `author`, and `repository.url` (`OWNER`).
   - `NOTICE`: replace the copyright line (`OWNER_NAME`).
   - `README.md`: the "GitHub Releases" mention, if you want a direct link.
   - `CHANGELOG.md`: replace "(unreleased)" with the release date. The Release below uses this file as its
     notes.
   - The README's "Install" section installs from GitHub and downloads the 8-bit model from the demo site,
     because the package is not on npm yet. Once it is, put `npm install dpdfnet-web` back and drop the
     `modelUrl`/`modelPath` note.
2. **Keep the measurements in step.** `REPORT.md` and the tables in `README.md` come from `bench/results/` and
   `eval/results/`. If you re-run either, update both.
3. **Check the models.** `models/` must hold the model files whose hashes match `models/dpdfnet.json`:

   ```sh
   npm run check-models
   ```

   If they are missing, follow the README section "Models" and run `scripts/export_model.py`. `npm publish`
   runs this check and the tests first (`prepublishOnly`), so a package without its model cannot be published.
4. **Run the tests.** All 16 should pass and none should be skipped:

   ```sh
   npm install
   npm test
   ```

5. **Check the package contents.** Expect 19 files, about 2.5 MB:

   ```sh
   npm pack --dry-run
   ```

## Push the repository

The first commit records whatever git identity is configured, and `gh` creates the repository under its
active account. Neither is checked by the steps above, so set both for this repository first:

```sh
git config user.name                 # the name you want public; if not, set it for this repository only:
git config user.name "Your Name"
git config user.email "you@example.com"   # or your GitHub noreply address
gh auth status                       # the active account must be the one that should own the repository
```

```sh
git add -A
git status            # models/*.onnx, fixtures/, node_modules/, .cache/, eval/data/, eval/work/ must not be listed
git commit -m "dpdfnet-web 0.1.0"
gh repo create OWNER/dpdfnet-web --public --source . --push
# or: git remote add origin git@github.com:OWNER/dpdfnet-web.git && git push -u origin HEAD
```

## The demo site (GitHub Pages)

The demo and the listening samples are served from the `gh-pages` branch at
<https://sachinlodhi.github.io/dpdfnet-web/>. That branch holds only the built site, as a single commit that
each deploy replaces, so the 8-bit model it carries never enters `main`'s history. The site loads
onnxruntime-web from jsDelivr, pinned to the version in `package.json`.

```sh
node scripts/build_site.mjs                 # builds .cache/site/ (needs the 8-bit model in models/)
cd .cache/site
git init -q -b gh-pages && git add -A
# A fresh repository has no identity of its own: name the author, or your global git identity is used.
git -c user.name="NAME" -c user.email="ID+USER@users.noreply.github.com" commit -q -m "Site"
git push --force https://github.com/sachinlodhi/dpdfnet-web.git gh-pages
```

Pages is set to deploy from the `gh-pages` branch, root folder. A push redeploys it within a minute or two.

The README's "Install" and "Models" sections send people to the site's copy of the 8-bit model,
`models/dpdfnet_bt_t10_qint8.onnx`. `build_site.mjs` always includes it; keep it there until the package is on
npm or a Release holds it.

## Create the Release with the model files

```sh
git tag v0.1.0 && git push origin v0.1.0
gh release create v0.1.0 \
  models/dpdfnet_bt_t10_qint8.onnx models/dpdfnet_bt_fp32.onnx models/dpdfnet.json LICENSE NOTICE \
  --title "dpdfnet-web 0.1.0" --notes-file CHANGELOG.md
```

In the release notes, mention that the model files are Apache-2.0 derivatives of Ceva's DPDFNet, and link
`NOTICE`.

## Publish to npm (optional)

```sh
npm view dpdfnet-web            # a 404 means the name is still free (it was on 2026-12-14)
npm login
npm publish --access public     # or, from GitHub Actions: npm publish --provenance --access public
                                # (CI must first download the Release's model files into models/)
```

After publishing, check the package from a clean folder:

```sh
npm i dpdfnet-web@0.1.0
node -e "import('dpdfnet-web/node').then(m => console.log(Object.keys(m)))"
```
