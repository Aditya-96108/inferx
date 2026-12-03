# Vercel deployment

## Entrypoint and runtime

`pyproject.toml` declares `src.inferx.api:app` as Vercel's Python entrypoint. The Vercel Python runtime supports Python 3.12, selected by `.python-version`; the project's `requires-python` range also permits 3.13. The project uses a `src/` package layout and the entrypoint import was smoke-tested locally as `src.inferx.api:app`.

The main project dependencies are FastAPI, Pydantic and Uvicorn. Transformer packages remain isolated in `requirements-cloud.txt` and are not Vercel runtime dependencies. `vercel.json` excludes tests, docs, experiments, notebooks, all dataset files, optional cloud requirements, caches and checkpoints. It deliberately does not exclude `artifacts/` or `src/inferx/`.

The active local classifier is `rules-v1`, which needs no artifact. If a Vercel environment selects `statistical-v3` or `tfidf-logreg-v1`, it must also set `INFERX_MODEL_PATH` to a JSON artifact that is included in the deployment. No such trained classifier artifact is currently tracked. The configured default remains rules unless the Vercel project overrides `INFERX_CLASSIFIER`.

## Bundle, plan and filesystem

Vercel documents a 500 MB uncompressed maximum for Python function bundles. The checked source package is about 39 KB. The local installed directories for the listed runtime dependencies total about 15.3 MB; this is a dependency-size estimate, not a measured Vercel deployment archive. The resulting lightweight app is well below the documented bundle limit, with room for the Python runtime layer. The Hobby plan includes Vercel Functions and is sufficient for the API's short, synchronous request path. Function duration limits vary between Vercel's current plan/configuration documentation; this project does not set a custom duration.

Vercel Functions have a read-only filesystem, with temporary `/tmp` scratch space. InferX's API does not write request data to local disk. The optional JSON classifier loads its configured artifact at process startup and only reads it during requests. Process memory is not durable or shared between function instances; this service currently stores no user session state.

## Secrets and live verification

`.env.local` is Git-ignored for local testing. Vercel deployments should receive secrets through the project's Environment Variables settings, not a committed file. A production deployment has not been verified from this workspace. After Vercel builds the commit, check the deployment's build logs and request:

```text
GET https://<deployment-domain>/health
GET https://<deployment-domain>/ready
GET https://<deployment-domain>/docs
GET https://<deployment-domain>/openapi.json
```

Expect HTTP 200 from all four endpoints. If the GitHub commit does not trigger Vercel, confirm the repository integration, production branch (`main`), project root, Python runtime, and configured environment variables in the Vercel dashboard, then redeploy the latest `main` commit.

The default deployment remains local `rules-v1` and `local-first`. If enabling a remote classifier or Jev decision mode, add the provider key and a separate `INFERX_SERVICE_API_KEY` through Vercel Environment Variables, redeploy, and configure Gateway spend controls plus an edge rate limit before public use. Remote decision calls send request text/context to the provider and may incur usage charges. See [JEV decision setup and limits](JEV_DECISIONS.md).

## References

- [Python entrypoints, dependency files and bundle exclusions](https://vercel.com/docs/functions/runtimes/python)
- [FastAPI app discovery and `tool.vercel.entrypoint`](https://vercel.com/kb/guide/ship-a-fastapi-app-on-vercel)
- [Function runtime and filesystem limits](https://vercel.com/docs/functions/runtimes)
- [Vercel Hobby plan limits](https://vercel.com/docs/plans/hobby)
- [Python function bundle limits](https://vercel.com/docs/functions/limitations)

References checked 2026-12-03. Vercel may update plan and runtime limits; verify the project's current settings before release.
