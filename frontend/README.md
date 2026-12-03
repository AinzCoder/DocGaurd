# DocGuard frontend

The DocGuard frontend is a Next.js App Router application using TypeScript,
Tailwind CSS, Axios, and the existing project dependencies.

## Local setup

From this directory, install dependencies and start the development server:

```powershell
npm ci
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The backend defaults to
`http://127.0.0.1:8000`. To use another backend URL, copy `.env.example` to
`.env.local` and set `NEXT_PUBLIC_API_BASE_URL`. Local environment files are
ignored by Git.

The dashboard makes only a read-only `GET /` request to display backend
connectivity. Analysis, indexing, documentation generation, approval, and
rejection are not triggered automatically.

## Workspace navigation

Select a local path under **Repository**, then use **Analysis** for full scans,
coverage, Git drift, or the search index. **AI Documentation** provides
generation, review, decision history, and change suggestions. To review a
saved preview, select its repository and retrieve it by generation ID.
Choose **Full Documentation** to generate all supported symbols, or **Missing
Documentation** to fill gaps. Both preserve existing content and show the
proposed final target file before approval. If a class is documented in another
Markdown file, select that file explicitly; ambiguous mappings require manual
resolution. Approval remains explicit and rejects previews when Java sources,
source inventory, or coverage-relevant documentation change.

After a confirmed approval, the completion page reloads the persisted generation
and its audit, including any deferred symbols. Its Markdown viewer shows the
approved content, not a live read of the target file. Rejection returns to the
configuration without modifying documentation. Completion does not establish
repository-wide documentation coverage.

Generation can wait for Groq capacity and displays the backend's current
capacity status. Temporary limits are retried within the backend's generation
deadline; daily quota exhaustion and oversized requests require intervention.
Capacity coordination is process-local, not shared between backend workers.

The selected repository is normally held in page state and is not restored
after a full page reload. The completion workflow additionally keeps its
repository selection in browser session storage and verifies its identity
against the persisted record before restoring it. If storage is unavailable or
the completion link is opened in another session, select the repository again
to use repository-specific actions. History shows decisions across repositories;
pending previews are retrieved by ID rather than listed there.

Hosted mode uses an OIDC login and same-origin server proxy; see the project
README for required configuration and limitations. Hosted repository imports
remain disabled, and no live identity provider has been validated. The
repository selector shows GitHub URL and ZIP options in hosted mode, but neither
submits an import until secure endpoints and verified quota-backed workspaces
are available. ZIP file validation in the interface uses a preliminary 25 MiB
limit; it is not a backend security limit. ZIP imports will not provide Git
history, so Git-based analysis may be unavailable.

In trusted local mode, select **Local Repository Path** and enter an absolute
path accessible to the backend (including Windows paths). The GitHub option
is visible but importing remains unavailable.

Preview and change-suggestion generation send selected source and
documentation context to Groq. The Groq API key belongs only in the backend
environment; the frontend must never be configured with it.

## Validation

```powershell
npx tsc --noEmit
npm run lint
npm run test:run
npm run build
```
