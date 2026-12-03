import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import AiDocumentationPage from "./page";
import {
  generateFullDocumentation,
  getGeneration,
  getGroqCapacity,
  approveGeneration,
  rejectGeneration,
} from "@/lib/api";
import { getWindowsRepositoryIdentity } from "@/lib/repositoryIdentity";
import { RepositoryHarness } from "@/test/repositoryHarness";
import type {
  FullDocumentationResponse,
  GenerationRecord,
  GenerationPlan,
} from "@/types/api";

vi.mock("@/lib/api", () => ({
  generateFullDocumentation: vi.fn(),
  getApiErrorMessage: (error: unknown) =>
    error instanceof Error ? error.message : "Backend error",
  getGeneration: vi.fn(),
  getGroqCapacity: vi.fn(),
  approveGeneration: vi.fn(),
  rejectGeneration: vi.fn(),
}));

vi.mock("@/lib/repositoryIdentity", () => ({
  getWindowsRepositoryIdentity: vi.fn(),
}));
const { replace } = vi.hoisted(() => ({ replace: vi.fn() }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace }) }));

const repositoryPath = String.raw`D:\DocGuard\generator-fixture`;
const identity = "a".repeat(64);
const generationId = "generation-123";
const plan: GenerationPlan = {
  selected: { classes: 1, methods: 3, constructors: 0, source_files: 1 },
  deferred: { classes: 4, methods: 9, constructors: 3, source_files: 2 },
  overview: "reused",
  estimated_symbol_batches: { minimum: 1, maximum: 4 },
  estimated_primary_requests: { minimum: 1, maximum: 4 },
  estimated_input_tokens_conservative: 50240,
  estimated_completion_tokens_maximum: 1500,
  estimate_notes: "Requests exclude retries.",
};

function response(
  overrides: Partial<FullDocumentationResponse> = {}
): FullDocumentationResponse {
  return {
    repository: "generator-fixture",
    documentation_target: "docs/API.md",
    generated_markdown: "# Generated preview\n\nA method description.",
    preview_format: "merged_v1",
    generated_classes: [],
    generated_methods: [],
    skipped_documented_methods: [],
    repository_overview: null,
    errors: [],
    generation_status: "partial",
    source_hashes: { "src/A.java": "source-hash" },
    target_hash_at_generation: "target-hash",
    ambiguous_documentation_mappings: [],
    retrieval: {
      strategy: "repository_scoped_chromadb_with_local_markdown_fallback",
      vector_store_used: false,
      repository_scoped: true,
      fallback_used: true,
      fallback_count: 1,
      query_count: 2,
      retrieved_chunks: 0,
      indexing: {
        indexed_files: 1,
        skipped_files: 0,
        deleted_files: 0,
        indexed_chunks: 1,
        error_count: 0,
      },
      errors: [],
    },
    context_limits: { max_context_characters: 5000 },
    generation_id: generationId,
    approval_status: "pending",
    ...overrides,
  };
}

function record(
  overrides: Partial<GenerationRecord> = {}
): GenerationRecord {
  return {
    generation_id: generationId,
    repository: "generator-fixture",
    repository_identity: identity,
    documentation_target: "docs/API.md",
    generated_markdown: "# Generated preview\n\nA method description.",
    preview_format: "merged_v1",
    generated_classes: [],
    generated_methods: [],
    repository_overview: null,
    ambiguous_documentation_mappings: [],
    generation_status: "partial",
    created_at: "2026-11-07T10:00:00Z",
    source_hashes: { "src/A.java": "source-hash" },
    target_hash_before: "target-hash",
    status: "pending",
    ...overrides,
  };
}

function renderGenerator(path = repositoryPath, nextPath?: string) {
  return render(
    <RepositoryHarness repositoryPath={path} nextRepositoryPath={nextPath}>
      <AiDocumentationPage />
    </RepositoryHarness>
  );
}

async function prepareGenerationForm(user: ReturnType<typeof userEvent.setup>) {
  await screen.findByText(repositoryPath);
  await user.type(
    screen.getByLabelText("Target Markdown path"),
    "docs/API.md"
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(getWindowsRepositoryIdentity).mockImplementation((path) =>
    Promise.resolve(
      path === repositoryPath ? identity : "b".repeat(64)
    )
  );
  vi.mocked(getGeneration).mockResolvedValue(record());
  vi.mocked(getGroqCapacity).mockResolvedValue({ waiting: false });
});

describe("AI documentation workflow", () => {
  it.each(["approve", "reject"] as const)("returns to the correct workflow after %s", async (decision) => {
    const user = userEvent.setup();
    const pending = record();
    const audit = {
      event_type: "documentation_generation",
      generation_id: generationId, repository: "generator-fixture",
      repository_identity: identity, documentation_target: "docs/API.md",
      status: decision === "approve" ? "approved" as const : "rejected" as const,
      timestamp: "2026-11-07T10:00:00Z", source_hashes: {},
      documentation_hash_before: "before", documentation_hash_after: decision === "approve" ? "after" : "before",
      generated_classes: [], generated_methods: [], failure_reason: null,
    };
    const final = record({ status: audit.status, audit });
    vi.mocked(generateFullDocumentation).mockResolvedValue(response());
    vi.mocked(getGeneration).mockResolvedValueOnce(pending).mockResolvedValueOnce(pending).mockResolvedValueOnce(final);
    const result = { generation_id: generationId, status: audit.status, documentation_target: "docs/API.md", audit };
    vi.mocked(approveGeneration).mockResolvedValue(result);
    vi.mocked(rejectGeneration).mockResolvedValue(result);
    renderGenerator();
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await user.click(await screen.findByRole("button", { name: decision === "approve" ? "Approve update" : "Reject preview" }));
    await user.click(await screen.findByRole("button", { name: decision === "approve" ? "Confirm approval" : "Confirm rejection" }));
    if (decision === "approve") {
      await waitFor(() => expect(replace).toHaveBeenCalledWith(`/ai-documentation/complete/${generationId}`));
      expect(sessionStorage.getItem(`docguard:completion-repository:${generationId}`)).toBe(repositoryPath);
    } else {
      expect(await screen.findByText("Preview rejected. No documentation file was modified.")).toBeInTheDocument();
      expect(replace).toHaveBeenCalledWith("/ai-documentation#generation-configuration");
      expect(screen.queryByRole("region", { name: "Developer review" })).not.toBeInTheDocument();
      expect(screen.getByLabelText("Target Markdown path")).toHaveValue("docs/API.md");
      expect(sessionStorage.getItem(`docguard:last-generation:${identity}`)).toBeNull();
    }
  });

  it("shows an empty state and makes no generation or lookup requests without a repository", () => {
    renderGenerator("");

    expect(
      screen.getByRole("heading", {
        name: "Select a repository to generate documentation",
      })
    ).toBeInTheDocument();
    expect(generateFullDocumentation).not.toHaveBeenCalled();
    expect(getGeneration).not.toHaveBeenCalled();
  });

  it("sends a valid request only after click and displays partial Markdown and RAG fallback", async () => {
    const user = userEvent.setup();
    vi.mocked(generateFullDocumentation).mockResolvedValue(response());
    renderGenerator();
    expect(
      screen.getByText(/Generation sends selected source code and documentation context to Groq/)
    ).toBeInTheDocument();
    await prepareGenerationForm(user);
    await user.type(
      screen.getByLabelText("Maximum methods (optional)"),
      "3"
    );

    expect(generateFullDocumentation).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Generate preview" }));

    expect(await screen.findByRole("region", { name: "Developer review" })).toBeInTheDocument();
    expect(generateFullDocumentation).toHaveBeenCalledWith(
      {
        repository_path: repositoryPath,
        target_documentation_file: "docs/API.md",
        include_repository_overview: true,
        generation_mode: "missing",
        max_methods: 3,
      },
      expect.any(AbortSignal)
    );
    expect(
      screen.getByText("This is a partial result. Review the backend-reported warnings and errors before using the preview.")
    ).toBeInTheDocument();
    expect(screen.getByText("Local Markdown fallback used")).toBeInTheDocument();
    expect(screen.getByText("This is the proposed complete target file after merging. Repository documentation is not updated until a developer explicitly approves it.")).toBeInTheDocument();
  });

  it("requests bounded Full generation and displays the plan and partial preview", async () => {
    const user = userEvent.setup();
    const markdown = "# Existing handwritten documentation\n\n## src/A.java\n\n### A\n\nGenerated method description.";
    vi.mocked(generateFullDocumentation).mockResolvedValue(response({ generation_plan: plan, generated_markdown: markdown, generated_constructors: [] }));
    vi.mocked(getGeneration).mockResolvedValue(record({ generation_plan: plan, generated_markdown: markdown, generated_constructors: [] }));
    renderGenerator();
    await prepareGenerationForm(user);
    await user.type(screen.getByLabelText("Maximum methods (optional)"), "3");
    await user.selectOptions(screen.getByLabelText(/Generation mode/), "full");
    expect(screen.getByLabelText("Maximum methods (optional)")).toBeEnabled();
    expect(screen.getByText(/other classes and constructors may/)).toBeInTheDocument();
    expect(screen.getByLabelText("Target Markdown path")).toBeEnabled();
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await screen.findByRole("region", { name: "Proposed final Markdown" });
    expect(generateFullDocumentation).toHaveBeenCalledWith(
      {
        repository_path: repositoryPath,
        target_documentation_file: "docs/API.md",
        include_repository_overview: true,
        generation_mode: "full",
        max_methods: 3,
      },
      expect.any(AbortSignal)
    );
    const planRegion = screen.getByRole("region", { name: "Generation plan" });
    expect(within(planRegion).getByText("Deferred constructors").parentElement).toHaveTextContent("3");
    expect(within(planRegion).getByText("Conservative estimated input tokens").parentElement).toHaveTextContent("50,240");
    expect(within(planRegion).getByText(/not actual provider usage/)).toBeInTheDocument();
    expect(screen.getByText("Generated constructors").parentElement).toHaveTextContent("0");
    expect(screen.getByRole("region", { name: "Proposed final Markdown" })).toHaveTextContent(/Existing handwritten documentation.*src\/A\.java.*Generated method description/);
    expect(screen.getByText(/This is a partial result/)).toBeInTheDocument();
    expect(await screen.findByRole("region", { name: "Developer review" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Approve/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Reject/ })).toBeInTheDocument();
  });

  it("allows unlimited Full generation", async () => {
    const user = userEvent.setup();
    vi.mocked(generateFullDocumentation).mockResolvedValue(response());
    renderGenerator();
    await prepareGenerationForm(user);
    await user.selectOptions(screen.getByLabelText(/Generation mode/), "full");
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await screen.findByRole("region", { name: "Proposed final Markdown" });
    expect(generateFullDocumentation).toHaveBeenCalledWith(
      expect.objectContaining({ generation_mode: "full" }), expect.any(AbortSignal)
    );
    expect(vi.mocked(generateFullDocumentation).mock.calls[0][0]).not.toHaveProperty("max_methods");
  });

  it("allows unlimited Missing generation", async () => {
    const user = userEvent.setup();
    vi.mocked(generateFullDocumentation).mockResolvedValue(response());
    renderGenerator();
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await screen.findByRole("region", { name: "Proposed final Markdown" });
    expect(vi.mocked(generateFullDocumentation).mock.calls[0][0]).toMatchObject({ generation_mode: "missing" });
    expect(vi.mocked(generateFullDocumentation).mock.calls[0][0]).not.toHaveProperty("max_methods");
  });

  it("restores a persisted generation plan and handles legacy or malformed plans safely", async () => {
    sessionStorage.clear();
    const user = userEvent.setup();
    vi.mocked(getGeneration).mockResolvedValueOnce(record({ generation_plan: plan }));
    renderGenerator();
    await screen.findByText(repositoryPath);
    await user.type(screen.getByLabelText("Generation ID"), generationId);
    await user.click(screen.getByRole("button", { name: "Retrieve preview" }));
    expect(await screen.findByRole("region", { name: "Generation plan" })).toBeInTheDocument();
    expect(screen.getByText("Deferred methods").parentElement).toHaveTextContent("9");
    expect(screen.getAllByText("Generation ID").some((element) => element.parentElement?.textContent?.includes(generationId))).toBe(true);
    vi.mocked(getGeneration).mockResolvedValueOnce(record({ generation_plan: { ...plan, deferred: { ...plan.deferred, methods: -1 } } }));
    await user.click(screen.getByRole("button", { name: "Retrieve preview" }));
    expect(await screen.findByText(/Generation plan unavailable/)).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Generation plan" })).not.toBeInTheDocument();
    vi.mocked(getGeneration).mockResolvedValueOnce(record());
    await user.click(screen.getByRole("button", { name: "Retrieve preview" }));
    await waitFor(() => expect(getGeneration).toHaveBeenCalledTimes(3));
    expect(screen.getByText(/Generation plan unavailable/)).toBeInTheDocument();
  });

  it("rejects traversal targets and non-positive method limits without requests", async () => {
    const user = userEvent.setup();
    renderGenerator();
    await screen.findByText(repositoryPath);
    await user.type(
      screen.getByLabelText("Target Markdown path"),
      "../docs/API.md"
    );
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    expect(
      await screen.findByText(/cannot contain a '\.\.' path segment/)
    ).toBeInTheDocument();
    expect(generateFullDocumentation).not.toHaveBeenCalled();

    await user.clear(screen.getByLabelText("Target Markdown path"));
    await user.type(
      screen.getByLabelText("Target Markdown path"),
      "docs/API.md"
    );
    await user.type(
      screen.getByLabelText("Maximum methods (optional)"),
      "0"
    );
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    expect(
      await screen.findByText("Maximum methods must be a positive whole number.")
    ).toBeInTheDocument();
    expect(generateFullDocumentation).not.toHaveBeenCalled();
  });

  it("blocks duplicate submissions while generation is pending", async () => {
    const user = userEvent.setup();
    let finishGeneration:
      | ((value: FullDocumentationResponse) => void)
      | undefined;
    vi.mocked(generateFullDocumentation).mockImplementation(
      () =>
        new Promise((resolve) => {
          finishGeneration = resolve;
        })
    );
    renderGenerator();
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));

    expect(await screen.findByRole("status")).toHaveTextContent(
      "requesting Groq generation"
    );
    expect(
      screen.getByRole("button", { name: "Generating preview…" })
    ).toBeDisabled();
    expect(generateFullDocumentation).toHaveBeenCalledOnce();
    finishGeneration?.(response());
    await screen.findByRole("region", { name: "Proposed final Markdown" });
  });

  it("shows when the provider is waiting for capacity", async () => {
    const user = userEvent.setup();
    vi.mocked(getGroqCapacity).mockResolvedValue({ waiting: true });
    let finish: ((value: FullDocumentationResponse) => void) | undefined;
    vi.mocked(generateFullDocumentation).mockImplementation(
      () => new Promise((resolve) => { finish = resolve; })
    );
    renderGenerator();
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    expect(await screen.findByText(/Provider requests wait for capacity/)).toBeInTheDocument();
    finish?.(response());
    await screen.findByRole("region", { name: "Proposed final Markdown" });
  });

  it("stops capacity polling while the saved preview is being verified", async () => {
    sessionStorage.clear();
    const user = userEvent.setup();
    let finishGeneration: ((value: FullDocumentationResponse) => void) | undefined;
    let finishRecord: ((value: GenerationRecord) => void) | undefined;
    vi.mocked(generateFullDocumentation).mockImplementation(
      () => new Promise((resolve) => { finishGeneration = resolve; })
    );
    vi.mocked(getGeneration).mockImplementation(
      () => new Promise((resolve) => { finishRecord = resolve; })
    );
    vi.mocked(getGroqCapacity).mockImplementation(
      () => new Promise(() => {})
    );
    renderGenerator();
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(getGroqCapacity).toHaveBeenCalledOnce());
    const signal = vi.mocked(getGroqCapacity).mock.calls[0][0];
    expect(signal?.aborted).toBe(false);

    finishGeneration?.(response());
    await screen.findByText("Generation returned. Checking the saved preview before enabling review.");
    await waitFor(() => expect(signal?.aborted).toBe(true));
    expect(getGeneration).toHaveBeenCalledWith(generationId, expect.any(AbortSignal));
    expect(screen.getByRole("button", { name: "Generating preview…" })).toBeDisabled();
    finishRecord?.(record());
    await screen.findByRole("region", { name: "Developer review" });
  });

  it("aborts saved-preview verification on unmount", async () => {
    sessionStorage.clear();
    const user = userEvent.setup();
    vi.mocked(generateFullDocumentation).mockResolvedValue(response());
    vi.mocked(getGeneration).mockImplementation(() => new Promise(() => {}));
    const { unmount } = renderGenerator();
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(getGeneration).toHaveBeenCalledOnce());
    const signal = vi.mocked(getGeneration).mock.calls[0][1];
    expect(signal?.aborted).toBe(false);
    unmount();
    expect(signal?.aborted).toBe(true);
  });

  it("shows the backend's actionable rate-limit message", async () => {
    const user = userEvent.setup();
    sessionStorage.clear();
    const message = "Groq is temporarily rate-limited. Please retry in approximately 35 seconds.";
    vi.mocked(generateFullDocumentation).mockResolvedValue(response({
      generation_id: null,
      approval_status: "unavailable",
      generation_status: "failed",
      generated_markdown: null,
      provider_error: { category: "rate_limit", message },
      errors: [{ stage: "method_generation", file: "src/A.java", message: "Repository operation failed." }],
    }));
    renderGenerator();
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    expect((await screen.findAllByText(message)).length).toBeGreaterThan(0);
    expect(getGeneration).not.toHaveBeenCalled();
  });

  it("does not render a successful preview when generation returns empty content", async () => {
    const user = userEvent.setup();
    vi.mocked(generateFullDocumentation).mockResolvedValue(
      response({
        generated_markdown: null,
        generation_status: "failed",
        generation_id: null,
      })
    );
    renderGenerator();
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));

    expect(
      await screen.findByText(/did not return usable generated Markdown/)
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("region", { name: "Proposed final Markdown" })
    ).not.toBeInTheDocument();
  });

  it("withholds persisted preview content when repository ownership does not match", async () => {
    const user = userEvent.setup();
    vi.mocked(getGeneration).mockResolvedValue(
      record({ repository_identity: "b".repeat(64) })
    );
    renderGenerator();
    await screen.findByText(repositoryPath);
    await user.type(screen.getByLabelText("Generation ID"), generationId);
    await user.click(screen.getByRole("button", { name: "Retrieve preview" }));

    expect(
      await screen.findByText(/different repository identity/)
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("region", { name: "Proposed final Markdown" })
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Developer review" })).not.toBeInTheDocument();
  });

  it("aborts an in-flight generation and clears its preview when the repository changes", async () => {
    const user = userEvent.setup();
    let finishGeneration:
      | ((value: FullDocumentationResponse) => void)
      | undefined;
    vi.mocked(generateFullDocumentation).mockImplementation(
      () =>
        new Promise((resolve) => {
          finishGeneration = resolve;
        })
    );
    renderGenerator(repositoryPath, String.raw`D:\DocGuard\other-repository`);
    await prepareGenerationForm(user);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(generateFullDocumentation).toHaveBeenCalledOnce());
    const signal = vi.mocked(generateFullDocumentation).mock.calls[0][1];

    await user.click(screen.getByRole("button", { name: "Switch repository" }));
    await screen.findAllByText(String.raw`D:\DocGuard\other-repository`);
    finishGeneration?.(response());

    expect(signal?.aborted).toBe(true);
    expect(
      screen.queryByRole("region", { name: "Proposed final Markdown" })
    ).not.toBeInTheDocument();
  });
});
