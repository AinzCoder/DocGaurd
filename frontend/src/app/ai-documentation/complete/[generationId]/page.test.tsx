import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import CompletionPage from "./page";
import { getGeneration } from "@/lib/api";
import { getWindowsRepositoryIdentity } from "@/lib/repositoryIdentity";
import { RepositoryHarness } from "@/test/repositoryHarness";
import type { GenerationRecord } from "@/types/api";

const { useParams } = vi.hoisted(() => ({ useParams: vi.fn() }));
vi.mock("next/navigation", () => ({ useParams }));
vi.mock("@/lib/api", () => ({
  getGeneration: vi.fn(),
  getApiErrorMessage: (error: unknown) => error instanceof Error ? error.message : "Backend error",
}));
vi.mock("@/lib/repositoryIdentity", () => ({ getWindowsRepositoryIdentity: vi.fn() }));

const path = String.raw`D:\DocGuard\fixture`;
const identity = "a".repeat(64);
function record(overrides: Partial<GenerationRecord> = {}): GenerationRecord {
  return {
    generation_id: "generation-123", repository: "fixture", repository_identity: identity,
    documentation_target: "docs/API.md", generated_markdown: "# Approved content",
    generated_classes: [{
      source_file: "A.java", class: "A", identity: "A", description: "A",
      start_line: 1, end_line: 2,
    }],
    generated_methods: [{
      source_file: "A.java", class: "A", signature: "m()", method: "m",
      documentation: "m", start_line: 1, end_line: 2, source_context_complete: true,
    }, {
      source_file: "A.java", class: "A", signature: "n()", method: "n",
      documentation: "n", start_line: 1, end_line: 2, source_context_complete: true,
    }],
    generated_constructors: [{
      source_file: "A.java", class: "A", name: "A", signature: "A()", parameters: [],
      documentation: "A", start_line: 1, end_line: 2, source_context_complete: true,
    }],
    generation_mode: "missing", generation_status: "complete", status: "approved",
    repository_overview: null, ambiguous_documentation_mappings: [],
    created_at: "2026-01-01", source_hashes: {}, target_hash_before: "before",
    generation_plan: {
      selected: { classes: 1, methods: 2, constructors: 1, source_files: 1 },
      deferred: { classes: 0, methods: 0, constructors: 0, source_files: 0 },
      overview: "reused", estimated_symbol_batches: { minimum: 1, maximum: 1 },
      estimated_primary_requests: { minimum: 1, maximum: 1 },
      estimated_input_tokens_conservative: 1, estimated_completion_tokens_maximum: 1, estimate_notes: "",
    },
    audit: {
      event_type: "documentation_generation", generation_id: "generation-123", repository: "fixture",
      repository_identity: identity, documentation_target: "docs/API.md", status: "approved",
      timestamp: "2026-11-07T10:00:00Z", source_hashes: {},
      documentation_hash_before: "before", documentation_hash_after: "after",
      generated_classes: [], generated_methods: [], failure_reason: null,
    },
    ...overrides,
  };
}
function renderPage(repositoryPath = path) {
  return render(<RepositoryHarness repositoryPath={repositoryPath}><CompletionPage /></RepositoryHarness>);
}

beforeEach(() => {
  vi.clearAllMocks();
  useParams.mockReset().mockReturnValue({ generationId: "generation-123" });
  sessionStorage.clear();
  vi.mocked(getGeneration).mockResolvedValue(record());
  vi.mocked(getWindowsRepositoryIdentity).mockResolvedValue(identity);
});

describe("documentation completion", () => {
  it("shows loading instead of success while the route parameters suspend", () => {
    useParams.mockImplementation(() => { throw new Promise(() => {}); });
    renderPage();
    expect(screen.getByRole("status")).toHaveTextContent("Loading persisted generation...");
    expect(screen.queryByText("Documentation updated successfully!")).not.toBeInTheDocument();
    expect(getGeneration).not.toHaveBeenCalled();
  });

  it("loads persisted data and offers workflow actions and approved Markdown", async () => {
    const user = userEvent.setup();
    renderPage();
    expect(await screen.findByRole("heading", { name: "Documentation updated successfully!" })).toBeInTheDocument();
    expect(screen.getByText("fixture")).toBeInTheDocument();
    expect(screen.getByText("docs/API.md")).toBeInTheDocument();
    expect(screen.getByText("2026-11-07T10:00:00Z")).toBeInTheDocument();
    expect(screen.getByText("missing")).toBeInTheDocument();
    for (const [label, count] of [["Generated classes", "1"], ["Generated methods", "2"], ["Generated constructors", "1"]]) {
      expect(within(screen.getByText(label).parentElement!).getByText(count)).toBeInTheDocument();
    }
    expect(screen.getByText("Complete for the selected generation")).toBeInTheDocument();
    expect(screen.getByText(/Repository-wide documentation coverage has not been verified/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "View Generation History" })).toHaveAttribute("href", "/history");
    expect(await screen.findByRole("link", { name: "Analyze Repository Again" })).toHaveAttribute("href", "/analysis");
    expect(screen.getByRole("link", { name: "Generate More Documentation" })).toHaveAttribute("href", "/ai-documentation#generation-configuration");
    expect(screen.getByRole("link", { name: "Return to Dashboard" })).toHaveAttribute("href", "/");
    await user.click(screen.getByRole("button", { name: "View Updated Documentation" }));
    expect(screen.getByText("# Approved content")).toBeInTheDocument();
  });

  it("reports bounded generation as partial even when generation status is complete", async () => {
    const base = record();
    vi.mocked(getGeneration).mockResolvedValue(record({
      generation_plan: { ...base.generation_plan!, deferred: { classes: 2, methods: 3, constructors: 1, source_files: 1 } },
    }));
    renderPage();
    expect(await screen.findByText("Partial generation coverage")).toBeInTheDocument();
    expect(screen.getByText(/additional undocumented symbols may remain/)).toBeInTheDocument();
    expect(screen.getByText(/Deferred symbols: 2 classes, 3 methods, 1 constructors/)).toBeInTheDocument();
  });

  it("identifies a persisted change suggestion and offers a return to suggestions", async () => {
    vi.mocked(getGeneration).mockResolvedValue(record({
      generation_mode: "change", generation_status: "partial", generation_plan: undefined,
    }));
    renderPage();
    expect(await screen.findByText("Change suggestion")).toBeInTheDocument();
    expect(screen.getByText("Partial generation coverage")).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: "Review More Changes" })).toHaveAttribute("href", "/suggestions");
  });

  it("retrieves the record and restores verified repository context after refresh", async () => {
    sessionStorage.setItem("docguard:completion-repository:generation-123", path);
    const first = renderPage("");
    expect(await screen.findByRole("link", { name: "Analyze Repository Again" })).toBeInTheDocument();
    first.unmount();
    renderPage("");
    expect(await screen.findByRole("link", { name: "Generate More Documentation" })).toBeInTheDocument();
    await waitFor(() => expect(getGeneration).toHaveBeenCalledWith("generation-123", expect.any(AbortSignal)));
  });

  it("does not claim success for missing or unapproved records", async () => {
    vi.mocked(getGeneration).mockResolvedValue(record({ status: "pending" }));
    const page = renderPage();
    expect(await screen.findByRole("alert")).toHaveTextContent("does not contain a verified approved");
    expect(screen.queryByText("Documentation updated successfully!")).not.toBeInTheDocument();
    page.unmount();
    vi.mocked(getGeneration).mockRejectedValue(new Error("Generation was not found."));
    renderPage();
    expect(await screen.findByRole("alert")).toHaveTextContent("Generation was not found.");
  });

  it("reports an approved target with unchanged content accurately", async () => {
    const saved = record();
    vi.mocked(getGeneration).mockResolvedValue(record({
      audit: { ...saved.audit!, documentation_hash_after: "before" },
    }));
    renderPage();
    expect(await screen.findByText("Approved; target content was already up to date")).toBeInTheDocument();
  });

  it("does not expose repository actions for a different selected repository", async () => {
    vi.mocked(getWindowsRepositoryIdentity).mockResolvedValue("different");
    renderPage();
    expect(await screen.findByText(/Select the same repository/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Analyze Repository Again" })).not.toBeInTheDocument();
  });
});
