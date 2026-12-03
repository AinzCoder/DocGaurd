import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import SuggestionsPage from "./page";
import { apiClient, approveGeneration, getGeneration, getGroqCapacity, rejectGeneration } from "@/lib/api";
import { getWindowsRepositoryIdentity } from "@/lib/repositoryIdentity";
import { RepositoryHarness } from "@/test/repositoryHarness";
import type { GenerationRecord } from "@/types/api";

vi.mock("@/lib/api", () => ({
  apiClient: { post: vi.fn() },
  approveGeneration: vi.fn(),
  rejectGeneration: vi.fn(),
  getGeneration: vi.fn(),
  getGroqCapacity: vi.fn(),
  getApiErrorMessage: (error: unknown) => error instanceof Error ? error.message : "Backend error",
}));
vi.mock("@/lib/repositoryIdentity", () => ({ getWindowsRepositoryIdentity: vi.fn() }));
const { replace } = vi.hoisted(() => ({ replace: vi.fn() }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace }) }));

const path = String.raw`D:\Synthetic`;
const identity = "a".repeat(64);
const change = {
  type: "method_body_changed", class: "A", method: "run",
  method_signature: "run(int)", source_file: "A.java", start_line: 3,
};
const finding = {
  type: "documentation_drift", change_type: "method_body_changed",
  finding_type: "documentation_review_required", reason: "Review changed implementation.",
  documentation_target: "API.md", evidence: { change },
};
const analysis = {
  repository: "Synthetic", current_commit: "abc", previous_commit: "abc", mode: "working_tree",
  results: [{
    file: "A.java", changes: [change], drift: [finding], documentation_files: ["API.md"],
    change_type: "M", git_change_type: "M", old_file: "A.java", new_file: "A.java",
  }],
};
const pending: GenerationRecord = {
  generation_id: "change-1", repository: "Synthetic", repository_identity: identity,
  documentation_target: "API.md", generated_markdown: "# Full proposed file",
  existing_markdown: "# Existing handwritten text", proposed_correction: "Correction",
  preview_format: "merged_v1", generated_classes: [], generated_methods: [],
  repository_overview: null, ambiguous_documentation_mappings: [],
  generation_status: "partial", generation_mode: "change", status: "pending",
  created_at: "2026-01-01T00:00:00Z", source_hashes: {}, target_hash_before: "before",
};

function renderPage(repositoryPath = path) {
  return render(<RepositoryHarness repositoryPath={repositoryPath}><SuggestionsPage /></RepositoryHarness>);
}

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(getWindowsRepositoryIdentity).mockResolvedValue(identity);
  vi.mocked(getGroqCapacity).mockResolvedValue({ waiting: false });
  vi.mocked(getGeneration).mockResolvedValue(pending);
  vi.mocked(apiClient.post).mockResolvedValueOnce({ data: analysis }).mockResolvedValueOnce({ data: pending });
});

it("analyzes explicitly and displays a protected targeted preview", async () => {
  const user = userEvent.setup();
  renderPage();
  expect(apiClient.post).not.toHaveBeenCalled();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  expect(await screen.findByText("Review changed implementation.")).toBeInTheDocument();
  expect(screen.getByText(/semantic drift is not established/i)).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Generate targeted suggestion" }));
  expect(await screen.findByText("# Existing handwritten text")).toBeInTheDocument();
  expect(screen.getByText("# Full proposed file")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Analyze Git changes" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "Generate targeted suggestion" })).toBeDisabled();
  expect(apiClient.post).toHaveBeenLastCalledWith(
    "/documentation/generate/change",
    expect.objectContaining({ repository_path: path, file: "A.java", change }),
    expect.objectContaining({ timeout: 900_000 }),
  );
});

it.each(["approve", "reject"] as const)("uses protected %s and navigates appropriately", async (decision) => {
  const user = userEvent.setup();
  const status = decision === "approve" ? "approved" as const : "rejected" as const;
  const audit = {
    event_type: "documentation_generation", generation_id: pending.generation_id,
    repository: pending.repository, repository_identity: identity,
    documentation_target: "API.md", status, timestamp: "2026-01-01T00:00:00Z",
    source_hashes: {}, documentation_hash_before: "before",
    documentation_hash_after: decision === "approve" ? "after" : "before",
    generated_classes: [], generated_methods: [], failure_reason: null,
  };
  vi.mocked(getGeneration).mockResolvedValueOnce(pending).mockResolvedValueOnce({ ...pending, status, audit });
  const result = { generation_id: pending.generation_id, status, documentation_target: "API.md", audit };
  vi.mocked(approveGeneration).mockResolvedValue(result);
  vi.mocked(rejectGeneration).mockResolvedValue(result);
  renderPage();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  await user.click(await screen.findByRole("button", { name: "Generate targeted suggestion" }));
  await user.click(await screen.findByRole("button", { name: decision === "approve" ? "Approve update" : "Reject preview" }));
  await user.click(await screen.findByRole("button", { name: decision === "approve" ? "Confirm approval" : "Confirm rejection" }));
  if (decision === "approve") {
    await waitFor(() => expect(replace).toHaveBeenCalledWith("/ai-documentation/complete/change-1"));
  } else {
    expect(await screen.findByText("Preview rejected. No documentation file was modified.")).toBeInTheDocument();
    expect(screen.queryByText("# Full proposed file")).not.toBeInTheDocument();
  }
});

it("shows no changes without invoking generation", async () => {
  const user = userEvent.setup();
  vi.mocked(apiClient.post).mockReset().mockResolvedValueOnce({ data: { ...analysis, results: [] } });
  renderPage();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  expect(await screen.findByText("No Java changes were returned.")).toBeInTheDocument();
  expect(apiClient.post).toHaveBeenCalledTimes(1);
});

it("distinguishes no actionable drift from incomplete analysis", async () => {
  const user = userEvent.setup();
  vi.mocked(apiClient.post).mockReset()
    .mockResolvedValueOnce({ data: { ...analysis, results: [{ ...analysis.results[0], drift: [] }] } })
    .mockResolvedValueOnce({ data: { ...analysis, results: [{
      ...analysis.results[0], drift: [], errors: [{ stage: "parsing", message: "Analysis failed." }],
    }] } });
  renderPage();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  expect(await screen.findByText("No actionable documentation drift was found.")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Analysis failed.");
  expect(screen.queryByText("No actionable documentation drift was found.")).not.toBeInTheDocument();
});

it("surfaces provider errors and prevents duplicate generation requests", async () => {
  const user = userEvent.setup();
  let reject!: (reason: Error) => void;
  vi.mocked(apiClient.post).mockReset()
    .mockResolvedValueOnce({ data: analysis })
    .mockImplementationOnce(() => new Promise((_, fail) => { reject = fail; }));
  renderPage();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  const button = await screen.findByRole("button", { name: "Generate targeted suggestion" });
  await user.click(button);
  expect(button).toBeDisabled();
  expect(apiClient.post).toHaveBeenCalledTimes(2);
  reject(new Error("Groq rate limit"));
  expect(await screen.findByRole("alert")).toHaveTextContent("Groq rate limit");
});

it("reports provider capacity waiting while generating", async () => {
  const user = userEvent.setup();
  vi.mocked(getGroqCapacity).mockResolvedValue({ waiting: true });
  vi.mocked(apiClient.post).mockReset()
    .mockResolvedValueOnce({ data: analysis })
    .mockImplementationOnce(() => new Promise(() => {}));
  renderPage();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  await user.click(await screen.findByRole("button", { name: "Generate targeted suggestion" }));
  expect(await screen.findByText("Waiting for Groq capacity...")).toBeInTheDocument();
});

it("disables ambiguous mappings", async () => {
  const user = userEvent.setup();
  vi.mocked(apiClient.post).mockReset().mockResolvedValueOnce({ data: {
    ...analysis, results: [{ ...analysis.results[0], drift: [{ ...finding, finding_type: "ambiguous_documentation_mapping" }] }],
  } });
  renderPage();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  expect(await screen.findByRole("button", { name: "Generate targeted suggestion" })).toBeDisabled();
});

it("displays actual parameter type changes", async () => {
  const user = userEvent.setup();
  const changed = { ...change, type: "parameter_type_changed", old_type: "int", new_type: "long" };
  vi.mocked(apiClient.post).mockReset().mockResolvedValueOnce({ data: {
    ...analysis, results: [{ ...analysis.results[0], changes: [changed], drift: [{ ...finding, evidence: { change: changed } }] }],
  } });
  renderPage();
  await user.click(screen.getByRole("button", { name: "Analyze Git changes" }));
  expect(await screen.findByText("Previous type:")).toBeInTheDocument();
  expect(screen.getByText("int")).toBeInTheDocument();
  expect(screen.getByText("long")).toBeInTheDocument();
});
