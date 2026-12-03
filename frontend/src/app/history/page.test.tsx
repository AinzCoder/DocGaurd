import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import HistoryPage from "./page";
import { apiClient } from "@/lib/api";

vi.mock("@/lib/api", () => ({
  apiClient: { get: vi.fn() },
  getApiErrorMessage: () => "Could not load history.",
}));

describe("decision history", () => {
  beforeEach(() => {
    vi.mocked(apiClient.get).mockResolvedValue({ data: { history: [
      { decision: "approved", repository_path: "D:\\Legacy", documentation_file: "API.md", class_name: "A", method_name: "run" },
      { event_type: "documentation_generation", status: "approved", repository: "New repo", documentation_target: "docs/API.md", generation_id: "abc123" },
    ] } });
  });
  it("renders legacy and generation audit records", async () => {
    render(<HistoryPage />);
    expect(await screen.findByText("New repo")).toBeInTheDocument();
    expect(screen.getByText("Generation ID: abc123")).toBeInTheDocument();
    expect(screen.getByText("A.run")).toBeInTheDocument();
    expect(screen.getByText("Generation records and decisions across all repositories.")).toBeInTheDocument();
  });

  it("preserves backend order and handles invalid legacy dates", async () => {
    vi.mocked(apiClient.get).mockResolvedValue({ data: { history: [
      { status: "pending", generation_id: "new", repository: "Newest", created_at: "2026-01-04T10:00:00Z" },
      { status: "failed", generation_id: "old", repository: "Older", created_at: "2026-01-03T10:00:00Z" },
      { decision: "rejected", repository_path: "Legacy", timestamp: "invalid" },
      { decision: "approved", repository_path: "Malformed", timestamp: 123 },
    ] } });
    render(<HistoryPage />);
    const list = await screen.findByRole("region", { name: "Generation and decision history" });
    const articles = within(list).getAllByRole("article");
    expect(articles.map((article) => article.textContent)).toEqual([
      expect.stringContaining("Newest"),
      expect.stringContaining("Older"),
      expect.stringContaining("Legacy"),
      expect.stringContaining("Malformed"),
    ]);
    expect(within(articles[2]).getByText("Time unavailable")).toBeInTheDocument();
    expect(within(articles[3]).getByText("Time unavailable")).toBeInTheDocument();
  });

  it("shows a newly created pending record first after refresh", async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.get)
      .mockResolvedValueOnce({ data: { history: [{ status: "approved", generation_id: "old", repository: "Old" }] } })
      .mockResolvedValueOnce({ data: { history: [
        { status: "pending", generation_id: "new", repository: "New" },
        { status: "approved", generation_id: "old", repository: "Old" },
      ] } });
    render(<HistoryPage />);
    expect(await screen.findByText("Old")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Refresh" }));
    const list = await screen.findByRole("region", { name: "Generation and decision history" });
    expect(within(list).getAllByRole("article")[0]).toHaveTextContent("New");
  });
});
