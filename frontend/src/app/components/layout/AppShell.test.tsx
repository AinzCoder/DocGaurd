import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import AppShell from "./AppShell";
import { RepositoryHarness } from "@/test/repositoryHarness";

const { usePathname } = vi.hoisted(() => ({ usePathname: vi.fn() }));
vi.mock("next/navigation", () => ({ usePathname }));

beforeEach(() => {
  usePathname.mockReset().mockReturnValue("/drift");
});

describe("workspace navigation", () => {
  it("groups workflows and shows the selected repository", async () => {
    const user = userEvent.setup();
    render(
      <RepositoryHarness repositoryPath={String.raw`D:\Repo`}>
        <AppShell><p>Content</p></AppShell>
      </RepositoryHarness>
    );
    expect(await screen.findByText(String.raw`D:\Repo`, { exact: false })).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Documentation workflow" })).toBeInTheDocument();
    const links = screen.getByRole("navigation", { name: "Analysis sections" });
    expect(links).toHaveTextContent("Coverage & Git drift");
    expect(links).toHaveTextContent("Search index");
    await user.click(screen.getByRole("button", { name: "Open navigation" }));
    expect(screen.getByRole("button", { name: "Close navigation menu" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close navigation menu" }));
    expect(screen.queryByRole("button", { name: "Close navigation menu" })).not.toBeInTheDocument();
  });

  it("keeps desktop and mobile links and repository context visible while pathname suspends", async () => {
    usePathname.mockImplementation(() => { throw new Promise(() => {}); });
    const user = userEvent.setup();
    render(
      <RepositoryHarness repositoryPath={String.raw`D:\Repo`}>
        <AppShell><p>Content</p></AppShell>
      </RepositoryHarness>
    );
    expect(await screen.findByText(String.raw`D:\Repo`, { exact: false })).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Primary navigation" })).toHaveTextContent("AI Documentation");
    expect(screen.getByRole("navigation", { name: "Documentation workflow" })).toHaveTextContent("Analyze");
    await user.click(screen.getByRole("button", { name: "Open navigation" }));
    expect(screen.getAllByRole("navigation", { name: "Primary navigation" })).toHaveLength(2);
    const mobileLink = screen.getAllByRole("link", { name: "AI Documentation" })[1];
    mobileLink.addEventListener("click", (event) => event.preventDefault(), { once: true });
    await user.click(mobileLink);
    expect(screen.queryByRole("button", { name: "Close navigation menu" })).not.toBeInTheDocument();
  });
});
