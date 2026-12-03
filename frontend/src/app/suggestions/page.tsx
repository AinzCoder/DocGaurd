"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import GenerationReviewPanel from "../components/documentation/GenerationReviewPanel";
import GitChangeList from "../components/repository/GitChangeList";
import { useRepositoryAnalysis } from "../components/repository/RepositoryAnalysisContext";
import { apiClient, getApiErrorMessage, getGroqCapacity } from "@/lib/api";
import { isHosted } from "@/lib/deployment";
import { getWindowsRepositoryIdentity } from "@/lib/repositoryIdentity";
import type { AnalyzeResponse, CodeChange, DriftFinding, GenerationRecord } from "@/types/api";

type Candidate = { file: string; finding: DriftFinding; change: CodeChange };

function candidatesFor(result: AnalyzeResponse): Candidate[] {
  return result.results.flatMap((file) => file.drift.flatMap((finding) => {
    const change = finding.evidence?.change;
    if (!change || typeof change !== "object" || Array.isArray(change)) return [];
    return [{ file: file.file, finding, change: change as CodeChange }];
  }));
}

export default function SuggestionsPage() {
  const { repositoryPath } = useRepositoryAnalysis();
  const router = useRouter();
  const [mode, setMode] = useState<"working_tree" | "commits">("working_tree");
  const [baseCommit, setBaseCommit] = useState("");
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [record, setRecord] = useState<GenerationRecord | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [capacityError, setCapacityError] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const request = useRef<AbortController | null>(null);
  const busy = useRef(false);

  useEffect(() => {
    return () => { request.current?.abort(); };
  }, []);

  useEffect(() => {
    request.current?.abort();
    busy.current = false;
    const timer = window.setTimeout(() => {
      setAnalysis(null);
      setRecord(null);
      setError("");
      setNotice("");
      setGenerating(false);
      setAnalyzing(false);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [repositoryPath]);

  useEffect(() => {
    if (!generating) return;
    const controller = new AbortController();
    const poll = async () => {
      try {
        const capacity = await getGroqCapacity(controller.signal);
        if (!controller.signal.aborted) {
          setWaiting(capacity.waiting);
          setCapacityError("");
        }
      } catch (reason: unknown) {
        if (!controller.signal.aborted) {
          setWaiting(false);
          setCapacityError(`Capacity status unavailable: ${getApiErrorMessage(reason)}`);
        }
      }
    };
    void poll();
    const timer = window.setInterval(() => { void poll(); }, 2000);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [generating]);

  const repository = isHosted
    ? { repository_id: repositoryPath }
    : { repository_path: repositoryPath };

  async function analyze() {
    if (!repositoryPath || busy.current) return;
    busy.current = true;
    const controller = new AbortController();
    request.current = controller;
    setAnalyzing(true);
    setError("");
    setNotice("");
    setAnalysis(null);
    setRecord(null);
    try {
      const { data } = await apiClient.post<AnalyzeResponse>("/analyze", {
        ...repository, mode, base_commit: mode === "commits" && baseCommit.trim() ? baseCommit.trim() : null,
      }, { timeout: 120_000, signal: controller.signal });
      if (!controller.signal.aborted) setAnalysis(data);
    } catch (reason: unknown) {
      if (!controller.signal.aborted) setError(getApiErrorMessage(reason));
    } finally {
      if (request.current === controller) {
        busy.current = false;
        setAnalyzing(false);
      }
    }
  }

  async function generate(candidate: Candidate) {
    if (!repositoryPath || busy.current) return;
    busy.current = true;
    const controller = new AbortController();
    request.current = controller;
    setGenerating(true);
    setWaiting(false);
    setCapacityError("");
    setError("");
    setNotice("");
    setRecord(null);
    try {
      const { data } = await apiClient.post<GenerationRecord>("/documentation/generate/change", {
        ...repository, mode, base_commit: mode === "commits" && baseCommit.trim() ? baseCommit.trim() : null,
        file: candidate.file, change: candidate.change,
      }, { timeout: 900_000, signal: controller.signal });
      const identity = await getWindowsRepositoryIdentity(repositoryPath);
      if (controller.signal.aborted) return;
      if (!identity || data.repository_identity !== identity || data.status !== "pending" ||
          data.preview_format !== "merged_v1" || data.generation_mode !== "change" ||
          !data.generation_id || !data.documentation_target || !data.generated_markdown ||
          typeof data.existing_markdown !== "string" || !data.proposed_correction) {
        throw new Error("The backend returned an incomplete or mismatched change preview.");
      }
      setRecord(data);
    } catch (reason: unknown) {
      if (!controller.signal.aborted) {
        setError(reason instanceof Error && !("isAxiosError" in reason)
          ? reason.message : getApiErrorMessage(reason));
      }
    } finally {
      if (request.current === controller) {
        busy.current = false;
        setGenerating(false);
        setWaiting(false);
      }
    }
  }

  if (!repositoryPath) return (
    <section className="mx-auto max-w-5xl rounded-xl border border-slate-200 bg-white p-6">
      <h1 className="text-2xl font-semibold">Change Suggestions</h1>
      <p className="mt-3 text-sm text-slate-600">Select a repository to review Git changes.</p>
      <Link href="/repository" className="mt-3 inline-block font-semibold text-cyan-800 underline">Select repository</Link>
    </section>
  );

  const candidates = analysis ? candidatesFor(analysis) : [];
  const analysisErrors = analysis?.results.flatMap((item) => item.errors ?? []) ?? [];
  const reviewPending = record?.status === "pending" || record?.status === "processing";
  return (
    <main className="mx-auto max-w-5xl space-y-6">
      <header>
        <h1 className="text-3xl font-semibold tracking-tight">Change Suggestions</h1>
        <p className="mt-2 text-sm text-slate-600">Review detected Git changes and generate a targeted documentation correction.</p>
        <p className="mt-2 break-all text-sm text-slate-600">Repository: {repositoryPath}</p>
        <p className="mt-2 text-sm text-amber-800">Selected source and documentation context are sent to Groq only when you request generation.</p>
      </header>
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <label className="block text-sm font-medium">Git comparison
          <select value={mode} onChange={(event) => {
            setMode(event.target.value as "working_tree" | "commits");
            setAnalysis(null); setRecord(null);
          }} disabled={analyzing || generating || reviewPending} className="mt-2 block w-full rounded-lg border border-slate-300 p-2">
            <option value="working_tree">Working tree changes</option>
            <option value="commits">Commit comparison</option>
          </select>
        </label>
        {mode === "commits" && <label className="mt-3 block text-sm font-medium">Base commit (optional)
          <input value={baseCommit} onChange={(event) => { setBaseCommit(event.target.value); setAnalysis(null); setRecord(null); }} disabled={analyzing || generating || reviewPending} className="mt-2 block w-full rounded-lg border border-slate-300 p-2" />
        </label>}
        <button type="button" onClick={analyze} disabled={analyzing || generating || reviewPending} className="mt-4 min-h-11 rounded-lg bg-cyan-800 px-4 font-semibold text-white disabled:opacity-50">
          {analyzing ? "Analyzing changes..." : "Analyze Git changes"}
        </button>
      </section>
      {error && <p role="alert" className="rounded-lg bg-rose-50 p-4 text-sm text-rose-900">{error}</p>}
      {notice && <p role="status" className="rounded-lg bg-emerald-50 p-4 text-sm text-emerald-900">{notice}</p>}
      {analyzing && <p role="status">Analyzing repository changes...</p>}
      {analysis && <>
        <GitChangeList results={analysis.results} />
        {analysisErrors.length > 0 && <div role="alert" className="rounded-lg bg-rose-50 p-4 text-sm text-rose-900">
          Analysis was incomplete:
          <ul>{analysisErrors.map((item, index) => <li key={`${item.stage}-${index}`}>{item.message}</li>)}</ul>
        </div>}
        {analysis.results.length > 0 && candidates.length === 0 && analysisErrors.length === 0 && (
          <p className="rounded-xl border border-slate-200 bg-white p-5">No actionable documentation drift was found.</p>
        )}
        {candidates.length > 0 && <section aria-label="Actionable documentation changes" className="space-y-3">
          <h2 className="text-lg font-semibold">Documentation review candidates</h2>
          {candidates.map((candidate, index) => (
            <article key={`${candidate.file}-${index}`} className="rounded-xl border border-slate-200 bg-white p-5">
              <p className="font-semibold">{candidate.change.type}</p>
              <p className="mt-1 break-all text-sm">Source: {candidate.change.source_file ?? candidate.file}</p>
              <p className="mt-1 text-sm">Class: {candidate.change.class ?? "Unavailable"}{candidate.change.method_signature ? ` · ${candidate.change.method_signature}` : candidate.change.method ? ` · ${candidate.change.method}` : ""}</p>
              {(candidate.change.start_line || candidate.change.old_start_line) && <p className="mt-1 text-sm">Source line: {candidate.change.start_line ?? candidate.change.old_start_line}</p>}
              <p className="mt-1 text-sm">Documentation target: {candidate.finding.documentation_target ?? "Requires mapping review"}</p>
              <p className="mt-1 text-sm text-slate-600">{candidate.finding.reason}</p>
              {candidate.change.type === "method_body_changed" && <p className="mt-1 text-sm text-amber-800">Implementation changes are review candidates; semantic drift is not established automatically.</p>}
              <button type="button" onClick={() => generate(candidate)} disabled={analyzing || generating || reviewPending || candidate.finding.finding_type === "ambiguous_documentation_mapping"} className="mt-3 min-h-11 rounded-lg border border-cyan-700 px-4 text-sm font-semibold text-cyan-800 disabled:opacity-50">
                Generate targeted suggestion
              </button>
            </article>
          ))}
        </section>}
      </>}
      {generating && <p role="status">{waiting ? "Waiting for Groq capacity..." : "Generating targeted suggestion..."}</p>}
      {generating && capacityError && <p role="alert" className="text-sm text-amber-800">{capacityError}</p>}
      {record && <>
        <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5">
          <h2 className="text-xl font-semibold">Review the complete proposed file</h2>
          <p className="text-sm text-amber-800">Handwritten documentation is preserved and may need manual review. Removed symbols are marked rather than silently deleted.</p>
          <p className="break-all text-sm">Target: {record.documentation_target}</p>
          <details><summary className="cursor-pointer font-semibold">Existing documentation</summary><pre className="mt-3 max-h-80 overflow-auto whitespace-pre-wrap break-words bg-slate-50 p-4 text-sm">{record.existing_markdown || "(New file)"}</pre></details>
          <details open><summary className="cursor-pointer font-semibold">Proposed correction</summary><pre className="mt-3 whitespace-pre-wrap break-words bg-slate-50 p-4 text-sm">{record.proposed_correction}</pre></details>
          <details open><summary className="cursor-pointer font-semibold">Complete proposed Markdown</summary><pre className="mt-3 max-h-96 overflow-auto whitespace-pre-wrap break-words bg-slate-50 p-4 text-sm">{record.generated_markdown}</pre></details>
        </section>
        <GenerationReviewPanel
          key={record.generation_id}
          initialRecord={record}
          repositoryPath={repositoryPath}
          generatedMarkdown={record.generated_markdown}
          verifyRepositoryIdentity={getWindowsRepositoryIdentity}
          onRecordUpdated={setRecord}
          onApproved={(approved) => {
            try { sessionStorage.setItem(`docguard:completion-repository:${approved.generation_id}`, repositoryPath); }
            catch { setNotice("Repository context could not be saved for refresh."); }
            router.replace(`/ai-documentation/complete/${encodeURIComponent(approved.generation_id)}`);
          }}
          onRejected={() => {
            setRecord(null);
            setNotice("Preview rejected. No documentation file was modified.");
          }}
        />
      </>}
    </main>
  );
}
