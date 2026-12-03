"use client";

import { CheckCircle2 } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { useRepositoryAnalysis } from "../../../components/repository/RepositoryAnalysisContext";
import { getApiErrorMessage, getGeneration } from "@/lib/api";
import { confirmsFileUpdate } from "@/lib/generationApproval";
import { getWindowsRepositoryIdentity } from "@/lib/repositoryIdentity";
import type { GenerationRecord } from "@/types/api";

export default function DocumentationCompletionPage() {
  return (
    <Suspense fallback={<CompletionLoading />}>
      <CompletionRoute />
    </Suspense>
  );
}

function CompletionRoute() {
  const { generationId } = useParams<{ generationId: string }>();
  return <CompletionContent key={generationId} generationId={generationId} />;
}

function CompletionLoading() {
  return <p role="status" className="p-5 text-sm text-slate-600">Loading persisted generation...</p>;
}

function CompletionContent({ generationId }: { generationId: string }) {
  const { repositoryPath, setRepositoryPath } = useRepositoryAnalysis();
  const [record, setRecord] = useState<GenerationRecord | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [showMarkdown, setShowMarkdown] = useState(false);
  const [contextReady, setContextReady] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        if (typeof generationId !== "string" || !generationId.trim()) {
          throw new Error("A generation ID is required.");
        }
        const result = await getGeneration(generationId, controller.signal);
        if (!result || result.generation_id !== generationId ||
            result.status !== "approved" ||
            !["complete", "partial"].includes(result.generation_status) ||
            typeof result.repository !== "string" || !result.repository ||
            typeof result.repository_identity !== "string" || !result.repository_identity ||
            typeof result.documentation_target !== "string" || !result.documentation_target ||
            typeof result.generated_markdown !== "string" || !result.generated_markdown.trim() ||
            !Array.isArray(result.generated_classes) || !Array.isArray(result.generated_methods) ||
            !confirmsFileUpdate(result.audit, generationId, result.documentation_target)) {
          throw new Error("This generation does not contain a verified approved documentation update.");
        }
        let savedPath = "";
        try {
          savedPath = sessionStorage.getItem(`docguard:completion-repository:${generationId}`) ?? "";
        } catch {
          // The record can still be displayed; repository-specific actions need a selection.
        }
        const candidate = repositoryPath || savedPath;
        const identity = candidate ? await getWindowsRepositoryIdentity(candidate) : null;
        if (controller.signal.aborted) return;
        if (identity === result.repository_identity) {
          if (!repositoryPath) setRepositoryPath(candidate);
          setContextReady(true);
        } else {
          setContextReady(false);
        }
        setRecord(result);
      } catch (reason: unknown) {
        if (!controller.signal.aborted) {
          setError(reason instanceof Error && !("isAxiosError" in reason)
            ? reason.message : getApiErrorMessage(reason));
        }
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    void load();
    return () => controller.abort();
  }, [generationId, repositoryPath, setRepositoryPath]);

  if (loading) return <CompletionLoading />;
  if (error || !record) return (
    <section className="mx-auto max-w-4xl rounded-2xl border border-rose-200 bg-rose-50 p-6">
      <h1 className="text-xl font-semibold text-rose-950">Completion unavailable</h1>
      <p role="alert" className="mt-2 text-sm text-rose-900">{error || "No verified generation was found."}</p>
      <Link href="/ai-documentation" className="mt-4 inline-block underline">Return to generation</Link>
    </section>
  );

  const reportedDeferred = record.generation_plan?.deferred;
  const deferred = reportedDeferred &&
    [reportedDeferred.classes, reportedDeferred.methods, reportedDeferred.constructors, reportedDeferred.source_files]
      .every((count) => Number.isSafeInteger(count) && count >= 0)
    ? reportedDeferred : null;
  const hasDeferred = deferred && [deferred.classes, deferred.methods, deferred.constructors, deferred.source_files]
    .some((count) => typeof count === "number" && count > 0);
  const partial = record.generation_status === "partial" || Boolean(hasDeferred);
  const coverage = partial
    ? "Partial generation coverage"
    : deferred ? "Complete for the selected generation" : "Coverage not reported";
  const audit = record.audit;
  const details = [
    ["Repository", record.repository],
    ["Updated documentation file", record.documentation_target],
    ["Generation ID", record.generation_id],
    ["Approval status", record.status],
    ["File update status", audit?.documentation_hash_before === audit?.documentation_hash_after
      ? "Approved; target content was already up to date" : "Updated"],
    ["Approval timestamp", audit?.timestamp || "Not available"],
    ["Generated classes", String(record.generated_classes.length)],
    ["Generated methods", String(record.generated_methods.length)],
    ["Generated constructors", Array.isArray(record.generated_constructors) ? String(record.generated_constructors.length) : "Not available"],
    ["Generation mode", record.generation_mode === "change" ? "Change suggestion" : record.generation_mode ?? "Not available"],
    ["Documentation coverage", coverage],
  ];

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <nav aria-label="Completion workflow" className="text-sm font-medium text-slate-600">
        Analyze → Generate → Review → <span aria-current="step" className="text-cyan-800">Complete</span>
      </nav>
      <section className="rounded-2xl border border-emerald-200 bg-white p-5 shadow-sm sm:p-7">
        <CheckCircle2 aria-hidden="true" size={32} className="text-emerald-700" />
        <h1 className="mt-3 text-2xl font-semibold text-slate-950">Documentation updated successfully!</h1>
        <p className="mt-2 text-sm leading-6 text-slate-600">The backend approved the persisted documentation update.</p>
        <dl className="mt-5 grid gap-3 sm:grid-cols-2">
          {details.map(([label, value]) => (
            <div key={label} className="rounded-lg bg-slate-50 p-3">
              <dt className="text-xs font-medium text-slate-500">{label}</dt>
              <dd className="mt-1 break-words text-sm text-slate-900">{value}</dd>
            </div>
          ))}
        </dl>
        {partial ? (
          <p className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-950">
            The selected documentation update succeeded, but additional undocumented symbols may remain.
          </p>
        ) : (
          <p className="mt-4 text-sm text-slate-600">Repository-wide documentation coverage has not been verified by this update.</p>
        )}
        {deferred && (
          <p className="mt-3 text-sm text-slate-700">
            Deferred symbols: {deferred.classes} classes, {deferred.methods} methods, {deferred.constructors} constructors; {deferred.source_files} source files.
          </p>
        )}
      </section>
      {!contextReady && (
        <p role="alert" className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-950">
          Select the same repository to use analysis and generation actions. <Link href="/repository" className="underline">Select repository</Link>
        </p>
      )}
      <div className="flex flex-wrap gap-3">
        <button type="button" onClick={() => setShowMarkdown(!showMarkdown)} className="min-h-11 rounded-lg bg-cyan-800 px-4 text-sm font-semibold text-white">
          {showMarkdown ? "Hide Updated Documentation" : "View Updated Documentation"}
        </button>
        <Link href="/history" className="min-h-11 rounded-lg border border-slate-300 px-4 py-3 text-sm font-medium">View Generation History</Link>
        {record.generation_mode === "change" && contextReady && (
          <Link href="/suggestions" className="min-h-11 rounded-lg border border-slate-300 px-4 py-3 text-sm font-medium">Review More Changes</Link>
        )}
        {contextReady && <>
          <Link href="/analysis" className="min-h-11 rounded-lg border border-slate-300 px-4 py-3 text-sm font-medium">Analyze Repository Again</Link>
          <Link href="/ai-documentation#generation-configuration" onClick={() => {
            try {
              sessionStorage.setItem(`docguard:configure-target:${record.repository_identity}`, record.documentation_target);
              sessionStorage.removeItem(`docguard:last-generation:${record.repository_identity}`);
            } catch {
              setError("Could not preserve the target in browser storage.");
            }
          }} className="min-h-11 rounded-lg border border-slate-300 px-4 py-3 text-sm font-medium">Generate More Documentation</Link>
        </>}
        <Link href="/" className="min-h-11 rounded-lg border border-slate-300 px-4 py-3 text-sm font-medium">Return to Dashboard</Link>
      </div>
      {showMarkdown && (
        <section aria-labelledby="approved-markdown" className="rounded-2xl border border-slate-200 bg-white p-5">
          <h2 id="approved-markdown" className="text-lg font-semibold">Approved Markdown</h2>
          <p className="mt-1 text-sm text-slate-600">Persisted approved content; the file may have changed since approval.</p>
          <pre className="mt-4 max-h-[42rem] overflow-auto whitespace-pre-wrap break-words rounded-xl bg-slate-50 p-4 text-sm">{record.generated_markdown}</pre>
        </section>
      )}
    </div>
  );
}
