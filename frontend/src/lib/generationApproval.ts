import type { GenerationAudit } from "@/types/api";

export function confirmsFileUpdate(
  audit: GenerationAudit | undefined,
  generationId: string,
  target: string
): boolean {
  return Boolean(
    audit &&
      audit.status === "approved" &&
      audit.generation_id === generationId &&
      audit.documentation_target === target &&
      typeof audit.documentation_hash_before === "string" &&
      audit.documentation_hash_before.length > 0 &&
      typeof audit.documentation_hash_after === "string" &&
      audit.documentation_hash_after.length > 0 &&
      audit.documentation_hash_after !== "__missing__" &&
      audit.documentation_hash_after !== "unavailable"
  );
}
