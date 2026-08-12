/**
 * Usage extraction utilities for converting AI SDK usage to Mastra UsageStats
 */

import type { InputTokenDetails, OutputTokenDetails, UsageStats } from '@mastra/core/observability';
import type { LanguageModelUsage, ProviderMetadata } from '@mastra/core/stream';

/**
 * Provider-specific metadata shapes for type-safe access.
 * These match the actual shapes from AI SDK providers.
 */
interface AnthropicMetadata {
  cacheReadInputTokens?: number;
  cacheCreationInputTokens?: number;
  /**
   * TTL breakdown of cache-creation tokens. Anthropic returns this as a
   * `cache_creation` object; the AI SDK may surface it either camelCased on
   * `anthropic.cacheCreation` or as the raw response under `anthropic.usage`.
   * Both shapes are handled by {@link extractAnthropicCacheWriteSplit}.
   */
  cacheCreation?: {
    ephemeral5mInputTokens?: number;
    ephemeral1hInputTokens?: number;
  };
  usage?: {
    cache_creation?: {
      ephemeral_5m_input_tokens?: number;
      ephemeral_1h_input_tokens?: number;
    };
  };
}

/** A resolved TTL breakdown of cache-write tokens. */
interface CacheWriteSplit {
  cacheWrite5m?: number;
  cacheWrite1h?: number;
}

/**
 * Extract the 5-minute / 1-hour cache-write breakdown from Anthropic metadata.
 *
 * Anthropic splits cache-creation tokens by TTL (5m billed at ~1.25x input, 1h
 * at ~2x input). The AI SDK may expose this either camelCased on
 * `anthropic.cacheCreation` or as the raw API `cache_creation` object nested
 * under `anthropic.usage`. Returns `undefined` when no breakdown is present.
 */
function extractAnthropicCacheWriteSplit(anthropic: AnthropicMetadata): CacheWriteSplit | undefined {
  const camel = anthropic.cacheCreation;
  if (isDefined(camel?.ephemeral5mInputTokens) || isDefined(camel?.ephemeral1hInputTokens)) {
    return {
      cacheWrite5m: camel?.ephemeral5mInputTokens,
      cacheWrite1h: camel?.ephemeral1hInputTokens,
    };
  }

  const raw = anthropic.usage?.cache_creation;
  if (isDefined(raw?.ephemeral_5m_input_tokens) || isDefined(raw?.ephemeral_1h_input_tokens)) {
    return {
      cacheWrite5m: raw?.ephemeral_5m_input_tokens,
      cacheWrite1h: raw?.ephemeral_1h_input_tokens,
    };
  }

  return undefined;
}

interface GoogleUsageMetadata {
  cachedContentTokenCount?: number;
  thoughtsTokenCount?: number;
}

interface GoogleMetadata {
  usageMetadata?: GoogleUsageMetadata;
}

interface V3InputUsage {
  total?: number;
  noCache?: number;
  cacheRead?: number;
  cacheWrite?: number;
}

interface V3RawUsage {
  inputTokens?: V3InputUsage;
}

function isV3RawUsage(raw: unknown): raw is V3RawUsage {
  return typeof raw === 'object' && raw !== null && 'inputTokens' in raw;
}

/**
 * AI SDK aggregated input token details.
 * Available on totalUsage in multi-step runs - properly summed across all steps.
 */
interface AISdkInputTokenDetails {
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
}

/**
 * Null-safe check: returns true if value is a number (including 0).
 */
function isDefined(value: unknown): value is number {
  return value != null;
}

/**
 * Extracts and normalizes token usage from AI SDK response, including
 * provider-specific cache tokens from providerMetadata.
 *
 * Cache token extraction priority (highest to lowest):
 * 1. AI SDK aggregated inputTokenDetails (properly summed across all steps in multi-step runs)
 * 2. Mastra-aggregated top-level usage fields (usage.cachedInputTokens, usage.cacheCreationInputTokens) -
 *    summed across steps by RunOutput, so they are correct for multi-step runs.
 * 3. Provider-specific providerMetadata (accurate for single-step, LAST STEP ONLY in multi-step).
 *
 * Handles:
 * - OpenAI: cachedInputTokens in usage object
 * - Anthropic: cacheCreationInputTokens, cacheReadInputTokens in providerMetadata.anthropic
 * - Google/Gemini: cachedContentTokenCount, thoughtsTokenCount in providerMetadata.google.usageMetadata
 * - OpenRouter: Uses OpenAI-compatible structure (cache tokens in usage)
 *
 * @param usage - The LanguageModelV2Usage from AI SDK response
 * @param providerMetadata - Optional provider-specific metadata
 * @returns UsageStats with inputDetails and outputDetails
 */
export function extractUsageMetrics(usage?: LanguageModelUsage, providerMetadata?: ProviderMetadata): UsageStats {
  if (!usage) {
    return {};
  }

  const inputDetails: InputTokenDetails = {};
  const outputDetails: OutputTokenDetails = {};

  let inputTokens = usage.inputTokens;
  const outputTokens = usage.outputTokens;

  // ===== AI SDK aggregated format (inputTokenDetails) =====
  // In multi-step runs, providerMetadata only reflects the LAST step.
  // AI SDK's inputTokenDetails is properly aggregated across all steps,
  // so we prefer it as the primary source for cache tokens.
  const aiSdkDetails = (usage as { inputTokenDetails?: AISdkInputTokenDetails }).inputTokenDetails;

  if (isDefined(aiSdkDetails?.cacheReadTokens)) {
    inputDetails.cacheRead = aiSdkDetails.cacheReadTokens;
  }
  if (isDefined(aiSdkDetails?.cacheWriteTokens)) {
    inputDetails.cacheWrite = aiSdkDetails.cacheWriteTokens;
  }

  // Mastra-aggregated fields — summed across steps by RunOutput; prefer over per-step providerMetadata.
  if (!isDefined(inputDetails.cacheRead) && isDefined(usage.cachedInputTokens)) {
    inputDetails.cacheRead = usage.cachedInputTokens;
  }
  if (!isDefined(inputDetails.cacheWrite) && isDefined(usage.cacheCreationInputTokens)) {
    inputDetails.cacheWrite = usage.cacheCreationInputTokens;
  }

  // reasoningTokens from usage (OpenAI o1 models)
  if (isDefined(usage.reasoningTokens)) {
    outputDetails.reasoning = usage.reasoningTokens;
  }

  // ===== Anthropic =====
  // Cache tokens are in providerMetadata.anthropic
  // inputTokens does NOT include cache tokens - need to sum them
  const anthropic = providerMetadata?.anthropic as AnthropicMetadata | undefined;

  if (anthropic) {
    const rawV3InputUsage = isV3RawUsage(usage.raw) ? usage.raw.inputTokens : undefined;
    const hasV3CachedTotals =
      rawV3InputUsage?.total !== undefined &&
      (rawV3InputUsage.cacheRead !== undefined || rawV3InputUsage.cacheWrite !== undefined);

    if (!isDefined(inputDetails.cacheRead) && isDefined(anthropic.cacheReadInputTokens)) {
      inputDetails.cacheRead = anthropic.cacheReadInputTokens;
    }
    if (!isDefined(inputDetails.cacheWrite) && isDefined(anthropic.cacheCreationInputTokens)) {
      inputDetails.cacheWrite = anthropic.cacheCreationInputTokens;
    }

    // TTL breakdown of cache-write tokens (5m billed at ~1.25x input, 1h at ~2x).
    // Only attach the breakdown when it reconciles with the resolved cacheWrite
    // total, so that `cacheWrite5m + cacheWrite1h === cacheWrite` always holds.
    // The providerMetadata split reflects the last step only, so in multi-step
    // runs where an aggregated total was used it may not reconcile; in that case
    // we keep the correct total and omit the (unverifiable) breakdown.
    const split = extractAnthropicCacheWriteSplit(anthropic);
    if (split) {
      const splitSum = (split.cacheWrite5m ?? 0) + (split.cacheWrite1h ?? 0);
      if (!isDefined(inputDetails.cacheWrite)) {
        inputDetails.cacheWrite = splitSum;
      }
      if (inputDetails.cacheWrite === splitSum) {
        if (isDefined(split.cacheWrite5m)) {
          inputDetails.cacheWrite5m = split.cacheWrite5m;
        }
        if (isDefined(split.cacheWrite1h)) {
          inputDetails.cacheWrite1h = split.cacheWrite1h;
        }
      }
    }

    // Skip adjustment when inputTokens already includes cache tokens (V3 raw or any positive Mastra-aggregated cache field).
    const inputAlreadyIncludesCache =
      hasV3CachedTotals ||
      (isDefined(usage.cachedInputTokens) && usage.cachedInputTokens > 0) ||
      (isDefined(usage.cacheCreationInputTokens) && usage.cacheCreationInputTokens > 0);

    if (!inputAlreadyIncludesCache && (isDefined(inputDetails.cacheRead) || isDefined(inputDetails.cacheWrite))) {
      inputTokens = (usage.inputTokens ?? 0) + (inputDetails.cacheRead ?? 0) + (inputDetails.cacheWrite ?? 0);
    }
  }

  // ===== Google/Gemini =====
  // Cache tokens and thoughts are in providerMetadata.google.usageMetadata
  const google = providerMetadata?.google as GoogleMetadata | undefined;

  if (google?.usageMetadata) {
    if (!isDefined(inputDetails.cacheRead) && isDefined(google.usageMetadata.cachedContentTokenCount)) {
      inputDetails.cacheRead = google.usageMetadata.cachedContentTokenCount;
    }
    // Gemini "thoughts" are similar to reasoning tokens
    if (isDefined(google.usageMetadata.thoughtsTokenCount)) {
      outputDetails.reasoning = google.usageMetadata.thoughtsTokenCount;
    }
  }

  if (isDefined(inputTokens)) {
    inputDetails.text = Math.max(
      0,
      inputTokens - sumDefinedValues(inputDetails, ['cacheRead', 'cacheWrite', 'audio', 'image']),
    );
  }

  if (isDefined(outputTokens)) {
    outputDetails.text = Math.max(0, outputTokens - sumDefinedValues(outputDetails, ['reasoning', 'audio', 'image']));
  }

  // Build the final UsageStats object
  const result: UsageStats = {
    inputTokens,
    outputTokens,
  };

  // Only include details if there's data
  if (Object.keys(inputDetails).length > 0) {
    result.inputDetails = inputDetails;
  }
  if (Object.keys(outputDetails).length > 0) {
    result.outputDetails = outputDetails;
  }

  return result;
}

function sumDefinedValues<T extends object, K extends keyof T>(obj: T, keys: K[]): number {
  return keys.reduce((sum, key) => sum + ((obj[key] as number | undefined) ?? 0), 0);
}

function addOptional(a: number | undefined, b: number | undefined): number | undefined {
  if (a === undefined && b === undefined) return undefined;
  return (a ?? 0) + (b ?? 0);
}

function mergeInputDetails(
  a: InputTokenDetails | undefined,
  b: InputTokenDetails | undefined,
): InputTokenDetails | undefined {
  if (!a) return b ? { ...b } : undefined;
  if (!b) return { ...a };
  return {
    text: addOptional(a.text, b.text),
    cacheRead: addOptional(a.cacheRead, b.cacheRead),
    cacheWrite: addOptional(a.cacheWrite, b.cacheWrite),
    cacheWrite5m: addOptional(a.cacheWrite5m, b.cacheWrite5m),
    cacheWrite1h: addOptional(a.cacheWrite1h, b.cacheWrite1h),
    audio: addOptional(a.audio, b.audio),
    image: addOptional(a.image, b.image),
  };
}

function mergeOutputDetails(
  a: OutputTokenDetails | undefined,
  b: OutputTokenDetails | undefined,
): OutputTokenDetails | undefined {
  if (!a) return b ? { ...b } : undefined;
  if (!b) return { ...a };
  return {
    text: addOptional(a.text, b.text),
    reasoning: addOptional(a.reasoning, b.reasoning),
    audio: addOptional(a.audio, b.audio),
    image: addOptional(a.image, b.image),
  };
}

/**
 * Sum two UsageStats into a new one. Treats undefined fields as zero when
 * the other side has a value, and preserves undefined when both are absent.
 * Used to roll up internal model-generation usage onto a visible ancestor
 * span so cost / token attribution survives internal-span filtering.
 */
export function addUsageStats(a: UsageStats | undefined, b: UsageStats): UsageStats {
  if (!a) {
    return {
      ...b,
      inputDetails: b.inputDetails ? { ...b.inputDetails } : undefined,
      outputDetails: b.outputDetails ? { ...b.outputDetails } : undefined,
    };
  }
  return {
    inputTokens: addOptional(a.inputTokens, b.inputTokens),
    outputTokens: addOptional(a.outputTokens, b.outputTokens),
    inputDetails: mergeInputDetails(a.inputDetails, b.inputDetails),
    outputDetails: mergeOutputDetails(a.outputDetails, b.outputDetails),
  };
}
