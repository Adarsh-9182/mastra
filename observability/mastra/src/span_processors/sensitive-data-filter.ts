import type { SpanOutputProcessor, AnySpan } from '@mastra/core/observability';

export type RedactionStyle = 'full' | 'partial' | 'tokenized';

/**
 * Scope over which tokenized redaction keeps a value → token mapping stable.
 * - "span": tokens are consistent within a single span (a fresh mapping per span).
 * - "trace": tokens are consistent across every span that shares a traceId.
 */
export type TokenScope = 'span' | 'trace';

/**
 * Derives the human-readable label used in tokenized redaction.
 * Receives the original (non-normalized) key so callers can produce
 * labels such as "EMAIL" or "USER".
 */
export type TokenLabeler = (key: string) => string;

/**
 * Options for configuring the SensitiveDataFilter.
 */
export interface SensitiveDataFilterOptions {
  /**
   * List of sensitive field names to redact.
   * Matching is case-insensitive and normalizes separators (`api-key`, `api_key`, `Api Key` → `apikey`).
   *
   * Defaults include: password, token, secret, key, apikey, auth, authorization,
   * bearer, bearertoken, jwt, credential, clientsecret, privatekey, refresh, ssn.
   */
  sensitiveFields?: string[];

  /**
   * The token used for full redaction.
   * Default: "[REDACTED]"
   */
  redactionToken?: string;

  /**
   * Style of redaction to use:
   * - "full": always replace with redactionToken.
   * - "partial": show 3 characters from the start and end, redact the middle.
   * - "tokenized": replace each unique value with a stable, indexed token such as
   *   `[EMAIL_1]`, `[EMAIL_2]`. Identical raw values map to the same token, so the
   *   relationships between redacted values are preserved for downstream analysis
   *   and evaluation datasets, while the raw value is fully removed.
   *
   * Default: "full"
   */
  redactionStyle?: RedactionStyle;

  /**
   * Scope over which tokenized redaction keeps its value → token mapping stable.
   * Only used when `redactionStyle` is "tokenized".
   * - "span": a fresh mapping is used for each span (default).
   * - "trace": the mapping is shared across every span that shares a traceId, so
   *   the same value produces the same token across the whole trace.
   *
   * Default: "span"
   */
  tokenScope?: TokenScope;

  /**
   * Derives the label used in tokenized redaction from the matched key.
   * Only used when `redactionStyle` is "tokenized".
   *
   * Default: the key normalized to uppercase alphanumerics
   * (e.g. `apiKey` → `APIKEY`, `email` → `EMAIL`).
   */
  tokenLabel?: TokenLabeler;

  /**
   * Maximum number of per-trace token mappings retained in memory when
   * `tokenScope` is "trace". The oldest mapping is evicted once the limit is
   * exceeded, guarding against unbounded growth for long-lived processors.
   *
   * Default: 1000
   */
  maxTrackedTraces?: number;
}

/**
 * Holds the value → token mapping (and per-label counters) for a single
 * tokenization scope.
 */
interface TokenRegistry {
  valueToToken: Map<string, string>;
  counters: Map<string, number>;
}

/**
 * SensitiveDataFilter
 *
 * An SpanOutputProcessor that redacts sensitive information from span fields.
 *
 * - Sensitive keys are matched case-insensitively, normalized to remove separators.
 * - Sensitive values are redacted using full, partial, or tokenized redaction.
 * - Partial redaction always keeps 3 chars at the start and end.
 * - Tokenized redaction replaces each unique value with a stable, indexed token
 *   (e.g. `[EMAIL_1]`), preserving relationships between values while removing the raw data.
 * - JSON strings containing sensitive fields are parsed and redacted.
 * - If filtering a field fails, the field is replaced with:
 *   `{ error: { processor: "sensitive-data-filter" } }`
 */
export class SensitiveDataFilter implements SpanOutputProcessor {
  name = 'sensitive-data-filter';
  private sensitiveFields: string[];
  private redactionToken: string;
  private redactionStyle: RedactionStyle;
  private tokenScope: TokenScope;
  private tokenLabel: TokenLabeler;
  private maxTrackedTraces: number;

  /** Per-trace token registries, used when tokenScope === "trace". */
  private traceRegistries = new Map<string, TokenRegistry>();
  /** The registry in use for the span currently being processed. */
  private activeRegistry: TokenRegistry | null = null;

  constructor(options: SensitiveDataFilterOptions = {}) {
    this.sensitiveFields = (
      options.sensitiveFields || [
        'password',
        'token',
        'secret',
        'key',
        'apikey',
        'auth',
        'authorization',
        'bearer',
        'bearertoken',
        'jwt',
        'credential',
        'clientsecret',
        'privatekey',
        'refresh',
        'ssn',
      ]
    ).map(f => this.normalizeKey(f));

    this.redactionToken = options.redactionToken ?? '[REDACTED]';
    this.redactionStyle = options.redactionStyle ?? 'full';
    this.tokenScope = options.tokenScope ?? 'span';
    this.tokenLabel = options.tokenLabel ?? (key => this.defaultTokenLabel(key));
    this.maxTrackedTraces = options.maxTrackedTraces ?? 1000;
  }

  /**
   * Process a span by filtering sensitive data across its key fields.
   * Fields processed: attributes, metadata, input, output, errorInfo.
   *
   * @param span - The input span to filter
   * @returns A new span with sensitive values redacted
   */
  process(span: AnySpan): AnySpan {
    // Establish the token registry for tokenized redaction so that the same
    // value maps to the same token across all fields of this span (and, when
    // scoped to "trace", across every span in the trace).
    if (this.redactionStyle === 'tokenized') {
      this.activeRegistry = this.getRegistry(span);
    }

    try {
      span.attributes = this.tryFilter(span.attributes);
      span.metadata = this.tryFilter(span.metadata);
      span.input = this.tryFilter(span.input);
      span.output = this.tryFilter(span.output);
      span.errorInfo = this.tryFilter(span.errorInfo);
    } finally {
      this.activeRegistry = null;
    }

    return span;
  }

  /**
   * Recursively filter objects/arrays for sensitive keys.
   * Handles circular references by replacing with a marker.
   * Also attempts to parse and redact JSON strings.
   */
  private deepFilter(obj: any, seen = new WeakSet()): any {
    if (obj === null || typeof obj !== 'object') {
      // Handle string values - check if they contain JSON that needs redacting
      if (typeof obj === 'string') {
        // Quick check - JSON objects/arrays start with { or [
        const trimmed = obj.trim();
        if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
          return this.redactJsonString(obj);
        }
      }
      return obj;
    }

    if (seen.has(obj)) {
      return '[Circular Reference]';
    }
    seen.add(obj);

    // Preserve Date objects - they have no enumerable keys
    // and Object.keys() returns [], which would incorrectly convert them to {}
    if (obj instanceof Date) {
      return obj;
    }

    if (Array.isArray(obj)) {
      return obj.map(item => this.deepFilter(item, seen));
    }

    const filtered: any = {};
    for (const key of Object.keys(obj)) {
      const normKey = this.normalizeKey(key);

      if (this.isSensitive(normKey)) {
        if (obj[key] && typeof obj[key] === 'object') {
          filtered[key] = this.deepFilter(obj[key], seen);
        } else {
          filtered[key] = this.redactValue(obj[key], key);
        }
      } else {
        filtered[key] = this.deepFilter(obj[key], seen);
      }
    }

    return filtered;
  }

  private tryFilter(value: any): any {
    try {
      return this.deepFilter(value);
    } catch {
      return { error: { processor: this.name } };
    }
  }

  /**
   * Normalize keys by lowercasing and stripping non-alphanumeric characters.
   * Ensures consistent matching for variants like "api-key", "api_key", "Api Key".
   */
  private normalizeKey(key: string): string {
    return key.toLowerCase().replace(/[^a-z0-9]/g, '');
  }

  /**
   * Check whether a normalized key exactly matches any sensitive field.
   * Both key and sensitive fields are normalized by removing all non-alphanumeric
   * characters and converting to lowercase before comparison.
   *
   * Examples:
   * - "api_key", "api-key", "ApiKey" all normalize to "apikey" → MATCHES "apikey"
   * - "promptTokens", "prompt_tokens" normalize to "prompttokens" → DOES NOT MATCH "token"
   */
  private isSensitive(normalizedKey: string): boolean {
    return this.sensitiveFields.some(sensitiveField => {
      // Simple case-insensitive match after normalization
      return normalizedKey === sensitiveField;
    });
  }

  /**
   * Attempt to parse a string as JSON and redact sensitive fields within it.
   * If parsing fails or no sensitive data is found, returns the original string.
   */
  private redactJsonString(str: string): string {
    try {
      // Try to parse as JSON
      const parsed = JSON.parse(str);

      // If it's an object, filter it and serialize back
      if (parsed && typeof parsed === 'object') {
        const filtered = this.deepFilter(parsed, new WeakSet());
        return JSON.stringify(filtered);
      }

      // If not an object, return original
      return str;
    } catch {
      // Not valid JSON, return original string
      return str;
    }
  }

  /**
   * Redact a sensitive value.
   * - Full style: replaces with a fixed token.
   * - Partial style: shows 3 chars at start and end, hides the middle.
   * - Tokenized style: replaces with a stable, indexed token (e.g. `[EMAIL_1]`).
   *
   * Non-string values are converted to strings before partial redaction.
   *
   * @param value - The sensitive value to redact.
   * @param key - The original key the value was found under (used to derive tokenized labels).
   */
  private redactValue(value: any, key = ''): string {
    if (this.redactionStyle === 'tokenized') {
      return this.tokenizeValue(value, key);
    }

    if (this.redactionStyle === 'full') {
      return this.redactionToken;
    }

    const str = String(value);
    const len = str.length;
    if (len <= 6) {
      return this.redactionToken; // too short, redact fully
    }
    return str.slice(0, 3) + '…' + str.slice(len - 3);
  }

  /**
   * Map a sensitive value to a stable, indexed token.
   *
   * The same raw value always maps to the same token within the active scope,
   * so relationships between redacted values are preserved. Distinct values
   * receive distinct tokens, and the raw value is never emitted.
   */
  private tokenizeValue(value: any, key: string): string {
    // Fall back to a fresh registry if none is active (defensive; process()
    // always sets one for tokenized style).
    const registry = this.activeRegistry ?? { valueToToken: new Map(), counters: new Map() };

    // Key the mapping by type + value so that, e.g., the number 1 and the
    // string "1" are treated as distinct secrets.
    const valueKey = `${typeof value}:${String(value)}`;

    const existing = registry.valueToToken.get(valueKey);
    if (existing !== undefined) {
      return existing;
    }

    const label = this.sanitizeLabel(this.tokenLabel(key));
    const nextIndex = (registry.counters.get(label) ?? 0) + 1;
    registry.counters.set(label, nextIndex);

    const token = `[${label}_${nextIndex}]`;
    registry.valueToToken.set(valueKey, token);
    return token;
  }

  /**
   * Resolve the token registry to use for a span, based on the configured scope.
   * - "trace": reuse (or create) a registry keyed by the span's traceId so tokens
   *   stay stable across the whole trace.
   * - "span" (or missing traceId): a fresh registry unique to this span.
   */
  private getRegistry(span: AnySpan): TokenRegistry {
    if (this.tokenScope === 'trace') {
      const traceId = (span as any)?.traceId ?? (span as any)?.trace?.traceId;
      if (traceId) {
        let registry = this.traceRegistries.get(traceId);
        if (!registry) {
          registry = { valueToToken: new Map(), counters: new Map() };
          this.traceRegistries.set(traceId, registry);
          this.evictOldestTraces();
        }
        return registry;
      }
    }
    return { valueToToken: new Map(), counters: new Map() };
  }

  /**
   * Evict the oldest per-trace registries once the tracked limit is exceeded.
   * Map preserves insertion order, so the first key is the oldest.
   */
  private evictOldestTraces(): void {
    while (this.traceRegistries.size > this.maxTrackedTraces) {
      const oldest = this.traceRegistries.keys().next().value;
      if (oldest === undefined) {
        break;
      }
      this.traceRegistries.delete(oldest);
    }
  }

  /**
   * Default token label: the key normalized to uppercase alphanumerics.
   * e.g. `apiKey` → `APIKEY`, `email` → `EMAIL`. Falls back to `VALUE`
   * when the key has no alphanumeric characters.
   */
  private defaultTokenLabel(key: string): string {
    const normalized = this.normalizeKey(key).toUpperCase();
    return normalized || 'VALUE';
  }

  /**
   * Ensure a label only contains characters that are safe inside a token.
   */
  private sanitizeLabel(label: string): string {
    const cleaned = String(label)
      .toUpperCase()
      .replace(/[^A-Z0-9]/g, '_')
      .replace(/^_+|_+$/g, '');
    return cleaned || 'VALUE';
  }

  /**
   * Clear the token mapping for a trace (or all traces when no id is given).
   * Useful for consumers that know a trace has completed and want to release
   * its tokenization state when using `tokenScope: "trace"`.
   */
  clearTraceRegistry(traceId?: string): void {
    if (traceId === undefined) {
      this.traceRegistries.clear();
    } else {
      this.traceRegistries.delete(traceId);
    }
  }

  async shutdown(): Promise<void> {
    this.traceRegistries.clear();
    this.activeRegistry = null;
  }
}
