/**
 * Live evaluation for the side-by-side arena. A request either yields what the
 * server answered or a failure with its reason; nothing is filled in.
 */

export interface LiveAnswer {
  winner: string;
  confidence: number;
  probability: number;
  latencyMs: number;
  tokensIn: number;
  tokensOut: number;
  probabilities: Record<string, number>;
  rawJson: any;
}

export type LiveOutcome = { ok: true; answer: LiveAnswer } | { ok: false; error: string };

const isProbability = (v: unknown): v is number => typeof v === 'number' && v >= 0 && v <= 1;

export async function evaluateLive(
  url: string,
  body: unknown,
  keys: string[],
  fetchImpl: typeof fetch = fetch
): Promise<LiveOutcome> {
  const started = performance.now();
  let res: Response;
  try {
    res = await fetchImpl(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
  } catch (err) {
    return { ok: false, error: `Could not reach the server: ${err instanceof Error ? err.message : String(err)}` };
  }

  const data: any = await res.json().catch(() => null);
  if (!res.ok) {
    return { ok: false, error: `HTTP ${res.status}: ${data?.error?.message || res.statusText || 'request failed'}` };
  }

  const ans = data?.answers?.eval_choice;
  const winner = ans?.choice ?? ans?.winner;
  if (typeof winner !== 'string' || !keys.includes(winner)) {
    return { ok: false, error: 'The response has no answer naming one of the choices' };
  }

  const probability = ans.probabilities?.[winner];
  if (!isProbability(probability) || !isProbability(ans.confidence)) {
    return { ok: false, error: 'The response has no valid probability and confidence' };
  }

  const probabilities: Record<string, number> = {};
  for (const key of keys) {
    const p = ans.probabilities[key];
    probabilities[key] = isProbability(p) ? p : 0;
  }

  return {
    ok: true,
    answer: {
      winner,
      confidence: ans.confidence,
      probability,
      probabilities,
      latencyMs: data.latency_ms ?? data.latencyMs ?? Math.round((performance.now() - started) * 10) / 10,
      tokensIn: data.usage?.input_tokens ?? 0,
      tokensOut: data.usage?.output_tokens ?? 0,
      rawJson: data
    }
  };
}

/** Saves a disagreement between two models. Returns why it was not saved, or null. */
export async function recordDiscrepancy(
  url: string,
  payload: unknown,
  fetchImpl: typeof fetch = fetch
): Promise<string | null> {
  try {
    const res = await fetchImpl(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(3000)
    });
    return res.ok ? null : `HTTP ${res.status}`;
  } catch (err) {
    return err instanceof Error ? err.message : String(err);
  }
}
