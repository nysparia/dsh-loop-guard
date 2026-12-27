/**
 * The single-character run rule (`reasoning-run`).
 *
 * `reasoning-cycle` refuses a one-character template on purpose: a run of `=`
 * or `-` is a legitimate divider in generated documents. That leaves a blind
 * spot for a model that degrades into a single character repeated contiguously
 * (`好好好好...`), which has period 1 and no line structure. This rule covers
 * that shape and excludes the divider characters that motivated the cycle
 * rule's guard.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import * as plugin from '../lib/index.js'
import { ReasoningLoopBreaker, TextRepetitionDetector, DIVIDER_CHARS } from '../lib/index.js'

const SHIPPED = plugin.Config({})

/** Feed a reasoning text through the breaker at a fixed chunk size. */
function trip(text, config = SHIPPED, size = 32) {
  const breaker = new ReasoningLoopBreaker(config)
  const pieces = text.match(new RegExp(`[\\s\\S]{1,${size}}`, 'g')) || []
  for (const piece of pieces) if (breaker.push(piece)) return breaker
  return null
}

test('the shipped default enables the single-character run rule at 2048', () => {
  assert.equal(SHIPPED.maxRepeatedReasoningRunChars, 2048)
})

test('the schema rejects a negative run threshold', () => {
  assert.throws(() => plugin.Config({ maxRepeatedReasoningRunChars: -1 }))
})

test('a single-character run trips the shipped default', () => {
  const breaker = trip('好'.repeat(4096))
  assert.ok(breaker, 'a 4096-character run of 好 must trip')
  assert.equal(breaker.trippedBy, 'reasoning-run')
  assert.equal(breaker.repeatedChars, 2048)
})

test('the threshold is exact: 2047 does not trip, 2048 does', () => {
  assert.equal(trip('好'.repeat(2047)), null)
  const breaker = trip('好'.repeat(2048))
  assert.ok(breaker)
  assert.equal(breaker.trippedBy, 'reasoning-run')
})

test('divider characters are not treated as a run', () => {
  for (const ch of DIVIDER_CHARS) {
    assert.equal(trip(ch.repeat(4096)), null, `${JSON.stringify(ch)} must not trip`)
  }
})

test('`maxRepeatedReasoningRunChars: 0` disables the rule', () => {
  const config = { ...SHIPPED, maxRepeatedReasoningRunChars: 0 }
  assert.equal(trip('好'.repeat(4096), config), null)
})

test('a run split across deltas still trips', () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  let tripped = false
  for (let i = 0; i < 4096; i += 7) {
    if (breaker.push('好'.repeat(7))) { tripped = true; break }
  }
  assert.ok(tripped)
  assert.equal(breaker.trippedBy, 'reasoning-run')
})

test('a different character resets the run', () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  for (const piece of ['好'.repeat(1000), 'x', '好'.repeat(1000)]) {
    assert.equal(breaker.push(piece), false)
  }
  assert.equal(breaker.tripped, false)
})

test('a delta with a different prefix resets the run to its own trailing run', () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  assert.equal(breaker.push('好'.repeat(1500)), false)
  // The delta starts with a different character, so the run is only its own
  // trailing 1500 好, not 3000.
  assert.equal(breaker.push('x' + '好'.repeat(1500)), false)
  assert.equal(breaker.tripped, false)
})

test('a divider run does not mask a later non-divider run', () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  assert.equal(breaker.push('='.repeat(3000)), false)
  assert.equal(breaker.push('好'.repeat(2048)), true)
  assert.equal(breaker.trippedBy, 'reasoning-run')
})

test('the run rule is reasoning-only: visible text is not cut by it', () => {
  const breaker = new TextRepetitionDetector(SHIPPED)
  assert.equal(breaker.push('好'.repeat(4096)), false)
})

test('the run rule works with the cycle and line rules disabled', () => {
  const config = { ...SHIPPED, maxRepeatedReasoningCycleChars: 0, maxRepeatedReasoningLineChars: 0 }
  const breaker = trip('好'.repeat(4096), config)
  assert.ok(breaker)
  assert.equal(breaker.trippedBy, 'reasoning-run')
})

test('the run rule trips exactly once', () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  let trips = 0
  for (let i = 0; i < 4096; i += 32) {
    if (breaker.push('好'.repeat(32))) trips++
  }
  assert.equal(trips, 1)
})

test('single-character deltas still trip', () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  let tripped = false
  for (let i = 0; i < 2048; i++) {
    if (breaker.push('好')) { tripped = true; break }
  }
  assert.ok(tripped)
  assert.equal(breaker.trippedBy, 'reasoning-run')
})

test('a custom threshold trips at that length', () => {
  const config = { ...SHIPPED, maxRepeatedReasoningRunChars: 4 }
  const breaker = trip('好'.repeat(16), config, 1)
  assert.ok(breaker)
  assert.equal(breaker.trippedBy, 'reasoning-run')
  assert.equal(breaker.repeatedChars, 4)
})

test('a repeated emoji is caught by the cycle rule, not the run rule', () => {
  // An emoji is two UTF-16 code units, so the trailing run of identical code
  // units is 1 and the run rule does not fire; the cycle rule sees period 2.
  const breaker = trip('😀'.repeat(1000))
  assert.ok(breaker)
  assert.equal(breaker.trippedBy, 'reasoning-cycle')
})

test('letters and digits are not dividers', () => {
  for (const ch of ['a', '0', 'あ']) {
    const breaker = trip(ch.repeat(4096))
    assert.ok(breaker, `${ch} must trip`)
    assert.equal(breaker.trippedBy, 'reasoning-run')
  }
})

test('a newline resets the run', () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  assert.equal(breaker.push('好'.repeat(1500)), false)
  assert.equal(breaker.push('\n'), false)
  assert.equal(breaker.push('好'.repeat(1500)), false)
  assert.equal(breaker.tripped, false)
})

test('a threshold of 1 trips on the first non-divider character', () => {
  const config = { ...SHIPPED, maxRepeatedReasoningRunChars: 1 }
  const breaker = trip('好', config, 1)
  assert.ok(breaker)
  assert.equal(breaker.trippedBy, 'reasoning-run')
})

test('a long divider run stays linear', { timeout: 1000 }, () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  const text = '='.repeat(1_000_000)
  for (let i = 0; i < text.length; i += 32) breaker.push(text.slice(i, i + 32))
  assert.equal(breaker.tripped, false)
})

test('an empty delta is a no-op', () => {
  const breaker = new ReasoningLoopBreaker(SHIPPED)
  assert.equal(breaker.push(''), false)
  assert.equal(breaker.emittedChars, 0)
  assert.equal(breaker.tripped, false)
})

test('the schema rejects a non-integer run threshold', () => {
  assert.throws(() => plugin.Config({ maxRepeatedReasoningRunChars: 1.5 }))
})

/** A host that captures what the plugin does to a live stream. */
function host(overrides = {}) {
  const config = { ...SHIPPED, ...overrides }
  const steered = []
  const warnings = []
  const agent = {
    inject: () => {},
    steer: (m) => steered.push(m),
    cancel: () => {},
  }
  let stream = null
  const ctx = {
    logger: { warn: (m) => warnings.push(m), debug: () => {}, info: () => {}, error: () => {} },
    agents: { get: () => agent },
    on: (event, listener) => { if (event === 'llm/stream') stream = listener },
  }
  plugin.apply(ctx, config)
  assert.equal(typeof stream, 'function')
  return { stream, steered, warnings }
}

/** Drive the wrapper with a chunk sequence and collect everything it yields. */
async function drive(stream, chunks) {
  const options = markAgentLoopRequest({ sessionId: 's1' })
  const out = []
  for await (const chunk of stream(options, async function* source() { for (const c of chunks) yield c })) {
    out.push(chunk)
  }
  return out
}

/** A realistic reasoning stream: one `block-start`, then indexed deltas. */
function reasoningChunks(text, size = 32, index = 0) {
  const deltas = (text.match(new RegExp(`[\\s\\S]{1,${size}}`, 'g')) || [])
    .map((t) => ({ type: 'reasoning-delta', index, text: t }))
  return [{ type: 'block-start', index, blockType: 'reasoning' }, ...deltas]
}

test('a single-character run is cut mid-stream with a stop finish', async () => {
  const { stream, steered, warnings } = host()
  const out = await drive(stream, reasoningChunks('好'.repeat(4096)))
  assert.equal(out.at(-1).type, 'finish')
  assert.equal(out.at(-1).reason.kind, 'stop')
  assert.ok(out.some((c) => c.type === 'block-end'))
  const emitted = out
    .filter((c) => c.type === 'reasoning-delta')
    .reduce((n, c) => n + c.text.length, 0)
  assert.equal(emitted, 2048, 'the cut lands at the threshold, not at the end')
  assert.equal(steered.length, 1)
  assert.match(steered[0].content[0].text, /思考内容/)
  assert.ok(warnings.some((w) => w.includes('reasoning-run')))
})

test('`breakCorrection: false` still cuts but says nothing', async () => {
  const { stream, steered } = host({ breakCorrection: false })
  const out = await drive(stream, reasoningChunks('好'.repeat(4096)))
  assert.equal(out.at(-1).type, 'finish')
  assert.equal(steered.length, 0)
})

test('resumeAfterBreak re-enters the model after the turn is idle', async () => {
  const followups = []
  let resolveIdle
  const idle = new Promise((r) => { resolveIdle = r })
  const agent = {
    inject: () => {},
    steer: () => {},
    cancel: () => {},
    whenIdle: () => idle,
    followup: (m) => followups.push(m),
  }
  let stream = null
  const ctx = {
    logger: { warn: () => {}, debug: () => {}, info: () => {}, error: () => {} },
    agents: { get: () => agent },
    on: (event, listener) => { if (event === 'llm/stream') stream = listener },
  }
  plugin.apply(ctx, { ...SHIPPED, resumeAfterBreak: true, breakCorrection: false })
  await drive(stream, reasoningChunks('好'.repeat(4096)))
  assert.equal(followups.length, 0, 'no wake while the turn is still unwinding')
  resolveIdle()
  await new Promise((r) => setImmediate(r))
  assert.equal(followups.length, 1, 'exactly one continuation after idle')
})

test('an open tool-call block aborts the run break instead of committing it', async () => {
  const { stream, warnings } = host()
  const prefix = Array.from({ length: 20 }, (_, i) =>
    `Line ${i} inspects the parser entry at offset ${i * 37} and notes case ${i % 3}. `,
  ).join('')
  const chunks = [
    { type: 'block-start', index: 0, blockType: 'reasoning' },
    ...reasoningChunks(prefix, 32, 0).slice(1),
    { type: 'block-start', index: 1, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 1, id: 'call-1', name: 'read', argumentsDelta: '{"file_pa' },
    ...reasoningChunks('好'.repeat(4096), 32, 0).slice(1),
  ]
  const out = await drive(stream, chunks)
  assert.ok(!out.some((c) => c.type === 'finish'), 'no finish may be synthesized')
  assert.equal(out.at(-1).type, 'reasoning-delta', 'the stream must be left running')
  assert.ok(warnings.some((w) => w.includes('non-text block is open')))
})

test('a run split across reasoning blocks still trips', async () => {
  const { stream } = host()
  const chunks = [
    { type: 'block-start', index: 0, blockType: 'reasoning' },
    ...reasoningChunks('好'.repeat(1024), 32, 0).slice(1),
    { type: 'block-end', index: 0 },
    { type: 'block-start', index: 1, blockType: 'reasoning' },
    ...reasoningChunks('好'.repeat(1024), 32, 1).slice(1),
  ]
  const out = await drive(stream, chunks)
  assert.equal(out.at(-1).type, 'finish')
  assert.equal(out.at(-1).reason.kind, 'stop')
})
