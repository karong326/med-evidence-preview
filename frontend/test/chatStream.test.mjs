import test from 'node:test'
import assert from 'node:assert/strict'
import * as stream from '../src/chatStream.js'
const { splitTextForDisplay, appendAnswerForDisplay, clonePanelItems } = stream

test('display splitting preserves Unicode characters', () => {
  assert.deepEqual(splitTextForDisplay('中😀文', 1), ['中', '😀', '文'])
})

test('answer rendering preserves order while waiting for frames', async () => {
  let result = ''; let frames = 0
  await appendAnswerForDisplay('abcdef', chunk => { result += chunk }, async () => { frames++ }, 2)
  assert.equal(result, 'abcdef'); assert.equal(frames, 3)
})

test('panel list cloning does not append into the original list', () => {
  const original = [{ content: 'evidence' }]
  const copy = clonePanelItems(original); copy.push({ content: 'second' })
  assert.equal(original.length, 1)
})

test('a delayed stream or create completion cannot change the later selection', async () => {
  const selection = stream.createConversationSelection()
  const original = selection.snapshot()
  let release
  const response = new Promise(resolve => { release = resolve })
  const visible = { answer: '', evidence: [], trace: [] }
  const pending = response.then(event => selection.project(original, () => Object.assign(visible, event)))
  selection.advance() // Start a new conversation.
  selection.advance() // Then select an existing one.
  const current = selection.snapshot()
  selection.project(current, () => { visible.answer = 'current answer' })
  release({ answer: 'old answer', evidence: ['old citation'], trace: ['old trace'] })
  await pending
  assert.deepEqual(visible, { answer: 'current answer', evidence: [], trace: [] })
  assert.equal(selection.isCurrent(original), false)
})
