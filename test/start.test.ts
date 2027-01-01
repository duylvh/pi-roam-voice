// Voice mode begun on the start page (`start.ts`): its composer takes the first words only, and the engine goes over to the
// session they made, never to another one opened meanwhile.

import assert from "node:assert/strict";
import { it } from "node:test";
import type { ConversationView } from "@earendil-works/pi-roam/v1/web";
import { isNew, StartChat } from "../start.ts";

const view = (...said: { role: string; text: string }[]) =>
	({
		entries: said.map(({ role, text }, id) => ({ id, model: [{ role, content: [{ type: "text", text }] }] })),
		docs: {},
	}) as unknown as ConversationView;

it("hands the first words to the composer; what follows waits for the session", async () => {
	const sent: string[] = [];
	const start = new StartChat((text) => sent.push(text));
	await start.chat?.send("Hello there.", "1");
	assert.deepEqual([sent, start.text, start.chat], [["Hello there."], "Hello there.", undefined]);
});

it("knows the session its words made", () => {
	const words = 'Say "hi"\nto Anna.';
	assert.ok(isNew(view(), words), "not there yet");
	assert.ok(isNew(view({ role: "user", text: `<sender/>${words}` }, { role: "assistant", text: "Hi." }), words));
	assert.ok(!isNew(view({ role: "user", text: "Something else." }), words));
});
