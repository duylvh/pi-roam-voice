// The page's voice log in the server's log: each event a line, named by the person and the page's client id. It comes over
// the voice connection while there is one (bridge.ts), else as a request (routes.ts).
import { MAX_LOG_EVENTS, MAX_LOG_MESSAGE } from "./voice/protocol.ts";

/** Writes `batch` (`{ client, events: [{ t, message }] }`) for `person`; false when it is none. */
export function writeLog(person: string, batch: unknown): boolean {
	const { client, events } = (batch ?? {}) as { client?: unknown; events?: { t?: unknown; message?: unknown }[] };
	if (!Array.isArray(events) || events.length > MAX_LOG_EVENTS) return false;
	const page = typeof client === "string" ? client.replace(/[^A-Za-z0-9_-]/g, "").slice(0, 16) : "";
	for (const event of events) {
		if (typeof event?.t !== "number" || typeof event.message !== "string") continue;
		const at = Number.isFinite(event.t) ? new Date(event.t).toISOString().slice(11, 23) : "?";
		const message = event.message.slice(0, MAX_LOG_MESSAGE).replace(/\p{Cc}/gu, " ");
		console.log(`[badlogic.voice ${person.slice(0, 8)} ${page}] ${at} ${message}`);
	}
	return true;
}
