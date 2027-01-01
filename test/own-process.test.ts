// The plugin's own speech server as a process (`own-process.ts`), against a stand-in of it: started with a token of its
// own and only what it needs of the environment, its download followed, started again after it died, stopped with
// nothing left, and copied where the plugin's files may change under it.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { homedir } from "node:os";
import { join } from "node:path";
import { after, afterEach, before, describe, it } from "node:test";
import { type Download, downloaded, executableName, installed, OwnProcess, type OwnProgress } from "../own-process.ts";
import { withFakeServer } from "./plugin-copy.ts";

let folder: string;
let file: string;
let own: OwnProcess | undefined;
before(async () => {
	const parent = join(homedir(), ".cache", "badlogic-voice-test");
	await mkdir(parent, { recursive: true });
	folder = await mkdtemp(join(parent, "own-"));
	file = await withFakeServer(folder);
});
afterEach(async () => {
	await own?.close();
	own = undefined;
});
after(() => rm(folder, { recursive: true, force: true }));

/** Waits until `check` holds (at most 10 s). */
async function poll(check: () => boolean, what: string): Promise<void> {
	const end = Date.now() + 10_000;
	while (!check()) {
		if (Date.now() > end) throw new Error(`timed out: ${what}`);
		await new Promise((resolve) => setTimeout(resolve, 20));
	}
}

/** The process ids of the servers started with data in `at`, and whether one still runs. */
const pids = (at: string) =>
	readFileSync(join(at, "models", "pids"), "utf8")
		.trim()
		.split("\n")
		.map(Number);
const runs = (pid: number) => {
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
};

/** A keeper of the stand-in with data in `name`, and what it told. */
function keeper(name: string, server: string | Download | null = file) {
	const at = join(folder, name);
	const said: OwnProgress[] = [];
	const lines: string[] = [];
	own = new OwnProcess({
		file: server ?? undefined,
		folder: at,
		voices: join(folder, `${name}-voices`),
		onParts: () => {},
		onProgress: (progress) => said.push(progress),
		log: (line) => lines.push(line),
		firstRetryMs: 50,
	});
	own.choose(["parakeet", "supertonic"]);
	return { own, at, said, lines, phase: () => said.at(-1)?.phase };
}

describe("the plugin's own speech server", () => {
	it("starts, downloads its models once, and leaves nothing running", async () => {
		process.env.SECRET_OF_THE_PI = "x";
		const k = keeper("first");
		assert.equal(k.own.address, undefined);
		k.own.want(true);
		await poll(() => k.phase() === "ready", "ready");
		delete process.env.SECRET_OF_THE_PI;
		const phases = k.said.map((progress) => progress.phase).filter((phase, n, all) => phase !== all[n - 1]);
		assert.deepEqual(phases, ["starting", "downloading", "ready"]);
		assert.ok(k.said.some((progress) => progress.done > 0 && progress.total === 300));
		const { url, token } = k.own.address!;
		assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/);
		assert.equal((await fetch(`${url}/voices`)).status, 401, "the token is needed on this machine too");
		assert.equal((await fetch(`${url}/voices`, { headers: { Authorization: `Bearer ${token}` } })).status, 200);
		k.own.want(false);
		await poll(() => k.phase() === "off", "off");
		assert.equal(k.own.address, undefined);
		assert.deepEqual(pids(k.at).filter(runs), []);
		// Again: the models are there.
		k.said.length = 0;
		k.own.want(true);
		await poll(() => k.phase() === "ready", "ready again");
		assert.ok(!k.said.some((progress) => progress.phase === "downloading"));
		assert.notEqual(k.own.address!.token, token, "a token for each start");
	});

	it("is started again after it died", async () => {
		const k = keeper("dies");
		k.own.want(true);
		await poll(() => k.phase() === "ready", "ready");
		const { url, token } = k.own.address!;
		await fetch(`${url}/die`, { headers: { Authorization: `Bearer ${token}` } }).catch(() => {});
		await poll(() => k.said.some((progress) => progress.phase === "failed"), "failed");
		await poll(() => k.phase() === "ready", "ready again");
		assert.equal(pids(k.at).length, 2);
		assert.equal(pids(k.at).filter(runs).length, 1);
	});

	it("says why a download failed, and tries again when asked", async () => {
		const k = keeper("fails");
		await mkdir(join(k.at, "models"), { recursive: true });
		await writeFile(join(k.at, "models", "fail"), "no space left");
		k.own.want(true);
		await poll(() => k.phase() === "failed", "failed");
		assert.equal(k.said.at(-1)!.problem, "no space left");
		await rm(join(k.at, "models", "fail"));
		k.own.retry();
		await poll(() => k.phase() === "ready", "ready");
		assert.equal(pids(k.at).length, 1, "the same server");
	});

	it("says it when there is none for the system, or it doesn't run", async () => {
		const none = keeper("none", null);
		none.own.want(true);
		await poll(() => none.phase() === "failed", "failed");
		assert.match(none.said.at(-1)!.problem!, /no speech server for/);
		await none.own.close();
		const broken = join(folder, "broken");
		await writeFile(broken, "not a program");
		const k = keeper("broken-data", broken);
		k.own.want(true);
		await poll(() => k.phase() === "failed", "failed");
		assert.ok(k.said.at(-1)!.problem);
	});

	it("stops while it starts", async () => {
		const k = keeper("hasty");
		k.own.want(true);
		k.own.want(false);
		await k.own.close();
		assert.equal(k.phase(), "off");
		if (existsSync(join(k.at, "models", "pids"))) assert.deepEqual(pids(k.at).filter(runs), []);
	});

	it("removes its models once it stopped, and starts again if it is wanted meanwhile", async () => {
		const { at, said } = keeper("removed");
		assert.equal(await own!.stored(), 0, "none yet");
		own!.want(true);
		await poll(() => own!.address !== undefined, "ready");
		const [pid] = pids(at);
		await writeFile(join(at, "models", "big"), "x".repeat(1000));
		assert.ok((await own!.stored()) > 1000);
		await own!.removeModels();
		assert.equal(runs(pid!), false, "it stopped first");
		assert.deepEqual(
			[await own!.stored(), existsSync(join(at, "models")), existsSync(join(at, "bin"))],
			[0, false, true],
		);
		assert.equal(said.at(-1)?.phase, "off");
		// Asked for while they are removed: it waits, then downloads anew.
		own!.want(true);
		await poll(() => own!.address !== undefined, "ready again");
		const removed = own!.removeModels();
		own!.want(true);
		await removed;
		await poll(() => own!.address !== undefined, "ready a third time");
		assert.equal(pids(at).length, 1, "the folder is new");
	});

	describe("fetched, where the plugin came without it", () => {
		let server: Server;
		let asked = 0;
		let content: Buffer;
		/** What the address answers; its status, `content` when undefined. */
		let answer: { readonly status?: number; readonly body?: Buffer } = {};
		let download: Download;
		before(async () => {
			content = readFileSync(file);
			server = createServer((_request, response) => {
				asked++;
				response.writeHead(answer.status ?? 200).end(answer.body ?? content);
			});
			await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
			download = {
				url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/bin/pi-speech-test`,
				size: content.byteLength,
				sha256: createHash("sha256").update(content).digest("hex"),
			};
		});
		after(() => server.close());

		it("comes once, runs, and is never asked for again; a damaged copy is fetched anew", async () => {
			asked = 0;
			const { at } = keeper("fetched", download);
			own!.want(true);
			await poll(() => own!.address !== undefined, "ready");
			assert.equal(asked, 1);
			await own!.close();
			keeper("fetched", download);
			own!.want(true);
			await poll(() => own!.address !== undefined, "ready again");
			assert.equal(asked, 1, "the one there is used");
			await own!.close();
			const bin = join(at, "bin");
			const [name] = await readdir(bin);
			await writeFile(join(bin, name!), "changed");
			await writeFile(join(bin, "older"), "");
			assert.equal(await downloaded(download, bin), join(bin, name!));
			assert.equal(asked, 2);
			assert.deepEqual(await readdir(bin), [name]);
			assert.deepEqual(readFileSync(join(bin, name!)), content);
		});

		it("is never kept or run when it isn't the very file named in the source", async () => {
			const bin = join(folder, "refused");
			for (const [wrong, why] of [
				[{ body: Buffer.from(content).fill(0x20, 40, 41) }, /^downloading pi-speech-test: its checksum is/],
				[{ body: content.subarray(0, 100) }, /the connection ended early/],
				[{ body: Buffer.concat([content, content]) }, /it is longer than expected/],
				[{ status: 404 }, /the server answered 404/],
			] as const) {
				answer = wrong;
				await assert.rejects(downloaded(download, bin), ({ message }: Error) => why.test(message));
				assert.deepEqual(await readdir(bin), [], String(why));
			}
			answer = {};
			const { said } = keeper("offline", { ...download, url: "http://127.0.0.1:9/pi-speech-test" });
			own!.want(true);
			await poll(() => said.at(-1)?.phase === "failed", "failed");
			assert.match(said.at(-1)?.problem ?? "", /^downloading pi-speech-test: /);
		});
	});

	it("runs a copy by its content, the older ones removed", async () => {
		const bin = join(folder, "copies");
		const one = join(folder, "one");
		await writeFile(one, "1");
		const first = await installed(one, bin);
		assert.equal(await installed(one, bin), first);
		await writeFile(one, "2");
		const second = await installed(one, bin);
		assert.notEqual(second, first);
		assert.deepEqual(await readdir(bin), [second.slice(bin.length + 1)]);
	});

	it("has a name for each system it is built for", () => {
		assert.equal(executableName("win32", "x64"), "pi-speech-windows-x64.exe");
		assert.equal(executableName("darwin", "arm64"), "pi-speech-darwin-arm64");
		assert.equal(executableName("linux", "arm64"), "pi-speech-linux-arm64");
		assert.equal(executableName("freebsd", "x64"), undefined);
		assert.equal(executableName("linux", "ia32"), undefined);
	});
});
