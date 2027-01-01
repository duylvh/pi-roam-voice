// After a release: `node scripts/pin-executables.mjs` writes executables.ts, the speech server's files a plugin installed
// from the source fetches. They are the ones CI built, tried and put on the `release` branch, named by that branch's
// commit now (its files never change) with each one's length and sha256. With a commit as its argument it takes that one:
// a release prepared before it is pushed.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";

const git = (...args) => execFileSync("git", args, { maxBuffer: 1 << 28 });
const [prepared] = process.argv.slice(2);
if (prepared === undefined) git("fetch", "-q", "origin", "release");
const commit = git("rev-parse", prepared ?? "FETCH_HEAD")
	.toString()
	.trim();
const subject = git("log", "-1", "--format=%s", commit).toString().trim();
const files = git("ls-tree", "--name-only", commit, "bin/").toString().trim().split("\n").sort();
if (files.length !== 6) throw new Error(`the release branch holds ${files.join(", ")}`);
const rows = files.map((path) => {
	const bytes = git("cat-file", "blob", `${commit}:${path}`);
	const sum = createHash("sha256").update(bytes).digest("hex");
	const size = String(bytes.length).replace(/\B(?=(\d{3})+$)/g, "_");
	return `\t"${path.slice("bin/".length)}": {\n\t\tsize: ${size},\n\t\tsha256: "${sum}",\n\t},`;
});
writeFileSync(
	new URL("../executables.ts", import.meta.url),
	`// Written by scripts/pin-executables.mjs after a release: the speech server's files, as CI built and tried them, for a
// plugin installed from the source, which comes without \`bin/\`. Each is fetched once, after the voices' licence was
// accepted, and runs only when it is the very file named here.

import type { Download } from "./own-process.ts";

/** The \`release\` branch's commit they are in (${subject}). */
const COMMIT = "${commit}";

/** Their length and sha256, by their name (\`executableName\`). */
const FILES: Readonly<Record<string, Omit<Download, "url">>> = {
${rows.join("\n")}
};

/** Where file \`name\` is fetched and what it must be; none for a system there is no file for. */
export function downloadOf(name: string): Download | undefined {
	const file = Object.hasOwn(FILES, name) ? FILES[name] : undefined;
	return file && { url: \`https://raw.githubusercontent.com/duylvh/pi-roam-voice/\${COMMIT}/bin/\${name}\`, ...file };
}
`,
);
console.log(`${subject}: ${commit}`);
