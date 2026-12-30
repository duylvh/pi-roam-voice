// Written by scripts/pin-executables.mjs after a release: the speech server's files, as CI built and tried them, for a
// plugin installed from the source, which comes without `bin/`. Each is fetched once, after the voices' licence was
// accepted, and runs only when it is the very file named here.

import type { Download } from "./own-process.ts";

/** The `release` branch's commit they are in (v0.2.1-tinyasr.1, from 49f9486ceecd97cf56499a8229d96abc40326f50). */
const COMMIT = "43592565bdebee03a671ba301cd2f431bba72afe";

/** Their length and sha256, by their name (`executableName`). */
const FILES: Readonly<Record<string, Omit<Download, "url">>> = {
	"pi-speech-darwin-arm64": {
		size: 5_909_776,
		sha256: "e5cb1da94de60c392a3669663a44b91f9fc33811f96aaeb1003b8564f4adb642",
	},
	"pi-speech-darwin-x64": {
		size: 6_609_216,
		sha256: "9e27f27320cc99a2b5dc4d83aa33e5ecf88893d3fe5fe0c7ced657424c60e52d",
	},
	"pi-speech-linux-arm64": {
		size: 6_034_992,
		sha256: "a0bd0c4f5e2bb3d5c91aabccc4df3ca80628e3a87aa86d278e40665aa3c21f2a",
	},
	"pi-speech-linux-x64": {
		size: 7_153_736,
		sha256: "7a430a2363efad3b82b2b2468b0cd3ed9de047f23fbe37ab7d98f72a4d1f22a2",
	},
	"pi-speech-windows-arm64.exe": {
		size: 6_531_584,
		sha256: "1f14ca68d748a705723863fcffe4e924eab453bcb456e78ede949fa42bf7f981",
	},
	"pi-speech-windows-x64.exe": {
		size: 7_676_416,
		sha256: "56cb160fddc860ba1fa5ccb29343a9770d80c0494a8909caca1f55ef4a6ff08b",
	},
};

/** Where file `name` is fetched and what it must be; none for a system there is no file for. */
export function downloadOf(name: string): Download | undefined {
	const file = Object.hasOwn(FILES, name) ? FILES[name] : undefined;
	return file && { url: `https://raw.githubusercontent.com/duylvh/pi-roam-voice/${COMMIT}/bin/${name}`, ...file };
}
