// A recording a person picked, as the speech server takes it: whatever sound file their browser reads (WAV, MP3, M4A, …),
// mono at 24 kHz and 16 bits as a WAV file, so nothing on the server has to read other formats. A WAV file that is plain
// already goes as it is: browsers round its samples differently, and the same recording should give the same voice.

/** The rate Qwen voices are made at. */
const RATE = 24_000;

/** How long a recording may be, in seconds; a longer one is used up to its last pause before `ENOUGH`. */
export const SHORTEST = 5;
export const LONGEST = 30;
const ENOUGH = 15;

/** What is left around the speech of a recording made here: close to its first and last sound the voice is best. */
const AROUND = 0.045;

/** The largest file read at all: half an hour of anything sensible is far less. */
const MAX_FILE = 100_000_000;

/** A recording as the speech server takes it, and its length. */
export type Recording = { readonly wav: Uint8Array<ArrayBuffer>; readonly seconds: number };

/** Why a file can't be used: no sound the browser reads, or too short a one (its length without silence). */
export type RecordingTrouble = { readonly kind: "unreadable" } | { readonly kind: "short"; readonly seconds: number };

/** `file` as a recording, or why it can't be used. */
export async function recordingOf(file: Blob): Promise<Recording | RecordingTrouble> {
	let sound: AudioBuffer;
	let bytes: Uint8Array<ArrayBuffer>;
	try {
		if (file.size > MAX_FILE) return { kind: "unreadable" };
		// Decoding takes its buffer away.
		bytes = new Uint8Array(await file.arrayBuffer());
		// A context at the rate wanted: decoding resamples to it.
		sound = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(bytes.slice().buffer);
	} catch {
		return { kind: "unreadable" };
	}
	const samples = mixed(Array.from({ length: sound.numberOfChannels }, (_, n) => sound.getChannelData(n)));
	const { start, end } = spoken(samples, RATE);
	const seconds = (end - start) / RATE;
	if (seconds < SHORTEST) return { kind: "short", seconds };
	// As it was picked, but for one that is too long.
	if (sound.duration > LONGEST + 0.5) return { wav: wavOf(samples.subarray(start, end)), seconds };
	return { wav: isPlain(bytes) ? bytes : wavOf(samples), seconds: sound.duration };
}

/** What a microphone gave (`samples` at `rate`) as a recording: loud enough, or why it can't be used. */
export async function recordedOf(
	samples: Float32Array<ArrayBuffer>,
	rate: number,
): Promise<Recording | RecordingTrouble> {
	const context = new OfflineAudioContext(1, Math.max(1, Math.ceil((samples.length * RATE) / rate)), RATE);
	const buffer = context.createBuffer(1, Math.max(1, samples.length), rate);
	buffer.copyToChannel(samples, 0);
	const source = context.createBufferSource();
	source.buffer = buffer;
	source.connect(context.destination);
	source.start();
	const sound = (await context.startRendering()).getChannelData(0);
	const { start, end } = spoken(sound, RATE);
	const seconds = (end - start) / RATE;
	if (seconds < SHORTEST) return { kind: "short", seconds };
	const part = sound.slice(start, end);
	// Recorded without the browser's own levelling: a quiet microphone is brought up, never more than ten times.
	const most = part.reduce((peak, sample) => Math.max(peak, Math.abs(sample)), 0);
	const gain = Math.min(10, 0.7 / Math.max(most, 1e-6));
	return { wav: wavOf(gain > 1 ? part.map((sample) => sample * gain) : part), seconds };
}

/** `channels` as one. */
function mixed(channels: readonly Float32Array[]): Float32Array {
	const [first] = channels;
	if (first === undefined || channels.length === 1) return first ?? new Float32Array();
	return first.map((_, n) => channels.reduce((sum, channel) => sum + channel[n]!, 0) / channels.length);
}

/**
 * Where the speech in `samples` starts and ends, `AROUND` left at both ends; where it is longer than `LONGEST`, up to its
 * last pause before `ENOUGH`.
 */
export function spoken(samples: Float32Array, rate: number): { start: number; end: number } {
	const step = Math.round(rate / 50);
	const loud: number[] = [];
	for (let at = 0; at + step <= samples.length; at += step) {
		let sum = 0;
		for (let n = at; n < at + step; n++) sum += samples[n]! ** 2;
		loud.push(Math.sqrt(sum / step));
	}
	const floor = Math.max(0.002, 0.04 * loud.reduce((most, one) => Math.max(most, one), 0));
	const first = loud.findIndex((one) => one > floor);
	if (first < 0) return { start: 0, end: 0 };
	let last = loud.findLastIndex((one) => one > floor);
	if ((last - first) / 50 > LONGEST) {
		// The last quarter of a second without a sound before `ENOUGH`, but not in the first half of it.
		let quiet = 0;
		let cut = first + ENOUGH * 50;
		for (let n = first; n <= first + ENOUGH * 50; n++) {
			quiet = loud[n]! > floor ? 0 : quiet + 1;
			if (quiet >= 12 && n - first > ENOUGH * 25) cut = n - quiet;
		}
		last = cut;
	}
	return {
		start: Math.max(0, first * step - Math.round(AROUND * rate)),
		end: Math.min(samples.length, (last + 1) * step + Math.round(AROUND * rate)),
	};
}

/** Whether `bytes` are a WAV file of one channel, 16 bits and at most 48 kHz. */
export function isPlain(bytes: Uint8Array): boolean {
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const name = (at: number) => String.fromCharCode(...bytes.subarray(at, at + 4));
	if (name(0) !== "RIFF" || name(8) !== "WAVE") return false;
	for (let at = 12; at + 24 <= bytes.byteLength; at += 8 + view.getUint32(at + 4, true) + (bytes[at + 4]! % 2))
		if (name(at) === "fmt ")
			return (
				view.getUint16(at + 8, true) === 1 &&
				view.getUint16(at + 10, true) === 1 &&
				view.getUint32(at + 12, true) <= 48_000 &&
				view.getUint16(at + 22, true) === 16
			);
	return false;
}

/** `samples` as a WAV file of one channel and 16 bits at `RATE`. */
export function wavOf(samples: Float32Array): Uint8Array<ArrayBuffer> {
	const { length } = samples;
	const bytes = new Uint8Array(44 + length * 2);
	const view = new DataView(bytes.buffer);
	const text = (at: number, words: string) => {
		for (let n = 0; n < words.length; n++) view.setUint8(at + n, words.charCodeAt(n));
	};
	text(0, "RIFF");
	view.setUint32(4, 36 + length * 2, true);
	text(8, "WAVEfmt ");
	view.setUint32(16, 16, true);
	view.setUint16(20, 1, true);
	view.setUint16(22, 1, true);
	view.setUint32(24, RATE, true);
	view.setUint32(28, RATE * 2, true);
	view.setUint16(32, 2, true);
	view.setUint16(34, 16, true);
	text(36, "data");
	view.setUint32(40, length * 2, true);
	for (let n = 0; n < length; n++) {
		view.setInt16(44 + n * 2, Math.max(-32768, Math.min(32767, Math.round(samples[n]! * 32768))), true);
	}
	return bytes;
}

/** `bytes` in base64. */
export function base64Of(bytes: Uint8Array): string {
	let text = "";
	// In parts: a call takes only so many arguments.
	for (let at = 0; at < bytes.length; at += 32_768) text += String.fromCharCode(...bytes.subarray(at, at + 32_768));
	return btoa(text);
}
