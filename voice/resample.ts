// The agent's speech at the sound card's rate, resampled in one go although it comes in pieces. The browser would do it too,
// but takes a straight line between two samples: that adds a noise some 30 dB under the voice, as long as it speaks.
//
// A windowed sinc (Kaiser), its values made once for each place between two samples. What it needs of a piece's end waits
// for the next one: `REACH` samples, a millisecond.

/** Samples on each side of a place that it is made of. */
const REACH = 24;
/** How much of the band stays, and how deep what lies beyond is (Kaiser's beta: some 90 dB). */
const BAND = 0.94;
const BETA = 9;

function greatest(a: number, b: number): number {
	return b === 0 ? a : greatest(b, a % b);
}

/** The Bessel function of the window. */
function bessel(x: number): number {
	let [sum, term] = [1, 1];
	for (let k = 1; term > sum * 1e-12; k++) {
		term *= (x / (2 * k)) ** 2;
		sum += term;
	}
	return sum;
}

export class Resampler {
	/** `up` samples come of `down`. */
	readonly #up: number;
	readonly #down: number;
	/** For each of `up` places between two samples, `2 * REACH` weights. */
	readonly #weights: Float32Array;
	/** What is still needed of what came, the first `REACH` before the next place. */
	#kept = new Float32Array(REACH);
	/** The next place, in `1 / up` samples after `#kept`'s sample `REACH`. */
	#place = 0;

	constructor(from: number, to: number) {
		const common = greatest(from, to);
		this.#up = to / common;
		this.#down = from / common;
		const band = BAND * Math.min(1, to / from);
		this.#weights = new Float32Array(this.#up * 2 * REACH);
		for (let place = 0; place < this.#up; place++) {
			let sum = 0;
			const row = this.#weights.subarray(place * 2 * REACH, (place + 1) * 2 * REACH);
			for (let n = 0; n < 2 * REACH; n++) {
				const x = n - REACH - place / this.#up;
				const window = bessel(BETA * Math.sqrt(Math.max(0, 1 - (x / REACH) ** 2))) / bessel(BETA);
				row[n] = (x === 0 ? band : Math.sin(Math.PI * band * x) / (Math.PI * x)) * window;
				sum += row[n]!;
			}
			for (let n = 0; n < 2 * REACH; n++) row[n]! /= sum;
		}
	}

	/** What can be made with `samples`; `last`: all of it, what comes next begins anew. */
	push(samples: Float32Array, last = false): Float32Array<ArrayBuffer> {
		const all = new Float32Array(this.#kept.length + samples.length + (last ? REACH - 1 : 0));
		all.set(this.#kept);
		all.set(samples, this.#kept.length);
		// A place at sample `at` needs those from `at - REACH` to `at + REACH - 1`.
		const places = Math.max(0, (all.length - 2 * REACH + 1) * this.#up - this.#place);
		const out = new Float32Array(Math.ceil(places / this.#down));
		let place = this.#place;
		for (let n = 0; n < out.length; n++, place += this.#down) {
			const at = Math.floor(place / this.#up);
			const row = (place % this.#up) * 2 * REACH;
			let sum = 0;
			for (let k = 0; k < 2 * REACH; k++) sum += all[at + k]! * this.#weights[row + k]!;
			out[n] = sum;
		}
		const gone = Math.floor(place / this.#up);
		this.#kept = last ? new Float32Array(REACH) : all.slice(gone);
		this.#place = last ? 0 : place - gone * this.#up;
		return out;
	}
}
