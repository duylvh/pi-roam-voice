// The microphone while a voice is recorded: its samples as they are, without the browser's echo and noise filters, which
// would be heard in the voice, and how loud it is now.

/** Recorded on after Stop, in milliseconds: a tap comes with the last word. */
const AFTER_MS = 250;

export type Capture = {
	/** How loud it is, 0 to 1. */
	level(): number;
	/** Seconds so far. */
	seconds(): number;
	/** Ends it, a moment later: all of it, and its rate. */
	stop(): Promise<{ readonly samples: Float32Array<ArrayBuffer>; readonly rate: number }>;
	/** Ends it now; nothing is kept. */
	drop(): void;
};

/** Starts recording; call in a tap. Refused as `getUserMedia` refuses. */
export async function capture(): Promise<Capture> {
	const context = new AudioContext();
	let stream: MediaStream;
	try {
		stream = await navigator.mediaDevices.getUserMedia({
			audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
		});
		await context.resume();
	} catch (error) {
		void context.close();
		throw error;
	}
	const source = context.createMediaStreamSource(stream);
	const tap = context.createScriptProcessor(4096, 1, 1);
	const chunks: Float32Array[] = [];
	let count = 0;
	let level = 0;
	tap.onaudioprocess = ({ inputBuffer }) => {
		const samples = inputBuffer.getChannelData(0).slice();
		chunks.push(samples);
		count += samples.length;
		const rms = Math.sqrt(samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length);
		// As an ear hears it: 60 dB from nothing to full.
		level = Math.max(0, Math.min(1, 1 + Math.log10(Math.max(rms * 3, 1e-6)) / 3));
	};
	source.connect(tap);
	// Without a way out it isn't called; it lets nothing through.
	tap.connect(context.destination);
	const drop = () => {
		tap.onaudioprocess = null;
		for (const track of stream.getTracks()) track.stop();
		void context.close().catch(() => {});
	};
	return {
		level: () => level,
		seconds: () => count / context.sampleRate,
		stop: async () => {
			await new Promise((resolve) => setTimeout(resolve, AFTER_MS));
			drop();
			const samples = new Float32Array(count);
			let at = 0;
			for (const chunk of chunks) {
				samples.set(chunk, at);
				at += chunk.length;
			}
			return { samples, rate: context.sampleRate };
		},
		drop,
	};
}
