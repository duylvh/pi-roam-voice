// What a person reads aloud to record a voice: some 12 seconds, everyday words, a question and a list among them, so that
// the voice has heard itself rise and fall. By the languages Qwen speaks.

export const READ_ALOUD: Readonly<Record<string, string>> = {
	en: "Good morning! I just made coffee, and the sun is coming through the window. Do you want to hear what I have planned today? First a walk, then a long lunch, and in the evening a good book.",
	de: "Guten Morgen! Ich habe gerade Kaffee gemacht, und die Sonne scheint durchs Fenster. Willst du hören, was ich heute vorhabe? Erst ein Spaziergang, dann ein langes Mittagessen und am Abend ein gutes Buch.",
	es: "¡Buenos días! Acabo de hacer café y el sol entra por la ventana. ¿Quieres saber qué voy a hacer hoy? Primero un paseo, luego una comida larga y por la noche un buen libro.",
	fr: "Bonjour ! Je viens de faire du café et le soleil entre par la fenêtre. Tu veux savoir ce que je fais aujourd'hui ? D'abord une promenade, puis un long déjeuner, et le soir un bon livre.",
	it: "Buongiorno! Ho appena fatto il caffè e il sole entra dalla finestra. Vuoi sapere che cosa faccio oggi? Prima una passeggiata, poi un lungo pranzo e la sera un buon libro.",
	pt: "Bom dia! Acabei de fazer café e o sol entra pela janela. Queres saber o que vou fazer hoje? Primeiro um passeio, depois um almoço demorado e à noite um bom livro.",
	ru: "Доброе утро! Я только что сварил кофе, и солнце светит в окно. Хочешь узнать, что я сегодня делаю? Сначала прогулка, потом долгий обед, а вечером хорошая книга.",
	ja: "おはようございます。今コーヒーをいれたところで、窓から日が差しています。今日の予定を聞きたいですか？まず散歩をして、それからゆっくりお昼を食べて、夜は本を読みます。",
	ko: "좋은 아침이에요! 방금 커피를 내렸고, 창문으로 햇살이 들어와요. 오늘 제가 뭘 할지 궁금하세요? 먼저 산책을 하고, 점심을 천천히 먹고, 저녁에는 좋은 책을 읽을 거예요.",
	zh: "早上好！我刚煮好咖啡，阳光正从窗户照进来。你想知道我今天要做什么吗？先去散步，然后慢慢吃一顿午饭，晚上再读一本好书。",
};

const wordsOf = (text: string) =>
	text
		.toLowerCase()
		.normalize("NFKC")
		.replace(/[^\p{L}\p{N}\s]/gu, " ")
		.split(/\s+/)
		.filter((word) => word !== "");

/** What was said: `read`, when `heard` is about that (recognition mishears a word, and guesses the punctuation). */
export function saidOf(read: string, heard: string): string {
	const said = wordsOf(heard);
	if (said.length === 0) return read;
	const expected = wordsOf(read);
	// Without spaces between words (Chinese, Japanese) they are compared by character.
	const [a, b] = expected.length < 8 ? [[...expected.join("")], [...said.join("")]] : [expected, said];
	const left = new Map<string, number>();
	for (const word of a) left.set(word, (left.get(word) ?? 0) + 1);
	let same = 0;
	for (const word of b) {
		const count = left.get(word) ?? 0;
		if (count === 0) continue;
		left.set(word, count - 1);
		same++;
	}
	return same >= 0.8 * Math.max(a.length, b.length) ? read : heard;
}
