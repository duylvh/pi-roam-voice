//! Speech to text in one chosen language: TinyASR, with a language pack of some 35 MB per language or group of them.
//! A pack is downloaded when somebody first speaks its language, so none of this is in `MODELS`.

use crate::pool::pool;
use crate::{ModelFile, Said, Stt};
use anyhow::{anyhow, Context, Result};
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// A language somebody may speak to TinyASR.
pub struct Spoken {
    pub id: &'static str,
    /// Its own name.
    pub name: &'static str,
    /// What its pack calls it.
    code: &'static str,
    pack: &'static ModelFile,
}

impl Spoken {
    /// The files `load` reads.
    pub fn files(&self) -> [&'static ModelFile; 2] {
        [self.pack, &VAD]
    }
}

struct Tiny {
    models: tinyasr::Models,
    code: &'static str,
}

/// Loads the recognizer of `spoken` from `dir`, which has its `files`.
pub fn load(dir: &Path, spoken: &Spoken) -> Result<Box<dyn Stt>> {
    let (asr, vad) = (unzipped(dir, spoken.pack)?, unzipped(dir, &VAD)?);
    let mut models = tinyasr::Models::load(tinyasr::Files { asr: &asr, vad: &vad }).map_err(|why| anyhow!("{}: {why}", spoken.pack.path))?;
    models.set_parallel_for(pool().threads, |tasks, task| pool().run(tasks, task));
    Ok(Box::new(Tiny { models, code: spoken.code }))
}

fn unzipped(dir: &Path, file: &ModelFile) -> Result<Vec<u8>> {
    let mut out = vec![];
    let zipped = std::fs::File::open(dir.join(file.path)).with_context(|| file.path)?;
    flate2::read::GzDecoder::new(zipped).read_to_end(&mut out).with_context(|| file.path)?;
    Ok(out)
}

impl Stt for Tiny {
    fn hear(&self, samples: &[f32], stop: &AtomicBool) -> Result<Option<Said>> {
        let _awake = pool().session();
        let mut pieces = tinyasr::Transcription::new(&self.models, self.code, tinyasr::DEFAULT_BEAM).map_err(|why| anyhow!(why))?;
        pieces.push(samples);
        pieces.finish();
        let mut text = String::new();
        loop {
            if stop.load(Relaxed) {
                return Ok(None);
            }
            let Some(words) = pieces.next() else { break };
            for word in words {
                if !word.join {
                    text.push(' ');
                }
                text.push_str(&word.text);
            }
        }
        // Its guess that the speaker was cut off: the pause that ended the utterance decides that.
        let text = text.trim().trim_end_matches("...").to_string();
        // It does not say how sure it is: whether a word is a cough is the detector's to say.
        Ok(Some(Said { text, sure: 1.0, least: 1.0 }))
    }

    fn transcribe(&self, samples: &[f32], stop: &AtomicBool) -> Result<Option<String>> {
        Ok(self.hear(samples, stop)?.map(|said| said.text))
    }
}

macro_rules! file {
    ($name:literal, $size:literal, $sha256:literal) => {
        ModelFile { path: concat!("tinyasr/", $name), size: $size, sha256: $sha256,
            url: concat!("https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/", $name) }
    };
}

/// Where speech is, as TinyASR hears it.
static VAD: ModelFile = file!("silero_vad.onnx.gz", 1936861, "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13");

static AM: ModelFile = file!("am.tzf.gz", 36730123, "51a75b6df8bdc1b1d220015c5a9849499dfe63b8e1c59b7e9d4fa5777f6bb827");
static AR: ModelFile = file!("ar.tzf.gz", 31288180, "ab77dcb6a17fd2b4b0d0ecf1534f6b1147ab28dbabcd6e5a4c4340bdd5eeb4e3");
static BE: ModelFile = file!("be.tzf.gz", 36771925, "550c75a2e67f7d9a8f9a294a30d174ea3d4e6823035ce7905581f034c406f744");
static BG_SR_HR_BS_SL_MK: ModelFile = file!("bg-sr-hr-bs-sl-mk.tzf.gz", 36792910, "5a0818f88129b4ca15a6e5684901329a056661d9b8b8025d69ac8bb242d9d189");
static BN: ModelFile = file!("bn.tzf.gz", 35834382, "acf676cdf33b97072f83224a5af7af105f1a4d86d7e448b6a4afc5d387cba791");
static EL: ModelFile = file!("el.tzf.gz", 35845004, "d3f8672c1908d2bcc34c92ee33b32ea89deea0c0e94559b923d5b4a7f3cc2361");
static EN_ES_IT_PT: ModelFile = file!("en-es-it-pt.tzf.gz", 32201841, "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20");
static EN_KM: ModelFile = file!("en-km.tzf.gz", 30127841, "3c967ecf85208ef859f8610084df306b844f01a82f072aeda1413f960774d590");
static EN_RU_UK: ModelFile = file!("en-ru-uk.tzf.gz", 33400935, "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53");
static FA: ModelFile = file!("fa.tzf.gz", 35815690, "88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f");
static FR_DE: ModelFile = file!("fr-de.tzf.gz", 32274593, "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226");
static GU_BN_PA_SI_OR_AS: ModelFile = file!("gu-bn-pa-si-or-as.tzf.gz", 38290793, "5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d");
static HE: ModelFile = file!("he.tzf.gz", 37799563, "dcda824d137c690816796803af6dfccaab82beb3a1d9387e446803b12aa2d365");
static HI_MR_UR: ModelFile = file!("hi-mr-ur.tzf.gz", 31845582, "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed");
static HU_FI_ET: ModelFile = file!("hu-fi-et.tzf.gz", 37774766, "1a9748a89206e1dd0d34111d36e9c26e6ce81118da9258287601adcaaebca353");
static ID_MS: ModelFile = file!("id-ms.tzf.gz", 31307736, "5f4dc3a9a59b4ffbac3dfcef3cbd487c1859cb3967f38c1400e7a85230ae7eac");
static JA: ModelFile = file!("ja.tzf.gz", 38764152, "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7");
static KA_HY: ModelFile = file!("ka-hy.tzf.gz", 36813389, "28977ea8f4dae34968e1bc8f717dc8c34773fdbad97e5991c4fa369e22e5d73b");
static KK_KY: ModelFile = file!("kk-ky.tzf.gz", 37766858, "9af0bc3bb49824d7c5e02a9f81118b19d5d8984af75479a8ab18e8e0ccc7bd12");
static KO: ModelFile = file!("ko.tzf.gz", 37771646, "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0");
static KU: ModelFile = file!("ku.tzf.gz", 36787158, "142e1985f19571e75761fecd7d40d27d67f6c21090e4245cdebbb28205b08ae8");
static LT_LV: ModelFile = file!("lt-lv.tzf.gz", 36807639, "908d833e27a77289c20ff114b9567e45836d33eb7b79af037df649906b7d6991");
static MN: ModelFile = file!("mn.tzf.gz", 36715471, "4ad0c074a4996f2e7de27a96504b5967fb53dc218b1c701c7c7b34d87f50f295");
static MY: ModelFile = file!("my.tzf.gz", 35838550, "d0deec7b8c745e5f66424c3b98e745d300b0c5f881372a040216dfcbdffda7ce");
static NL_SV_NO_DA_IS_AF: ModelFile = file!("nl-sv-no-da-is-af.tzf.gz", 38278216, "f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234");
static PL_CS_SK: ModelFile = file!("pl-cs-sk.tzf.gz", 31813763, "66ecf9a7b787e9dc77e8b1eb56357e38f309101ea8c531825b34961f8da891fd");
static RO_SQ: ModelFile = file!("ro-sq.tzf.gz", 36809390, "3ded1e7a2330cf38ebabbf1521d90f91ab6f3c32fbf01be009910fc190546d91");
static TA_TE_KN_ML: ModelFile = file!("ta-te-kn-ml.tzf.gz", 38749394, "650a602c38c3472f0edc7aed79419fa059dc1b8887dc2e49e2333503add04853");
static TG: ModelFile = file!("tg.tzf.gz", 36742394, "362f72d70df36b7c7dfeb78b440165d2c3035468dcb39eed0997aa371ebe2f69");
static TH_LO: ModelFile = file!("th-lo.tzf.gz", 36804870, "0293cfe94a3a344c308365e348570427d6436f7bcc737da961d69eedc4c2b7d8");
static TK: ModelFile = file!("tk.tzf.gz", 36778359, "17c8a03f92f6a80f3d20536fea81b685b8fe801f7b2226c767cf0f27fb27c967");
static TR_AZ: ModelFile = file!("tr-az.tzf.gz", 31313496, "8c24de3262e4615cb0734a32be7ebf9e48eaddf60d9a9bfd4f95d16bb0691a78");
static TT_BA: ModelFile = file!("tt-ba.tzf.gz", 37754681, "3417ec872ce7cd9fff0935534a01d788d05b66d5c3e1b6c84f2b46d020442052");
static UZ: ModelFile = file!("uz.tzf.gz", 34192838, "28593eb4d94907077162a508c3953913e25ee1ae7e1c49888812e86e4a955546");
static VI: ModelFile = file!("vi.tzf.gz", 36794068, "57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe");
static YUE: ModelFile = file!("yue.tzf.gz", 39728127, "8e7cce5aed5c546930259bb7f0eb5073b72194c2a403775b5b30e00c32fec29e");
static ZH: ModelFile = file!("zh.tzf.gz", 37248428, "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59");

/// The languages, by their code. Where two packs have one, the one TinyASR's own benchmark uses.
pub static SPOKEN: &[Spoken] = &[
    Spoken { id: "af", name: "Afrikaans", code: "af", pack: &NL_SV_NO_DA_IS_AF },
    Spoken { id: "am", name: "አማርኛ", code: "am", pack: &AM },
    Spoken { id: "ar", name: "العربية", code: "ar", pack: &AR },
    Spoken { id: "as", name: "অসমীয়া", code: "as", pack: &GU_BN_PA_SI_OR_AS },
    Spoken { id: "az", name: "Azərbaycanca", code: "az", pack: &TR_AZ },
    Spoken { id: "ba", name: "Башҡортса", code: "ba", pack: &TT_BA },
    Spoken { id: "be", name: "Беларуская", code: "be", pack: &BE },
    Spoken { id: "bg", name: "Български", code: "bg", pack: &BG_SR_HR_BS_SL_MK },
    Spoken { id: "bn", name: "বাংলা", code: "bn", pack: &BN },
    Spoken { id: "bs", name: "Bosanski", code: "bs", pack: &BG_SR_HR_BS_SL_MK },
    Spoken { id: "ckb", name: "کوردی (سۆرانی)", code: "ku-Sorani", pack: &KU },
    Spoken { id: "cs", name: "Čeština", code: "cs", pack: &PL_CS_SK },
    Spoken { id: "da", name: "Dansk", code: "da", pack: &NL_SV_NO_DA_IS_AF },
    Spoken { id: "de", name: "Deutsch", code: "de", pack: &FR_DE },
    Spoken { id: "el", name: "Ελληνικά", code: "el", pack: &EL },
    Spoken { id: "en", name: "English", code: "en", pack: &EN_RU_UK },
    Spoken { id: "es", name: "Español", code: "es", pack: &EN_ES_IT_PT },
    Spoken { id: "et", name: "Eesti", code: "et", pack: &HU_FI_ET },
    Spoken { id: "fa", name: "فارسی", code: "fa", pack: &FA },
    Spoken { id: "fi", name: "Suomi", code: "fi", pack: &HU_FI_ET },
    Spoken { id: "fr", name: "Français", code: "fr", pack: &FR_DE },
    Spoken { id: "gu", name: "ગુજરાતી", code: "gu", pack: &GU_BN_PA_SI_OR_AS },
    Spoken { id: "he", name: "עברית", code: "he", pack: &HE },
    Spoken { id: "hi", name: "हिन्दी", code: "hi", pack: &HI_MR_UR },
    Spoken { id: "hr", name: "Hrvatski", code: "hr", pack: &BG_SR_HR_BS_SL_MK },
    Spoken { id: "hu", name: "Magyar", code: "hu", pack: &HU_FI_ET },
    Spoken { id: "hy", name: "Հայերեն", code: "hy", pack: &KA_HY },
    Spoken { id: "id", name: "Bahasa Indonesia", code: "id", pack: &ID_MS },
    Spoken { id: "is", name: "Íslenska", code: "is", pack: &NL_SV_NO_DA_IS_AF },
    Spoken { id: "it", name: "Italiano", code: "it", pack: &EN_ES_IT_PT },
    Spoken { id: "ja", name: "日本語", code: "ja", pack: &JA },
    Spoken { id: "ka", name: "ქართული", code: "ka", pack: &KA_HY },
    Spoken { id: "kk", name: "Қазақша", code: "kk", pack: &KK_KY },
    Spoken { id: "km", name: "ខ្មែរ", code: "km", pack: &EN_KM },
    Spoken { id: "kn", name: "ಕನ್ನಡ", code: "kn", pack: &TA_TE_KN_ML },
    Spoken { id: "ko", name: "한국어", code: "ko", pack: &KO },
    Spoken { id: "ku", name: "Kurdî (Kurmancî)", code: "ku-Kurmanji", pack: &KU },
    Spoken { id: "ky", name: "Кыргызча", code: "ky", pack: &KK_KY },
    Spoken { id: "lo", name: "ລາວ", code: "lo", pack: &TH_LO },
    Spoken { id: "lt", name: "Lietuvių", code: "lt", pack: &LT_LV },
    Spoken { id: "lv", name: "Latviešu", code: "lv", pack: &LT_LV },
    Spoken { id: "mk", name: "Македонски", code: "mk", pack: &BG_SR_HR_BS_SL_MK },
    Spoken { id: "ml", name: "മലയാളം", code: "ml", pack: &TA_TE_KN_ML },
    Spoken { id: "mn", name: "Монгол", code: "mn", pack: &MN },
    Spoken { id: "mr", name: "मराठी", code: "mr", pack: &HI_MR_UR },
    Spoken { id: "ms", name: "Bahasa Melayu", code: "ms", pack: &ID_MS },
    Spoken { id: "my", name: "မြန်မာ", code: "my", pack: &MY },
    Spoken { id: "nb", name: "Norsk (bokmål)", code: "no-Bokmål", pack: &NL_SV_NO_DA_IS_AF },
    Spoken { id: "nl", name: "Nederlands", code: "nl", pack: &NL_SV_NO_DA_IS_AF },
    Spoken { id: "nn", name: "Norsk (nynorsk)", code: "no-Nynorsk", pack: &NL_SV_NO_DA_IS_AF },
    Spoken { id: "or", name: "ଓଡ଼ିଆ", code: "or", pack: &GU_BN_PA_SI_OR_AS },
    Spoken { id: "pa", name: "ਪੰਜਾਬੀ", code: "pa", pack: &GU_BN_PA_SI_OR_AS },
    Spoken { id: "pl", name: "Polski", code: "pl", pack: &PL_CS_SK },
    Spoken { id: "pt", name: "Português", code: "pt", pack: &EN_ES_IT_PT },
    Spoken { id: "ro", name: "Română", code: "ro", pack: &RO_SQ },
    Spoken { id: "ru", name: "Русский", code: "ru", pack: &EN_RU_UK },
    Spoken { id: "si", name: "සිංහල", code: "si", pack: &GU_BN_PA_SI_OR_AS },
    Spoken { id: "sk", name: "Slovenčina", code: "sk", pack: &PL_CS_SK },
    Spoken { id: "sl", name: "Slovenščina", code: "sl", pack: &BG_SR_HR_BS_SL_MK },
    Spoken { id: "sq", name: "Shqip", code: "sq", pack: &RO_SQ },
    Spoken { id: "sr", name: "Српски", code: "sr", pack: &BG_SR_HR_BS_SL_MK },
    Spoken { id: "sr-Latn", name: "Srpski", code: "sr_latn", pack: &BG_SR_HR_BS_SL_MK },
    Spoken { id: "sv", name: "Svenska", code: "sv", pack: &NL_SV_NO_DA_IS_AF },
    Spoken { id: "ta", name: "தமிழ்", code: "ta", pack: &TA_TE_KN_ML },
    Spoken { id: "te", name: "తెలుగు", code: "te", pack: &TA_TE_KN_ML },
    Spoken { id: "tg", name: "Тоҷикӣ", code: "tg", pack: &TG },
    Spoken { id: "th", name: "ไทย", code: "th", pack: &TH_LO },
    Spoken { id: "tk", name: "Türkmençe", code: "tk", pack: &TK },
    Spoken { id: "tr", name: "Türkçe", code: "tr", pack: &TR_AZ },
    Spoken { id: "tt", name: "Татарча", code: "tt", pack: &TT_BA },
    Spoken { id: "uk", name: "Українська", code: "uk", pack: &EN_RU_UK },
    Spoken { id: "ur", name: "اردو", code: "ur", pack: &HI_MR_UR },
    Spoken { id: "uz-Cyrl", name: "Ўзбекча", code: "uz-Cyrl", pack: &UZ },
    Spoken { id: "uz-Latn", name: "Oʻzbekcha", code: "uz-Latn", pack: &UZ },
    Spoken { id: "vi", name: "Tiếng Việt", code: "vi", pack: &VI },
    Spoken { id: "yue", name: "粵語", code: "yue", pack: &YUE },
    Spoken { id: "zh-Hans", name: "简体中文", code: "zh-Hans", pack: &ZH },
    Spoken { id: "zh-Hant", name: "繁體中文", code: "zh-Hant", pack: &ZH },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_are_named_once() {
        let mut ids: Vec<_> = SPOKEN.iter().map(|spoken| spoken.id).collect();
        ids.dedup();
        assert_eq!(ids.len(), SPOKEN.len());
    }

    /// `PI_SPEECH_TINYASR`: a model folder with every pack.
    #[test]
    #[ignore]
    fn every_pack_has_its_languages() {
        needs!("PI_SPEECH_TINYASR");
        let dir = std::path::PathBuf::from(std::env::var("PI_SPEECH_TINYASR").unwrap());
        for spoken in SPOKEN {
            let stt = load(&dir, spoken).unwrap();
            let text = stt.transcribe(&[0.0; 16_000], &false.into()).unwrap_or_else(|why| panic!("{}: {why}", spoken.id));
            assert_eq!(text.as_deref(), Some(""), "{}", spoken.id);
            assert_eq!(stt.transcribe(&[0.0; 16_000], &true.into()).unwrap(), None);
        }
    }
}
