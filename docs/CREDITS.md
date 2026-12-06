# Credits

- Evaluation data, used for measurements only; no video of them is
  redistributed. DiDeMo: Hendricks et al., *Localizing Moments in Video with
  Natural Language*, ICCV 2017. Charades-STA: Gao et al., *TALL*, ICCV 2017, on
  Charades: Sigurdsson et al., ECCV 2016. YouCook2: Zhou et al., *Towards
  Automatic Learning of Procedures from Web Instructional Videos*, AAAI 2018.
  UnAV-100: Geng et al., *Dense-Localizing Audio-Visual Events in Untrimmed
  Videos*, CVPR 2023 (CC BY-NC-SA 4.0).
- SigLIP 2: Tschannen et al., 2025. The weights are Google's, under the Apache
  2.0 licence. whenframe downloads the ONNX conversions published on the
  Hugging Face Hub by onnx-community (B/16, and B/32 for libraries built in the
  economy and precision modes of earlier versions) and by Immich (So400m, for
  those built in their large mode); these conversions state no licence of
  their own. B/16's text tower comes with its weights compressed to 8 bits, as
  whenframe's release models-2 publishes it, with a NOTICE of what was changed
  ([models/text-int8](https://github.com/qthullie/whenframe/tree/main/models/text-int8)).
- Perception Encoder's PE core B/16: Bolya et al., *Perception Encoder*,
  2025. The weights are Meta's, under the Apache 2.0 licence.
  whenframe downloads timm's tokenizer, its image tower as whenframe's release
  models-1 publishes it, exported again from timm's weights, unchanged, with
  Meta's licence and a NOTICE of what was changed in how it is written
  ([models/pe-core-b16](https://github.com/qthullie/whenframe/tree/main/models/pe-core-b16)),
  and onnx-community's conversion of its text tower with its weights
  compressed to 8 bits, as the release models-2 publishes it
  ([models/text-int8](https://github.com/qthullie/whenframe/tree/main/models/text-int8)).
- Perception Encoder's PE core L/14 (`--model large`): same paper and the same
  licence. whenframe downloads timm's tokenizer and both towers as whenframe's
  release models-3 publishes them, exported from timm's weights
  (PE-Core-L-14-336) with the image tower read at 224 pixels and the text
  tower's weights compressed to 8 bits, with Meta's licence and a NOTICE of
  what was changed
  ([models/pe-core-l14-224](https://github.com/qthullie/whenframe/tree/main/models/pe-core-l14-224)).
- Perception Encoder's PE core S/16 (`--model small`, and the demo site's
  search in the browser): same paper and the same licence. whenframe
  downloads timm's tokenizer and both towers as whenframe's release models-4
  publishes them, exported from timm's weights (PE-Core-S-16-384) with the
  image tower read at 240 pixels and both towers' weights compressed to 8
  bits, with the text tower again in ONNX for a browser, Meta's licence and
  a NOTICE of what was changed
  ([models/pe-core-s16-240](https://github.com/qthullie/whenframe/tree/main/models/pe-core-s16-240)).
- CLAP (`--sounds`): Wu et al., *Large-scale Contrastive Language-Audio
  Pretraining*, ICASSP 2023; LAION's larger_clap_general weights (Apache 2.0),
  in Xenova's ONNX conversion.
- Whisper (`--speech`): Radford et al., *Robust Speech Recognition via
  Large-Scale Weak Supervision*, 2022 (OpenAI, MIT licence), run by
  faster-whisper (SYSTRAN, MIT) on CTranslate2.
- The query banks hold embeddings of DiDeMo training descriptions (BSD 2-Clause);
  see [whenframe/data/NOTICE](https://github.com/qthullie/whenframe/blob/main/whenframe/data/NOTICE).
- whenframe's own models (v3 on SigLIP 2 B/16's frames, v4 on PE core B/16's,
  v6 on PE core L/14's for `--model large`, and the small model's on PE core
  S/16's for `--model small`, taught by v3 and v6) were trained on DiDeMo's training videos (Flickr,
  Creative Commons licences, some non-commercial) with TEMPO-HL's sentences
  (Hendricks et al., EMNLP 2018, BSD 2-Clause), MSR-VTT's training clips (Xu
  et al., CVPR 2016; YouTube), Charades-STA's training videos (Charades,
  licensed for non-commercial research by the Allen Institute for AI) and
  YouCook2's training videos (YouTube), all published for research; their
  weights are for research and non-commercial use (same NOTICE).
- Opus-MT (Tiedemann and Thottingal, *OPUS-MT: Building open translation
  services for the World*, EAMT 2020; Helsinki-NLP, Apache 2.0): the tool
  translates descriptions written in French with opus-mt-fr-en, in Xenova's
  ONNX conversion; the benchmark made its French descriptions with
  opus-mt-en-fr.
- The benchmark also measures MobileCLIP-S2 (Apple, research-only licence) and
  describes frames with Florence-2-base (Microsoft, MIT licence); the tool uses
  neither.
- The demo site searches 67 videos and 165 photos that 217 people shared on
  Flickr under CC BY 2.0, from YFCC100M's public copy (Thomee et al., *YFCC100M:
  the new data in multimedia research*, CACM 2016), renamed and made smaller; who
  took each one is on the [site's credits page](https://qthullie.github.io/whenframe/credits.html)
  (`site/library.json`). None is from DiDeMo, a benchmark built on YFCC100M.
  The pictures of `whenframe serve` in the tutorial use Big Buck Bunny, Sintel
  and Tears of Steel, © Blender Foundation, CC BY 3.0.

## Licence

MIT, except the weights of whenframe's own models
(`whenframe/data/temporal-siglip2-base.npz`, `temporal-pe-core-b16.npz`,
`temporal-pe-core-l14-224.npz` and `temporal-pe-core-s16-240.npz`; `--no-temporal` does without them): research and non-commercial use, as the
videos they were trained on.
