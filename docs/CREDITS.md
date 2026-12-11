# Credits

## The model

- Perception Encoder's PE core S/16: Bolya et al., *Perception Encoder*, 2025.
  The weights are Meta's, under the Apache 2.0 licence. whenframe downloads
  timm's tokenizer (PE-Core-S-16-384, at a fixed revision) and both towers
  from whenframe's releases:
  - the text tower from
    [models-4](https://github.com/qthullie/whenframe/releases/tag/models-4),
    exported from timm's weights with its weights compressed to 8 bits;
  - the image tower from
    [models-5](https://github.com/qthullie/whenframe/releases/tag/models-5),
    trained further by whenframe, read at 240 pixels, with its weights
    compressed to 8 bits.

  Both come with Meta's licence and a NOTICE of what was changed.
- The image tower was trained on the 1,980 videos of DiDeMo whose authors
  published them on Flickr under CC BY or CC BY-SA. Each author is credited in
  `pe-core-s16-240-open-CREDITS.json` in the release, and no video is
  redistributed. It was trained with their descriptions:
  - DiDeMo: Hendricks et al., *Localizing Moments in Video with Natural
    Language*, ICCV 2017, BSD 2-Clause;
  - TEMPO-HL: Hendricks et al., EMNLP 2018, BSD 2-Clause.

  Its teacher was PE core L/14 (Meta, Apache 2.0).
- The order head (`pe-core-s16-240-open-order.npz`, models-5) is whenframe's
  own work. It learnt from the same videos: from the moments that their DiDeMo
  and TEMPO descriptions mark, and from descriptions of their three-second
  clips written by Qwen3-VL-2B-Instruct (Alibaba Cloud, Apache 2.0).
- The query bank holds the text tower's embeddings of DiDeMo training
  descriptions (BSD 2-Clause); see
  [whenframe/data/NOTICE](https://github.com/qthullie/whenframe/blob/main/whenframe/data/NOTICE).

## Optional models

- CLAP (`--sounds`): Wu et al., *Large-scale Contrastive Language-Audio
  Pretraining*, ICASSP 2023. whenframe uses LAION's larger_clap_general
  weights (Apache 2.0), in Xenova's ONNX conversion.
- Whisper (`--speech`): Radford et al., *Robust Speech Recognition via
  Large-Scale Weak Supervision*, 2022 (OpenAI, MIT licence). It runs through
  faster-whisper (SYSTRAN, MIT) on CTranslate2.
- Opus-MT (Tiedemann and Thottingal, *OPUS-MT: Building open translation
  services for the World*, EAMT 2020; Helsinki-NLP, Apache 2.0): descriptions
  written in French are translated with opus-mt-fr-en, in Xenova's ONNX
  conversion.

## Measurements

Charades-STA, YouCook2 and UnAV-100 were used for measurements only, on their
tuning and test videos, as were DiDeMo's tuning and test videos. No video of
them is redistributed:

- Charades-STA: Gao et al., *TALL*, ICCV 2017, on Charades: Sigurdsson et al.,
  ECCV 2016;
- YouCook2: Zhou et al., AAAI 2018;
- UnAV-100: Geng et al., CVPR 2023.

## The demo site

- The site searches 67 videos and 165 photos that 217 people shared on Flickr
  under CC BY 2.0. They come from YFCC100M's public copy (Thomee et al., CACM
  2016), renamed and made smaller. Who took each one is on the
  [site's credits page](https://qthullie.github.io/whenframe/credits.html)
  (`site/library.json`).
- The pictures of `whenframe serve` in the tutorial use Big Buck Bunny, Sintel
  and Tears of Steel, © Blender Foundation, CC BY 3.0.

## Licence

The code is under the MIT licence. The model's files are under Apache 2.0, with
the notices in their release. OrderBench's own files are under the MIT licence;
the annotations it reads stay under their datasets' terms. The demo's videos
and photos stay under CC BY 2.0.
