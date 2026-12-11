# OrderBench

A benchmark for descriptions of two events in order, "A, then B": given the phrase and a video, place the moment from
the start of A to the end of B, and tell "A, then B" from "B, then A".

A text tower embeds "A, then B" and "B, then A" almost alike. So a search that matches one vector per description
finds the same moment for both phrases, and only finds the right one when it happens to span both events. OrderBench measures both. It holds 1,200 pairs of moments described by people, 400 from
each of three datasets: Charades-STA's test split, DiDeMo's test split and YouCook2's validation split.

## The pairs

A pair is two annotated moments of the same video, A and B, where B starts between 1 s before A ends and 10 s after,
ends after A, and is described differently. The phrase joins the two descriptions, A's without its final period and
B's starting in lower case, as in "someone cooks, then they eat". The target is the moment from the start of A to the
end of B.

| Set | Videos | Pairs found | Pairs drawn |
|---|---|---|---|
| Charades-STA, test | 1,334 | 1,662 | 400 |
| DiDeMo, test | 979 | 2,674 | 400 |
| YouCook2, validation (its 168 test videos) | 168 | 927 | 400 |

Every pair of each set is listed in the order of its videos in the annotation file, shuffled once (numpy's
`default_rng(0)`), and the first 400 are kept. DiDeMo's moments are its annotators' most frequent choice of 5-second
segments over the first 30 s, and end with the video; Charades-STA's end with the video too, so `pairs.json` gives
each video's duration. The DiDeMo videos are the 979 of its 1,004 test videos that could be downloaded. The YouCook2
videos are 168 of the 252 validation videos that a public copy holds in full (the annotations name 414): a third of
the 252, drawn at random once, tuned whenframe's search, and the other 168 are its test.

## Building it

OrderBench ships no annotation text and no video. `pairs.json` names, for each pair, a video and two rows of its
dataset's annotation file; `build.py` reads the files (from the copies and revisions that `pairs.json` gives, checked
against their SHA-256), draws the pairs again, checks that they are the ones listed, and writes `orderbench.json`: each
pair's phrase, the swapped phrase "B, then A", the clauses of each, the two moments and the target.

```bash
pip install numpy pyarrow
python build.py annotations/ --download
```

## Measures

- **Placed**: the moment predicted for "A, then B" overlaps the target with an intersection over union of 0.5 or more.
- **Order**: the method scores "A, then B" above "B, then A" in the video (strictly; chance is 50 %).

Two methods are compared pair by pair: the pairs where one is right and the other wrong are counted, with a
two-sided exact sign test.

```bash
python score.py orderbench.json predictions/whenframe-0.3.0-head.json --against predictions/phrase.json
```

A method's predictions are a JSON file, with times in seconds:

```json
{"method": "my method", "pairs": {"charades-000": {"moment": [10.0, 34.0], "ab": 0.71, "ba": 0.42}}}
```

A pair left out counts as wrong on both measures. Report how many pairs your videos let you place: a YouCook2 video
can disappear from YouTube.

## Reference results

Three ways of placing "A, then B", in `predictions/`, each reading the frames of the videos at one a second, embedded
by whenframe's model (PE core S/16, trained further on openly licensed videos):

- **whenframe's order head**: a transformer of 2 million weights that reads the frames with each clause embedded alone
  and places the moment whose start shows the first clause and whose end shows the second;
- **the phrase**: the whole phrase embedded as one text, the moment its best window of 4 s or more (the mean cosine of
  the frames inside, minus that of the rest of the video), as tools that index frames with CLIP search;
- **the clauses apart**: each clause's best window that way; the moment is the smallest one holding both, and the order
  is right when A's window's middle comes first.

Placed, then order, % of the pairs:

| | Charades-STA | DiDeMo | YouCook2 | All |
|---|---|---|---|---|
| whenframe 0.3.0, order head | 67.5, **68.8** | **65.8**, **66.5** | **35.5**, **64.0** | **56.3**, **66.4** |
| the clauses apart | **71.0**, 65.8 | 63.3, 52.8 | 14.8, 51.5 | 49.7, 56.7 |
| the phrase | 33.3, 44.0 | 34.5, 50.0 | 2.0, 50.8 | 23.3, 48.3 |

Over the 1,200 pairs, the order head places the moment where the phrase misses it on 486 pairs, and the other way
round on 90 (sign test, p = 1e-66); it gets the order right where the phrase gets it wrong on 420 pairs, and the other
way round on 202 (p = 1e-18). Against the clauses apart: 255 against 176 pairs placed (p = 0.0002), and 261 against
144 for the order (p = 6e-9). The head takes 4.7 ms a video (median) on four cores of a server CPU.

`reference.py` runs the three on whenframe libraries of the videos (`pip install whenframe`), one library a set, indexed
as whenframe's test indexed them: every frame of Charades-STA's videos, and DiDeMo's and YouCook2's with repeats skipped (the default):

```bash
whenframe --library libs/charades index --dedup 0 charades_videos/
whenframe --library libs/didemo index didemo_videos/
whenframe --library libs/youcook2 index youcook2_videos/
python reference.py orderbench.json --method head --out head.json \
    --library charades=libs/charades --library didemo=libs/didemo --library youcook2=libs/youcook2
```

## Sources and terms

The annotations are read from their datasets and stay under their terms:

- Charades-STA (Gao et al., *TALL: Temporal Activity Localization via Language Query*, ICCV 2017), on Charades
  (Sigurdsson et al., *Hollywood in Homes*, ECCV 2016), which is licensed for non-commercial research;
- DiDeMo (Hendricks et al., *Localizing Moments in Video with Natural Language*, ICCV 2017), whose descriptions are
  under the BSD 2-Clause licence and whose videos come from Flickr under Creative Commons licences;
- YouCook2 (Zhou et al., *Towards Automatic Learning of Procedures from Web Instructional Videos*, AAAI 2018), whose
  videos are on YouTube.

The copies read are those of the Hugging Face Hub named in `pairs.json` (lmms-eval/charades_sta, friedrichor/DiDeMo,
lmms-eval/YouCook2), at the revisions given there. The videos are not redistributed: get them from each dataset.
OrderBench's own files (the list of pairs, the scripts and the predictions) are under this repository's MIT licence.
