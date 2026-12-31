# Isyarat AI · BISINDO recognition

[Try the web app](https://isyarat-web-five.vercel.app/) · [Feature extraction](model.py) · [Saved predictions](results.json) · [Tests](test_evaluate.py)

**What changes when a new person signs?** My recognizer matched 196 of 200 recordings in the original set and 129 of 230 in a held-out Banten set. Both the signer and the vocabulary differ, so these scores cannot isolate a single cause.

## Try it in a browser

Choose a sign and allow the app to use the camera. Keep both hands and shoulders in frame. The model uses the shoulder span to normalize hand positions, so the framing matters.

## Reproduce the scores

Use Python 3.10 or newer. These commands need only the standard library and the checked-in archive.

```sh
python evaluate.py
python -m unittest -v
```

The [scorer](evaluate.py) checks each prediction against its label and verifies the stored totals. It works offline without a camera. Running the separate model utilities requires NumPy and PyTorch.

## Reading the archive

Each frame carries 88 features from the two hands. Temporal convolutions and CTC decode sequences from 71 sign classes. A separate classifier handles 30 preset sentences.

| Archive key | Task | Exact matches |
| --- | --- | ---: |
| `legacy` | Original signs | 196/200 |
| `wl` | Banten vocabulary, held-out signer | 129/230 |
| `dyn` | Additional dynamic signs | 97/100 |
| `new3` | Three individual clips joined together | 102/200 |
| `new5` | Five individual clips joined together | 59/150 |
| `first` | First sentence prediction | 105/107 |
| `suggest` | Sentence suggestions after filtering | 87/107 |
| `rejectOther` | Unrelated signs where silence is correct | 213/230 |

The order of signs matters. A missing, extra or misplaced sign makes the entire sequence a mismatch. In `suggest`, 20 abstentions count as misses. In `rejectOther`, silence is the expected response and the model made 17 unwanted suggestions.

This extract covers recorded predictions from Isyarat 0.14. It cannot establish accuracy in a live conversation. The web app, raw recordings and trained weights are outside this repository.

## Data credits

- [WL-BISINDO](https://www.kaggle.com/datasets/glennleonali/wl-bisindo) by Glenn Leonali and colleagues, CC BY-NC 4.0
- [BISINDO landmarks](https://doi.org/10.17632/yzhzkzbnmw.3) by Sutoyo et al., CC BY 4.0
- [40 signs](https://www.kaggle.com/datasets/anggiyohanespardede/bisindo-40-kata-mp4) by Anggi Yohanes Pardede
- [Dynamic signs](https://www.kaggle.com/datasets/muhammaddhiaulhaq/bahasa-isyarat-indonesia-dinamis) by Muhammad Dhia Ulhaq and [additional sequences](https://www.kaggle.com/datasets/muhammadrizkiramadan/dataset-bahasa-isyarat-dinamis-bisindo) by Muhammad Rizki Ramadan
- [Sentence features](https://github.com/Ryhnslmn13/bisindo-translation-pipeline) by Reyhan Salman Alhakim
