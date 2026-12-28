# Isyarat AI · BISINDO recognition

How much does a gesture recognizer generalize to a new signer? This portfolio extract shows the feature pipeline, temporal convolution architecture and evaluation records for Isyarat 0.14.

## Run the evaluation

Run `python evaluate.py` with Python 3.10 or newer. No camera or external packages are needed. The script recalculates exact matches from saved predictions. It does not rerun inference. The model utilities in `model.py` require NumPy and PyTorch.

## Two tasks with different limits

The everyday model normalizes hand positions against the shoulders. It processes 88 features per frame, using temporal convolutions and CTC to recognize sequences drawn from 71 sign classes. A separate model classifies 30 predefined sentences. A user must confirm each suggestion.

| Internal benchmark | Exact matches |
|---|---:|
| Original vocabulary | 196/200 |
| Banten vocabulary, held-out signer | 129/230 |
| Additional dynamic signs | 97/100 |
| Three isolated clips joined together | 102/200 |
| Five isolated clips joined together | 59/150 |

Longer sequences expose insertion and deletion errors. For the fixed sentences, the model made 87 correct suggestions and abstained 20 times in 107 examples. It also suggested a sentence for 17 of 230 unrelated signs. In the rejectOther group, abstention is the intended outcome.

These results use recorded features. They do not establish accuracy on live conversations. Raw videos, pretrained weights and the application are excluded.

## Data credits

- [WL-BISINDO](https://www.kaggle.com/datasets/glennleonali/wl-bisindo) by Glenn Leonali and colleagues, CC BY-NC 4.0
- [BISINDO landmarks](https://doi.org/10.17632/yzhzkzbnmw.3) by Sutoyo et al., CC BY 4.0
- [40 signs](https://www.kaggle.com/datasets/anggiyohanespardede/bisindo-40-kata-mp4) by Anggi Yohanes Pardede
- [Dynamic signs](https://www.kaggle.com/datasets/muhammaddhiaulhaq/bahasa-isyarat-indonesia-dinamis) by Muhammad Dhia Ulhaq and [additional sequences](https://www.kaggle.com/datasets/muhammadrizkiramadan/dataset-bahasa-isyarat-dinamis-bisindo) by Muhammad Rizki Ramadan
- [Sentence features](https://github.com/Ryhnslmn13/bisindo-translation-pipeline) by Reyhan Salman Alhakim
