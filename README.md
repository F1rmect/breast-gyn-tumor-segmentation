# Tumor segmentation in breast and gynecological H&E slides

Code of "A compact background-aware convolution–transformer network for tumor segmentation in breast and gynecological
pathology". The network outlines tumors of the breast, ovary, endometrium, and cervix in paraffin and frozen sections, and
breast cancer metastases in lymph nodes. Its encoder is distilled from
[Virchow2](https://huggingface.co/paige-ai/Virchow2), [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), and [CONCH v1.5](https://huggingface.co/MahmoodLab/conchv1_5)
with the slide encoder of [TITAN](https://huggingface.co/MahmoodLab/TITAN).
## Install

```
pip install -r requirements.txt
```

Python 3.10 or newer is needed. For training, request access to the three teacher models on Hugging Face and log in there
with a token.

## Train

```
python data.py slides.csv work                                              # cut the slides into windows
python prototypes.py examples.csv work                                      # class prototypes
torchrun --nproc_per_node 6 train_encoder.py slides.csv work --stage 1      # distillation
torchrun --nproc_per_node 6 train_encoder.py slides.csv work --stage 2
python train_segmentation.py slides.csv work                                # segmentation network
```

The result is `work/model.safetensors`. In the paper, the distillation ran on six GPUs with 40 GB each and the training of
the segmentation network on one.

`slides.csv` has one row per training slide:

| Column | Content |
|---|---|
| `slide` | slide file in a format that OpenSlide reads; no two files may have the same name |
| `patient` | patient ID |
| `source` | data set, for example TCGA |
| `organ` | `breast`, `endometrium` (GTEx: uterus), `cervix` (GTEx: vagina), `ovary` (GTEx: fallopian tube), or `lymph node` |
| `distill` | group in the distillation, see `STAGES` in `train_encoder.py`; `own` = own slides without labels; empty = not used |
| `segment` | group in the training of the segmentation network, see below; empty = not used |
| `mask` | label mask; empty for slides without tumor or without labels |
| `mpp` | µm per pixel, only if the slide file does not give it |

| `segment` | Slides | Label mask |
|---|---|---|
| `outline breast`, `outline endometrium`, `outline cervix`, `outline ovary` | paraffin, coarse tumor outlines | inside 2, outside 1; 0 between neighboring outlines and in pieces of tissue without an outline |
| `bcss` | paraffin, tissue classes of BCSS | tumor 2, other tissue 1. For slides that also have a coarse outline (`bcss+outline breast`), the tissue inside it is 2 except for fat, normal ducts, vessels, nerves, and skin adnexa |
| `expert breast`, `expert gynecological` | frozen, outlined by pathologists | inside 2, outside 1 |
| `CAMELYON16`, `CAMELYON17` | lymph nodes with metastases | inside 2, outside 1, or 0 if not all metastases are outlined |
| `free breast`, `free gynecological`, `free lymph node` | no tumor; the first two frozen; the lymph nodes also serve as backgrounds | none |
| `background GTEx`, `background endometrial biopsy`, `background cervical biopsy` | paraffin, no tumor, only as backgrounds into which tumors of the same organ are pasted | none |

A label mask is an 8-bit PNG with 2.5 µm per pixel, that is, 64 pixels per window of 160 µm, and covers the same area as
the output of `predict.py`. Its values are 1 = no tumor, 2 = tumor, and 0 = not labeled. Carcinoma in situ counts as
tumor.

`examples.csv` names labeled windows of training slides for every class in `prompts.json`. Its columns are `class`,
`patient`, `slide` (file name without extension), `row`, and `column`.

## Predict

```
python predict.py slide1.svs slide2.svs --weights work/model.safetensors --out results
```

If a slide file does not give its pixel size, add it in µm, for example `--mpp 0.25`. The result is one PNG per slide with
2.5 µm per pixel. Its values are 256 × the tumor probability, so 128 or more means tumor; areas without tissue are 0.

## License

The code is under the MIT License. The teacher models have their own licenses, which also cover models trained on their
outputs. Not for diagnostic use.
