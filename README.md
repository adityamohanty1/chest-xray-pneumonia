# Chest X-ray pneumonia model

A neural network that scores chest X-rays for signs of pneumonia, an app to try it in, and an experiment on one question: **if a model trains on far more normal X-rays than pneumonia X-rays, does it miss more sick patients?**

![The app scanning a fake sample image](docs/app.png)

*The screenshot shows a computer-drawn sample, not a real patient.*

> **Research and education only.** This is not a medical device. Do not use it to diagnose anyone.

**Website:** https://adityamohanty1.github.io/chest-xray-pneumonia/ ([try the online scanner](https://adityamohanty1.github.io/chest-xray-pneumonia/scan.html))

## Online scanner

`docs/scan.html` checks an X-ray in the visitor's browser. The image is never uploaded. It uses a published model, `densenet121-res224-rsna` from [TorchXRayVision](https://github.com/mlmed/torchxrayvision). **This project did not train that model.** The project's own models come from the experiment below.

A small check on 164 X-rays from the [covid-chestxray-dataset](https://github.com/ieee8023/covid-chestxray-dataset) (147 with pneumonia, mostly COVID-19, and 17 with no finding), scored with the page's own code:

| | Flagged | Not flagged |
|---|---|---|
| Pneumonia | 110 | 37 |
| No finding | 5 | 12 |

## What it does

- **Scan:** drop in `.png`, `.jpg` or `.dcm` X-rays. Each gets a score, a flag, and a heatmap of the areas that pushed the score up.
- **Experiment:** trains the same model on five class mixes (1:1 to 50:1, three runs each) and graphs the false negative rate.
- **Private:** scanning runs on your computer. X-rays are never uploaded. If accounts are on, pressing Save stores the score only.

## Install

You need 64-bit [Python](https://www.python.org/downloads/) 3.10 or newer. Click **Code > Download ZIP** on this page and unzip it.

**Windows:** tick "Add python.exe to PATH" when installing Python. Double-click `setup_windows.bat`, then `start_app.bat`.

**Mac or Linux:**

```
sh setup_mac_linux.sh
venv/bin/python app.py
```

Setup ends with a self-test on fake images. It also leaves a demo model and fake samples to click through. The demo model's scores on real X-rays mean nothing. If the `models` folder has a `.pt` file, that is a trained model and the app uses it first.

## Train it on real X-rays

1. On Kaggle, join the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge), accept the rules, and download the data. This project does not include it.
2. Unzip it into a folder named `rsna` here. Optional but better: also add RSNA's RSNA-to-NIH mapping `.json` file, which stops one person's X-rays landing in both training and test.
3. Run these (on Mac or Linux, use `venv/bin/python`):

```
venv\Scripts\python pneumonia_model.py prepare
venv\Scripts\python pneumonia_model.py train --quick
venv\Scripts\python pneumonia_model.py train
venv\Scripts\python pneumonia_model.py analyze
```

`train --quick` is a small trial, not for results. The full `train` makes 15 models. You can stop it and run it again: finished models are skipped. An NVIDIA graphics card helps a lot.

`analyze` writes `summary.csv`, `statistics.txt` and `fnr_by_ratio.png` to the `work` folder.

## How the experiment works

| Choice | Setting |
|---|---|
| Model | DenseNet-121, pretrained on ImageNet |
| Data | RSNA adults only; "Lung Opacity" vs "Normal" |
| Training size | 4,000 images in every run; only the mix changes |
| Mixes (normal : pneumonia) | 1:1, 5:1, 10:1, 20:1, 50:1 |
| Runs | 3 random seeds per mix |
| Validation / test | 1,000 / 2,000 images, half and half, the same for every run |
| Main measure | False negative rate, at a 0.5 cutoff and at a 90%-specificity cutoff |

Settings are at the top of `pneumonia_model.py`. After changing them, add `--work work2` to every command so old and new runs don't mix.

## Results

*Not run yet.*

## Limits

- With a fixed total, a more lopsided mix also has fewer pneumonia images (2,000 at 1:1, 78 at 50:1).
- "Lung Opacity" suggests pneumonia but does not prove it.
- RSNA's third group, abnormal lungs without opacity, is left out, so the task is easier than real life.
- Very sick patients are often X-rayed lying down. The model may partly learn the camera position.
- Validation is balanced but training is not, so stopping on validation loss may end lopsided runs sooner. `STOP_ON = "auroc"` is the alternative.

## Project website

The `docs` folder is a website for the project. To put it online:

1. On GitHub, open **Settings > Pages**, choose **Deploy from a branch**, then `main` and `/docs`.

## Accounts (optional)

People can make an account and save scan scores to it, from the website or the app. Images and file names are never saved. This uses Google Firebase's free plan. This copy is already connected to the project owner's Firebase. If you publish your own version, connect your own instead:

1. Go to [console.firebase.google.com](https://console.firebase.google.com) and create a project. You can skip Google Analytics.
2. Open **Authentication**, press **Get started**, and turn on **Email/Password**.
3. Open **Firestore Database** and create a database in **production mode**.
4. In its **Rules** tab, replace everything with the contents of `firestore.rules`, then **Publish**. Don't skip this: it is what keeps each person's data private.
5. In **Project settings > Your apps**, add a **Web app**. Copy the `firebaseConfig` it shows into `docs/config.js`, in place of the values there.
6. Make a test account, save a scan, and delete the account.

The config values are meant to be public, so they are fine on GitHub, even if GitHub warns about a Google API key. Never upload a "service account" file.

## Credits

- Shih et al. (2019), the RSNA pneumonia labels, *Radiology: Artificial Intelligence*
- Wang et al. (2017), NIH ChestX-ray, the source of the images. Thanks to the NIH Clinical Center.
- Huang et al. (2017), DenseNet
- Cohen et al., TorchXRayVision: the online scanner's model (CC BY 4.0), changed as described in `docs/model/CREDITS.md`
- Winther et al. (2020), Hannover Medical School: the sample X-rays (CC BY 3.0)
- Cohen et al. (2020), covid-chestxray-dataset: images for the check above (not included here)
- Firebase JavaScript SDK 13.5.1 by Google (Apache License 2.0), in `docs/firebase`
- Archivo font by Omnibus-Type (SIL Open Font License), in `docs/fonts`
- Code written with Claude, an AI assistant by Anthropic
