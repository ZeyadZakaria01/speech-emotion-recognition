# Speech Emotion Recognition

Predicts the emotion in a short voice recording: sadness, anger, disgust, fear, happiness or neutral. It uses two neural networks built and trained from scratch with PyTorch Lightning, for a group assignment in a Pattern Recognition course at Alexandria University.

## Result

The model that reads only the **loudness** of the voice over time is right for **44%** of 2,233 test recordings. Guessing at random would give about 17%. The recordings were split at random, so the same speakers appear in training and testing; expect a lower score for a new voice.

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| Anger | 0.52 | 0.79 | 0.62 |
| Sadness | 0.50 | 0.59 | 0.54 |
| Neutral | 0.44 | 0.42 | 0.43 |
| Happiness | 0.35 | 0.38 | 0.36 |
| Disgust | 0.42 | 0.30 | 0.35 |
| Fear | 0.31 | 0.16 | 0.21 |
| **Average** | **0.42** | **0.44** | **0.42** |

Anger is the easiest to recognize and fear the hardest.

The second model reads a mel spectrogram, which is an image of the sound's frequencies over time. The notebook contains its code but no saved result, so there is no score to compare.

## Approach

| Step | Details |
|---|---|
| Data | 7,442 recordings from [CREMA-D](https://www.kaggle.com/datasets/dmitrybabko/speech-emotion-recognition-en), a set of actors reading short sentences |
| Split | 70% for training and validation, 30% for testing, with the same mix of emotions in each |
| Features | Energy (loudness) per frame for the 1D model; mel spectrogram for the 2D model |
| 1D model | Three convolution layers and two dense layers, about 230,000 parameters |
| 2D model | Three convolution layers and two dense layers, about 14.3 million parameters |

## Run it

You need Python with Jupyter. The notebook expects an NVIDIA GPU. The original package versions were not recorded.

```bash
git clone https://github.com/ZeyadZakaria01/speech-emotion-recognition.git
cd speech-emotion-recognition
pip install jupyter torch torchvision pytorch-lightning librosa scikit-learn pandas matplotlib seaborn
```

1. Download the [dataset](https://www.kaggle.com/datasets/dmitrybabko/speech-emotion-recognition-en).
2. Copy the `.wav` files from its `Crema` folder directly into a folder named `data` inside the repository.
3. Open `Speech Emotion Detection.ipynb` in Jupyter and run the cells one by one.

Do not use "Run All". The 2D section needs a file that is not in the repository (`model_100_epochs.ckpt`), and the 1D training cells overwrite the saved models. To score the saved 1D model, skip the 2D section and every cell that calls `trainer.fit`.

## Files

| File | Contents |
|---|---|
| `Speech Emotion Detection.ipynb` | Data preparation, both models, training and results |
| `model_energy.pt` | Trained 1D model, the one scored above |
| `model_energy_opt.pt` | A longer 1D run that lowers the learning rate as it trains. Its accuracy was not saved; its test loss is almost the same (1.594 against 1.602) |
| `PR_Assignment_3_Spring_2023.pdf` | The assignment |
