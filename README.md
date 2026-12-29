# Network Attack Detection using LSTM Autoencoders

This project trains LSTM autoencoders to detect network attacks in the [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) dataset, and compares two ways of testing them. The models learn only from normal traffic, and traffic that they cannot reconstruct well is flagged as an attack.

**Main result:** the same models get a ROC-AUC of 0.999 or 0.66 on the same test flows. Only the grouping of the flows into windows is different. The high score comes from the windows, because a simple check with no model gets it too.

![ROC-AUC of each model with file-order windows and with shuffled windows](results/roc_auc_by_grouping.png)

## Why the results differ

An LSTM needs sequences, so the flows are cut into windows of 20.

- **Shuffled windows:** the flows are shuffled, and the benign and attack flows are then cut into separate windows. So, every window contains only one class. The score of a window is the average over 20 flows of the same class, which removes most of the overlap between the classes. This also uses the labels to build the windows, and a real network does not have them.
- **File-order windows:** the models are trained on Monday, which has only benign traffic, and tested on Tuesday to Friday. The flows stay in the order of the files, so a window can contain both classes.

The plot below shows the effect without any LSTM. The flow scores stay the same, and only the number of flows per window changes.

![ROC-AUC for different window lengths](results/window_length.png)

## Results

All models in this table are trained on Monday and tested on the 2.3 million flows of Tuesday to Friday. The values are the mean ROC-AUC over three seeds.

| Model | Shuffled windows | File-order windows | Single flows |
| --- | --- | --- | --- |
| Deep LSTM autoencoder | 0.999 | 0.666 | 0.741 |
| Shallow LSTM autoencoder | 0.999 | 0.661 | 0.723 |
| Isolation Forest | 0.996 | 0.613 | 0.731 |
| Distance check (no model) | 1.000 | 0.633 | 0.724 |

The distance check is the mean squared value of the scaled features. It is included to show how much of a result needs a model.

- On single flows, the deep LSTM is only 0.02 better than the distance check.
- With a threshold from Monday, the deep LSTM finds 41% of the attack flows and wrongly flags 3.8% of the benign flows.
- The results depend on the attack. The deep LSTM reaches 0.95 for DoS Slowhttptest and 0.87 for DoS Hulk, but only 0.44 for port scans, which is worse than a random guess.

The results for every attack type and for the fixed threshold are in [`results/`](results/).

## Files

| File | Contents |
| --- | --- |
| `1_shuffled_windows.ipynb` | Training and testing with shuffled, single-class windows, and the effect of the window length |
| `2_file_order_windows.ipynb` | Training on Monday and testing on Tuesday to Friday, with three seeds |
| `utils.py` | Data loading, windows, models, training, and metrics |
| `results/` | Tables and plots written by the notebooks |

## Models

| Model | Encoder | Latent size | Decoder | Parameters |
| --- | --- | --- | --- | --- |
| Deep LSTM autoencoder | 2 LSTM layers | 32 | 2 LSTM layers | 87,693 |
| Shallow LSTM autoencoder | 1 LSTM layer | 24 | 1 LSTM layer | 27,869 |

Both are trained with Adam and the mean squared error for up to 60 epochs. The Isolation Forest has 100 trees.

## How to run

1. Install the packages with Python 3.12:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset) and save the zip file as `dataset/CIC-IDS-2017.zip`. There is no need to extract it.
3. Run the two notebooks. Each one takes about 20 minutes on a laptop CPU.

## Limitations

- This version of the dataset has no timestamps. So, the file order is only the closest available order to the real one.
- The original flows and labels have known errors, which are described by Engelen et al. This project uses the original version.
- The comparison covers one dataset, one window length for the LSTMs, and one set of hyperparameters.

## References

- I. Sharafaldin, A. Habibi Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," ICISSP, 2018. [doi:10.5220/0006639801080116](https://doi.org/10.5220/0006639801080116)
- G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," IEEE Security and Privacy Workshops, 2021. [doi:10.1109/SPW53761.2021.00009](https://doi.org/10.1109/SPW53761.2021.00009)

## License

The code is available under the [MIT License](LICENSE). The dataset has its own terms.
