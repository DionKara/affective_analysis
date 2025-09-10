# Affective Analysis in Social Media

[![Python 3.12.4](https://img.shields.io/badge/python-3.12.4%2B-blue.svg)](https://www.python.org/) 
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/DionKara/affective_analysis)](https://github.com/DionKara/affective_analysis/commits/main)

This repository contains the code used in the experiments described in the paper *"citation"*.  

We provide:
- 📊 Code for creating two new training datasets:  
  - **`sent_uni_35K`** (sentiment detection)  
  - **`emo_uni_9K`** (emotion detection)  
- 🧠 Code for training and evaluating text classifiers  

⚠️ The **Real-world dataset** used in our study contains sensitive personal information and cannot be shared.

---

## 📦 Installation

Clone this repository and create a conda environment using the provided `requirements.txt` file:

```bash
git clone https://github.com/DionKara/affective_analysis.git
cd affective_analysis

conda create --name affective-analysis --file requirements.txt
conda activate affective-analysis
```

This will ensure the correct versions of all dependencies are installed.

---

## 📂 Repository Structure

```
.
├── code/              # Training, inference, evaluation scripts + model architectures
├── data/              # Open datasets + notebooks to reproduce training data
├── inference_eval/    # Input/output data for inference_evaluate.py
├── pretrained/        # Pre-trained models for fine-tuning
├── saves/             # Outputs from training scripts (predictions, models, label_mapping)
├── training_logs/     # Store your training logs
├── requirements.txt   # Environment dependencies
```

---

## 📑 Training Data

We carefully curated two new datasets by refining and merging several existing ones.  
Reproduce them by running:

```bash
# In the data/reproduce/ folder
sentiment_merge.ipynb   →  sent_uni_35K
emotion_merge.ipynb     →  emo_uni_9K
```

⚠️ Note: The **Emotion-Szpak** dataset is not openly available — please request it from the original authors. Make sure to cite the original creators of all datasets in your work.

### 🔹 `sent_uni_35K` Sources
1. [SemEval2013](https://www.kaggle.com/datasets/azzouza2018/semevaldatadets)  
2. [SemEval2017](https://www.kaggle.com/datasets/azzouza2018/semevaldatadets)  
3. [Tweet Sentiment Extraction](https://www.kaggle.com/competitions/tweet-sentiment-extraction/data)  
4. [Twitter Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)  
5. [Stance Dataset](https://www.romanklinger.de/ssec/)  

### 🔹 `emo_uni_9K` Sources
1. [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions)  
2. [SemEval2018](https://competitions.codalab.org/competitions/17751)  
3. [Emotion-Szpak](https://saimacs.github.io/)  
4. [DailyDialog](https://www.kaggle.com/datasets/thedevastator/dailydialog-unlock-the-conversation-potential-in?select=train.csv)  
5. [Emotions400](https://www.kaggle.com/datasets/nelgiriyewithana/emotions)  

---

## ⚙️ Training Code

Training scripts are located in `code/`:

- `train_classifier_optuna.py` → Hyperparameter optimization (single task)  
- `train_classifier.py` → Final model training & saving (single task)  
- `inference_evaluate.py` → Inference/evaluation with trained models  
- `classifiers/` → Model architectures  
- `student_teacher/` → Multi-task (student-teacher) training scripts  

---

## 🚀 How to Run

### 🔹 Single-Task Training with Optuna
```bash
python code/train_classifier_optuna.py     --task sentiment     --tuning false     --encoder dunzhang/stella_en_400M_v5     --lowercase true     --freeze_encoder false     --train_csv sent_uni_35K.csv     --train_val_split 0.1     --max_len 128     --batch_sizes 16 32 64     --learning_rates 1e-5 3e-5 5e-5 7e-5 1e-4     --epochs 10     --lr_scheduler_name linear     --es_patience 3     2>&1 | tee optuna_log_sent.txt
```

### 🔹 Multi-Task (Student-Teacher) Training with Optuna
```bash
python code/student_teacher/train_multi_optuna.py     --student emotion     --teacher sentiment     --tuning false     --encoder dunzhang/stella_en_400M_v5     --lowercase false     --freeze_encoder false     --train_csv emo_uni_9K_sent_labels.csv     --train_val_split 0.1     --max_len 128     --batch_sizes 16 32 64     --learning_rates 9e-6 1e-5 3e-5 5e-5 7e-5     --epochs 10     --lr_scheduler_name linear     --es_patience 3     2>&1 | tee optuna_log_emo_sent.txt
```

➡️ Once optimal hyperparameters are found, run `train_classifier.py` (or `train_multi.py`) with the chosen parameters to train, test (on a test set of your choice) and save the final model.  
Outputs will be stored in `saves/`:

- `{predictions}.csv`  
- `label_mappings.json`  
- `model.pt`  

---

## 🔎 Inference / Evaluation

Example:
```bash
python code/inference_evaluate.py     --task sentiment     --purpose inference     --encoder dunzhang/stella_en_400M_v5     --lowercase true     --test_csv emo_uni_9K.csv     --max_len 128     --model_path ./saves/sentiment/stella_en_400M_v5/sent_uni_35K     --batch_size 64     2>&1 | tee inference_log.txt
```

- Place `test_csv` in `inference_eval/`  
- For **evaluation**, add a `label` column (`text,label`) in `test_csv`  
- For **inference only**, just provide `text`  

Results will be stored in a new subfolder under `inference_eval/`.

---

## 📝 Citation

If you use this repository, please cite the paper:

```bibtex
@inproceedings{your_citation_here,
  title={Affective analysis in social media},
  author={...},
  year={...},
  booktitle={...}
}
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
