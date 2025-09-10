
# Imports
import importlib
import re, json, time, datetime, argparse, random, os, sys, emoji
from collections import Counter
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import optuna
from transformers import AutoTokenizer
from transformers import get_scheduler
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import logging

# Suppress most logging messages from Hugging Face transformers
logging.set_verbosity_error()

# Make custom modules visible to the script
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

grandparent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(grandparent_dir)



# Classes

# Define a custom Dataset class to handle tokenization on the fly
class TweetDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = str(self.data.iloc[idx]['text'])
        student_label = int(self.data.iloc[idx]['student_label'])
        teacher_label = int(self.data.iloc[idx]['teacher_label'])

        # Tokenize text
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_len,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'student_label': torch.tensor(student_label, dtype=torch.long),
            'teacher_label': torch.tensor(teacher_label, dtype=torch.long)
        }


# Functions

# Function to print training time properly
def format_time(elapsed):
    # Round to the nearest second.
    elapsed_rounded = int(round(elapsed))

    # Format as hh:mm:ss.microsecs
    # return str(datetime.timedelta(seconds=elapsed_rounded))
    return str(datetime.timedelta(seconds=elapsed_rounded, microseconds=elapsed_rounded))


# Function for reproducibility
def set_seed(seed_value=42):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



# Function to clean the tweet text
def clean_tweet(text, lowercase):
    # de-emojize
    text = emoji.demojize(text)
    # Remove URLs
    text = re.sub(r'\s*http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove mentions (@username)
    text = re.sub(r'\s*@\w+', '', text)
    # Remove hashtags (keep the word but remove the '#')
    text = re.sub(r'#(\w+)', r'\1', text)
    # Remove special characters, numbers, but not punctuation
    text = re.sub(r'[^A-Za-z\s!?_]', '', text)
    # Replace underscores with spaces
    text = text.replace('_', ' ')
    # Convert to lowercase
    if lowercase:
        text = text.lower()
    return text


# Function to create the train, val dataframes
def load_data(train_filename, train_val_split, lowercase, save_path, task):
    
    # Load CSV files
    train_df = pd.read_csv(f"./data/{task}/train/{train_filename}", encoding="utf8")

    # Split the data into training and validation
    train_texts, val_texts, train_student_labels, val_student_labels, train_teacher_labels, val_teacher_labels = train_test_split(
        train_df['text'], train_df['student_label'], train_df['teacher_label'],
        test_size=train_val_split, random_state=42, stratify=train_df['student_label'])

    # Convert to DataFrame for consistency
    train_df = pd.DataFrame({'text': train_texts, 'student_label': train_student_labels, 'teacher_label': train_teacher_labels})
    val_df = pd.DataFrame({'text': val_texts, 'student_label': val_student_labels, 'teacher_label': val_teacher_labels})

    # print data stats (train-val)
    data_counter = {'train': Counter(train_df['student_label'])}, {'val': Counter(val_df['student_label'])}
    stats_cols, stats_data = zip(*[(key, value) for elem in data_counter for key, value in elem.items()])
    stats = pd.DataFrame(data=list(stats_data)).T.set_axis(stats_cols, axis=1)
    print("\n", flush=True)
    print(stats, flush=True)

    # Apply the cleaning function to each tweet
    train_df['text'] = train_df['text'].apply(lambda x: clean_tweet(x, lowercase))
    val_df['text'] = val_df['text'].apply(lambda x: clean_tweet(x, lowercase))

    # Encode labels
    label_encoder_student = LabelEncoder()
    train_df['student_label'] = label_encoder_student.fit_transform(train_df['student_label'])
    val_df['student_label'] = label_encoder_student.transform(val_df['student_label'])
    
    label_encoder_teacher = LabelEncoder()
    train_df['teacher_label'] = label_encoder_teacher.fit_transform(train_df['teacher_label'])
    val_df['teacher_label'] = label_encoder_teacher.transform(val_df['teacher_label'])

    # Inspect the encoded labels
    label_dict_student = dict(zip(label_encoder_student.classes_, label_encoder_student.transform(label_encoder_student.classes_)))
    label_dict_student = {key: int(value) for key, value in label_dict_student.items()}
    print("\nLabel encoding mapping:", label_dict_student, flush=True)
    
    label_dict_teacher = dict(zip(label_encoder_teacher.classes_, label_encoder_teacher.transform(label_encoder_teacher.classes_)))
    label_dict_teacher = {key: int(value) for key, value in label_dict_teacher.items()}
    print("\nLabel encoding mapping:", label_dict_teacher, flush=True)

    #filename = save_path + "/label_mapping.json"

    # Save the dictionary to a JSON file
    #with open(filename, 'w') as json_file:
    #    json.dump(label_dict, json_file)


    return train_df, val_df, label_encoder_student, label_encoder_teacher



# Function to create the dataloaders
def create_dataloaders(train_df, val_df, tokenizer, max_len, batch_size):
    # Create Dataset objects for training, validation sets
    train_dataset = TweetDataset(train_df, tokenizer, max_len)
    val_dataset = TweetDataset(val_df, tokenizer, max_len)

    # Create DataLoaders
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_dataloader, val_dataloader



# Function to train the classifier
def train_model(model, num_epochs, train_dataloader, val_dataloader, device, optimizer, lr_scheduler, 
                save_path, early_stop_patience, student_loss_fn, teacher_loss_fn, lambda_teacher):
    
    # Initialize variables to track the best validation F1 score and save the best model
    best_val_loss = 10.0
    best_student_val_loss = 10.0
    best_teacher_val_loss = 10.0
    epochs_no_improve = 0    
    
    print("\nModel training begins...", flush=True)
    # Training Loop with early stopping
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch in train_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            student_logits, teacher_logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            
            student_loss = student_loss_fn(student_logits, batch['student_label'])
            teacher_loss = teacher_loss_fn(teacher_logits, batch['teacher_label'])

            # Total Loss (weighted sum)
            loss = student_loss + lambda_teacher * teacher_loss
            
            total_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

        avg_loss = total_loss / len(train_dataloader)
        print(f"\nEpoch {epoch+1}/{num_epochs} - Training Loss: {avg_loss:.4f}", flush=True)

        # Validate after each epoch
        val_loss, student_val_loss, teacher_val_loss, student_val_f1, teacher_val_f1 = evaluate(model, val_dataloader, device, 
                                                                                  student_loss_fn, teacher_loss_fn, lambda_teacher)
        
        # Print validation F1 score and validation loss
        print(f"Epoch {epoch+1}/{num_epochs}:", flush=True)
        print(f"    Total Validation Loss: {val_loss:.4f} - Student Validation Loss: {student_val_loss:.4f} - Teacher Validation Loss: {teacher_val_loss:.4f}", flush=True)
        print(f"    Student Validation F1 Score: {student_val_f1:.4f} - Teacher Validation F1 Score: {teacher_val_f1:.4f}", flush=True)

        # Save the model if validation F1 score improves
        if student_val_loss < best_student_val_loss:
            best_val_loss = val_loss
            best_student_val_loss = student_val_loss
            best_teacher_val_loss = teacher_val_loss
            best_student_val_f1 = student_val_f1
            best_teacher_val_f1 = teacher_val_f1
            epochs_no_improve = 0
            print("------------------------------------------------------------------", flush=True)
            print(f"New best Validation Loss!", flush=True)
            #print(f"New best Validation Loss! Saving model to {save_path}...", flush=True)
            #torch.save(model.state_dict(), save_path + '/model.pt')
        else:
            epochs_no_improve += 1
            print("------------------------------------------------------------------", flush=True)
            print(f"No improvement in Validation Loss. Epochs without improvement: {epochs_no_improve}/{early_stop_patience}", flush=True)

        # Early stopping condition
        if epochs_no_improve >= early_stop_patience:
            print(f"\nEarly stopping triggered! Stopping training after {epoch+1} epochs.", flush=True)
            break
    
    print(f"\nTraining completed! Best model Validation Loss/F1 scores:", flush=True)    
    print(f"    Total Validation Loss: {best_val_loss:.4f} - Student Validation Loss: {best_student_val_loss:.4f} - Teacher Validation Loss: {best_teacher_val_loss:.4f}", flush=True)
    print(f"    Student Validation F1 Score: {best_student_val_f1:.4f} - Teacher Validation F1 Score: {best_teacher_val_f1:.4f}", flush=True)
    
    return best_student_val_f1



# Function to evaluate the model on the validation set and calculate loss and F1 score
def evaluate(model, dataloader, device, student_loss_fn, teacher_loss_fn, lambda_teacher):
    model.eval()
    eval_loss, student_eval_loss, teacher_eval_loss = 0, 0, 0
    student_preds, student_labels = [], []
    teacher_preds, teacher_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            student_logits, teacher_logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            
            student_loss = student_loss_fn(student_logits, batch['student_label'])
            teacher_loss = teacher_loss_fn(teacher_logits, batch['teacher_label'])

            # Total Loss (weighted sum)
            loss = student_loss + lambda_teacher * teacher_loss
            
            eval_loss += loss.item()
            student_eval_loss += student_loss.item()
            teacher_eval_loss += teacher_loss.item()
            
            student_predictions = torch.argmax(student_logits, dim=-1)
            teacher_predictions = torch.argmax(teacher_logits, dim=-1)

            student_preds.extend(student_predictions.cpu().numpy())
            teacher_preds.extend(teacher_predictions.cpu().numpy())
            
            student_labels.extend(batch['student_label'].cpu().numpy())
            teacher_labels.extend(batch['teacher_label'].cpu().numpy())

    # Compute F1 score (macro) and average loss
    eval_loss /= len(dataloader)
    student_eval_loss /= len(dataloader)
    teacher_eval_loss /= len(dataloader)
    
    student_eval_f1 = f1_score(student_labels, student_preds, average='macro')  # Macro F1 score
    teacher_eval_f1 = f1_score(teacher_labels, teacher_preds, average='macro')  # Macro F1 score
    
    return eval_loss, student_eval_loss, teacher_eval_loss, student_eval_f1, teacher_eval_f1



# Define the objective function with additional arguments
def tune_hyperparameters(trial, train_df, val_df, tokenizer, max_len, device, save_path, es_patience, 
                         epochs, lr_scheduler_name, learning_rates, batch_sizes, encoder, freeze_encoder,
                         label_encoder_student, label_encoder_teacher, tuning):
    
    set_seed() # use fixed seed (default=42) for reproducibility
    
    # Hyperparameter suggestions
    learning_rate = trial.suggest_categorical('learning_rate', learning_rates)
    batch_size = trial.suggest_categorical('batch_size', batch_sizes)
    lambda_teacher = trial.suggest_float('lambda_teacher', 0.1, 1.0)


    # create the dataloaders
    train_dataloader, val_dataloader = create_dataloaders(train_df, val_df, tokenizer, max_len, batch_size)
    
    # Load the classifier
    model = model_module.MultiClassifier(encoder, freeze_encoder, len(label_encoder_student.classes_), len(label_encoder_teacher.classes_))

    if tuning:
        model.load_state_dict(torch.load(f"./pretrained/pretrained.pt", weights_only=True))
    
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    total_params /= 1e+6
    print(f"\nModel size (million parameters): {round(total_params)}", flush=True)

    # Optimizer and Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, eps=1e-8)
    num_epochs = epochs  # Max epochs before early stopping kicks in
    num_training_steps = num_epochs * len(train_dataloader)
    lr_scheduler = get_scheduler(
        name=lr_scheduler_name, optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
    )

    student_loss_fn = torch.nn.CrossEntropyLoss()
    teacher_loss_fn = torch.nn.CrossEntropyLoss()

    val_f1 = train_model(model, num_epochs, train_dataloader, val_dataloader, device, optimizer, lr_scheduler, 
                         save_path, es_patience, student_loss_fn, teacher_loss_fn, lambda_teacher)
    
    return val_f1



# Main function
def main(task, tuning, encoder, lowercase, freeze_encoder, train_csv, train_val_split, max_len, 
         batch_sizes, learning_rates, epochs, lr_scheduler_name, es_patience):

    # create save_path
    encoder_name = encoder.split('/')[-1]
    dataset_name = train_csv.split('.')[0]
    save_path = f'./saves/{task}/{encoder_name}/{dataset_name}'
    #os.makedirs(save_path, exist_ok=True)

    
    # load data and clean texts
    train_df, val_df, label_encoder_student, label_encoder_teacher = load_data(train_csv, train_val_split, lowercase, save_path, task)
    
    
    # Initialize the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(encoder, trust_remote_code=True, clean_up_tokenization_spaces=True)

    #tokenizer.save_pretrained(f"./saves/{task}/{encoder_name}/tokenizer/")

    
    # set device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("\nGPU utilized...", flush=True)
    else:
        device = torch.device("cpu")
        print("\nCPU utilized...", flush=True)


    n_trials = round(0.5*(len(learning_rates)*len(batch_sizes)*6)) # assumed 6 trials for lambda_teacher

    # Hyperparameter optimization
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: tune_hyperparameters(trial, train_df, val_df, tokenizer, max_len, device, 
                                                      save_path, es_patience, epochs, lr_scheduler_name, 
                                                      learning_rates, batch_sizes, encoder, freeze_encoder,
                                                      label_encoder_student, label_encoder_teacher, tuning), n_trials=n_trials)
    
    # Print the best hyperparameters found by Optuna
    print("Best trial:")
    trial = study.best_trial
    print(f"  Learning Rate: {trial.params['learning_rate']}")
    print(f"  Batch Size: {trial.params['batch_size']}")
    print(f"  Lambda Teacher: {trial.params['lambda_teacher']}")




# Function to parse arguments from cmd
def parse_arguments():
    
    parser = argparse.ArgumentParser()
    
    # Adding arguments
    parser.add_argument('--student', type=str, required=True)
    parser.add_argument('--teacher', type=str, required=True)
    parser.add_argument('--tuning', type=str, required=True) # example='false'
    parser.add_argument('--encoder', type=str, required=True)
    parser.add_argument('--lowercase', type=str, required=True) # example='true'
    parser.add_argument('--freeze_encoder', type=str, required=True) # example='true'
    parser.add_argument('--train_csv', type=str, required=True)
    parser.add_argument('--train_val_split', type=float, required=True) # example=0.1
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--batch_sizes', nargs='+', type=int, required=True) # example=16 32 64
    parser.add_argument('--learning_rates', nargs='+', type=float, required=True) # example=1e-5 3e-5 5e-5 1e-4
    parser.add_argument('--epochs', type=int, required=True) # example=10
    parser.add_argument('--lr_scheduler_name', type=str, default='linear')
    parser.add_argument('--es_patience', type=int, required=True) # example=3
    
    return parser.parse_args()



# Execute the script
if __name__ == "__main__":

    args = parse_arguments()

    if args.tuning == 'true':
        args.tuning = True
    elif args.tuning == 'false':
        args.tuning = False
    else:
        raise ValueError("'tuning' argument values are true/false.")

    if args.lowercase == 'true':
        args.lowercase = True
    elif args.lowercase == 'false':
        args.lowercase = False
    else:
        raise ValueError("'lowercase' argument values are true/false.")

    if args.freeze_encoder == 'true':
        args.freeze_encoder = True
    elif args.freeze_encoder == 'false':
        args.freeze_encoder = False
    else:
        raise ValueError("'freeze_encoder' argument values are true/false.")

    task = f"{args.student}_{args.teacher}"

    model_module = importlib.import_module(f"classifiers.{task}")

    t0 = time.time()

    main(task, args.tuning, args.encoder, args.lowercase, args.freeze_encoder, 
         args.train_csv, args.train_val_split, args.max_len, args.batch_sizes, 
         args.learning_rates, args.epochs, args.lr_scheduler_name, args.es_patience)

    print(f"\nTotal running time: {format_time(time.time() - t0)}\n", flush=True)


#######################################
