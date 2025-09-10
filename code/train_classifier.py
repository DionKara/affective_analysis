
# Imports
import importlib
import re, json, time, datetime, argparse, random, os, gc, emoji
from collections import Counter
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer
from transformers import get_scheduler
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import logging

# Suppress most logging messages from Hugging Face transformers
logging.set_verbosity_error()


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
        label = int(self.data.iloc[idx]['label'])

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
            'label': torch.tensor(label, dtype=torch.long)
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


# Function to create the train, val, test dataframes
def load_data(train_filename, test_filename, train_val_split, lowercase, save_path, task):
    # Load CSV files
    train_df = pd.read_csv(f"./data/{task}/train/{train_filename}", encoding="utf8")
    test_df = pd.read_csv(f"./data/{task}/test/{test_filename}", encoding="utf8")

    # Split the data into training and validation
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_df['text'], train_df['label'], test_size=train_val_split, random_state=42, stratify=train_df['label'])

    # Convert to DataFrame for consistency
    train_df = pd.DataFrame({'text': train_texts, 'label': train_labels})
    val_df = pd.DataFrame({'text': val_texts, 'label': val_labels})

    # print data stats (train-val-test)
    data_counter = {'train': Counter(train_df['label'])}, {'val': Counter(val_df['label'])}, {'test': Counter(test_df['label'])}
    stats_cols, stats_data = zip(*[(key, value) for elem in data_counter for key, value in elem.items()])
    stats = pd.DataFrame(data=list(stats_data)).T.set_axis(stats_cols, axis=1)
    print("\n", flush=True)
    print(stats, flush=True)

    # Apply the cleaning function to each tweet
    train_df['text'] = train_df['text'].apply(lambda x: clean_tweet(x, lowercase))
    val_df['text'] = val_df['text'].apply(lambda x: clean_tweet(x, lowercase))
    test_df['text'] = test_df['text'].apply(lambda x: clean_tweet(x, lowercase))

    # Encode labels
    label_encoder = LabelEncoder()
    train_df['label'] = label_encoder.fit_transform(train_df['label'])
    val_df['label'] = label_encoder.transform(val_df['label'])
    test_df['label'] = label_encoder.transform(test_df['label'])

    # Inspect the encoded labels
    label_dict = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    label_dict = {key: int(value) for key, value in label_dict.items()}
    print("\nLabel encoding mapping:", label_dict, flush=True)

    filename = save_path + "/label_mapping.json"

    # Save the dictionary to a JSON file
    with open(filename, 'w') as json_file:
        json.dump(label_dict, json_file)


    return train_df, val_df, test_df, label_encoder



# Function to create the dataloaders
def create_dataloaders(train_df, val_df, test_df, tokenizer, max_len, batch_size):
    # Create Dataset objects for training, validation, and test sets
    train_dataset = TweetDataset(train_df, tokenizer, max_len)
    val_dataset = TweetDataset(val_df, tokenizer, max_len)
    test_dataset = TweetDataset(test_df, tokenizer, max_len)

    # Create DataLoaders
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_dataloader, val_dataloader, test_dataloader



# Function to train the classifier
def train_model(model, num_epochs, train_dataloader, val_dataloader, device, optimizer, lr_scheduler, save_path, early_stop_patience, loss_fn):
    
    # Initialize variables to track the best validation F1 score and save the best model
    best_val_loss = 10.0
    epochs_no_improve = 0    
    
    print("\nModel training begins...", flush=True)
    # Training Loop with early stopping
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch in train_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            loss = loss_fn(logits, batch['label'])
            total_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

        avg_loss = total_loss / len(train_dataloader)
        print(f"\nEpoch {epoch+1}/{num_epochs} - Training Loss: {avg_loss:.4f}", flush=True)

        # Validate after each epoch
        val_loss, val_f1 = evaluate(model, val_dataloader, device, loss_fn)
        
        # Print validation F1 score and validation loss
        print(f"Epoch {epoch+1}/{num_epochs} - Validation Loss: {val_loss:.4f} - Validation F1 Score: {val_f1:.4f}", flush=True)

        # Save the model if validation F1 score improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            epochs_no_improve = 0
            print("------------------------------------------------------------------", flush=True)
            print(f"New best Validation Loss! Saving model to {save_path}...", flush=True)
            torch.save(model.state_dict(), save_path + '/model.pt')
        else:
            epochs_no_improve += 1
            print("------------------------------------------------------------------", flush=True)
            print(f"No improvement in Validation Loss. Epochs without improvement: {epochs_no_improve}/{early_stop_patience}", flush=True)

        # Early stopping condition
        if epochs_no_improve >= early_stop_patience:
            print(f"\nEarly stopping triggered! Stopping training after {epoch+1} epochs.", flush=True)
            break
    
    print(f"\nTraining completed! Best model Validation Loss/F1: {best_val_loss:.4f}/{best_val_f1:.4f}", flush=True)



# Function to evaluate the model on the validation/test set and calculate loss and F1 score
def evaluate(model, dataloader, device, loss_fn):
    model.eval()
    eval_loss = 0
    preds, labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            loss = loss_fn(logits, batch['label'])
            eval_loss += loss.item()
            
            predictions = torch.argmax(logits, dim=-1)

            preds.extend(predictions.cpu().numpy())
            labels.extend(batch['label'].cpu().numpy())

    # Compute F1 score (macro) and average loss
    eval_loss /= len(dataloader)
    eval_f1 = f1_score(labels, preds, average='macro')  # Macro F1 score
    return eval_loss, eval_f1



# Function to evaluate model on test set
def test_performance(task, encoder, freeze_encoder, test_texts, test_csv, save_path, label_encoder, device, test_dataloader):
    
    # Load the classifier
    best_model = model_module.Classifier(encoder, freeze_encoder, len(label_encoder.classes_))
    
    best_model.load_state_dict(torch.load(save_path + '/model.pt', weights_only=True))
    best_model.to(device)

    best_model.eval()
    preds, labels = [], []
    all_probs = []

    with torch.no_grad():
        for batch in test_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            logits = best_model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            
            predictions = torch.argmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)

            preds.extend(predictions.cpu().numpy())
            labels.extend(batch['label'].cpu().numpy())
            all_probs.extend(probs.cpu().numpy())  # Store the softmax probabilities

    print("\nTest set results...", flush=True)
    
    # Print classification report
    print("\nClassification Report:", flush=True)
    print(classification_report(labels, preds, target_names=label_encoder.classes_), flush=True)

    # Print confusion matrix
    conf_matrix = confusion_matrix(labels, preds)

    conf_matrix_df = pd.DataFrame(conf_matrix, index=label_encoder.classes_, columns=label_encoder.classes_)
    print("\nConfusion Matrix:", flush=True)
    print(conf_matrix_df, flush=True)

    # Decode integers to emotions
    decoded_preds = label_encoder.inverse_transform(preds)
    decoded_labels = label_encoder.inverse_transform(labels)
    
    # Create a DataFrame with texts, true labels, predictions, and probabilities
    test_preds = pd.DataFrame({
        'text': test_texts,
        'label': decoded_labels,
        'pred': decoded_preds,
        'probabilities': all_probs  # model's confidence in each class
    })

    # Save results
    test_set_name = test_csv.split('.')[0]
    test_preds.to_csv(save_path + f'/{test_set_name}_preds.csv', index=False)



# Main function
def main(task, tuning, encoder, lowercase, freeze_encoder, train_csv, test_csv, train_val_split, max_len, batch_size, learning_rate, epochs, lr_scheduler_name, es_patience):

    # create save_path
    encoder_name = encoder.split('/')[-1]
    dataset_name = train_csv.split('.')[0]
    save_path = f'./saves/{task}/{encoder_name}/{dataset_name}'
    os.makedirs(save_path, exist_ok=True)

    set_seed() # use fixed seed (default=42) for reproducibility
    
    # load data and clean texts
    train_df, val_df, test_df, label_encoder = load_data(train_csv, test_csv, train_val_split, lowercase, save_path, task)
    
    
    # Initialize the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(encoder, trust_remote_code=True, clean_up_tokenization_spaces=True)

    tokenizer.save_pretrained(f"./saves/{task}/{encoder_name}/tokenizer/")

    # create the dataloaders
    train_dataloader, val_dataloader, test_dataloader = create_dataloaders(train_df, val_df, test_df, tokenizer, max_len, batch_size)

    # set device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("\nGPU utilized...", flush=True)
    else:
        device = torch.device("cpu")
        print("\nCPU utilized...", flush=True)


    # Load the classifier
    model = model_module.Classifier(encoder, freeze_encoder, len(label_encoder.classes_))
    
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

    loss_fn = torch.nn.CrossEntropyLoss()

    train_model(model, num_epochs, train_dataloader, val_dataloader, device, 
                optimizer, lr_scheduler, save_path, es_patience, loss_fn)
    
    
    test_performance(task, encoder, freeze_encoder, test_df['text'], test_csv, save_path, label_encoder, device, test_dataloader)



# Function to parse arguments from cmd
def parse_arguments():
    
    parser = argparse.ArgumentParser()
    
    # Adding arguments
    parser.add_argument('--task', type=str, required=True)
    parser.add_argument('--tuning', type=str, required=True) # example='false'
    parser.add_argument('--encoder', type=str, required=True)
    parser.add_argument('--lowercase', type=str, required=True) # example='true'
    parser.add_argument('--freeze_encoder', type=str, required=True) # example='true'
    parser.add_argument('--train_csv', type=str, required=True)
    parser.add_argument('--test_csv', type=str, required=True)
    parser.add_argument('--train_val_split', type=float, required=True) # example=0.1
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--batch_size', type=int, required=True) # example=16
    parser.add_argument('--learning_rate', type=float, required=True) # example=5e-5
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

    model_module = importlib.import_module(f"classifiers.{args.task}")
    
    t0 = time.time()

    main(args.task, args.tuning, args.encoder, args.lowercase, args.freeze_encoder, 
         args.train_csv, args.test_csv, args.train_val_split, args.max_len, args.batch_size, args.learning_rate, args.epochs, 
         args.lr_scheduler_name, args.es_patience)

    print(f"\nTotal running time: {format_time(time.time() - t0)}\n", flush=True)


#######################################
