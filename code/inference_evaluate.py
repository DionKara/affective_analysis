
# Imports
import importlib
import re, json, time, datetime, argparse, random, os, shutil, emoji
from collections import Counter
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix
from transformers import logging

# Suppress most logging messages from Hugging Face transformers
logging.set_verbosity_error()


# Classes

# Define a custom Dataset class to handle tokenization on the fly
class TweetDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len, purpose):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.purpose = purpose

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = str(self.data.iloc[idx]['text'])
        if self.purpose == 'evaluate':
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

        if self.purpose == 'evaluate':
            return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
            }
        else:
            return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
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
def load_data(test_filename, lowercase, label_dict, purpose):
    # Load CSV files
    test_df = pd.read_csv(f"./inference_eval/{test_filename}", encoding="utf8")

    original_test_texts = test_df['text'].copy()

    # Apply the cleaning function to each tweet
    test_df['text'] = test_df['text'].apply(lambda x: clean_tweet(str(x), lowercase))

    if purpose == 'evaluate':
        # print data stats (train-val-test)
        data_counter = {'test': Counter(test_df['label'])}        
        stats_cols, stats_data = zip(*[(key, value) for key, value in data_counter.items()])
        stats = pd.DataFrame(data=list(stats_data)).T.set_axis(stats_cols, axis=1)
        print("\n", flush=True)
        print(stats, flush=True)

        test_df['label'] = test_df['label'].map(label_dict)

    return test_df, original_test_texts


# Function to create the dataloaders
def create_dataloaders(test_df, tokenizer, max_len, batch_size, purpose):
    # Create Dataset objects for training, validation, and test sets
    test_dataset = TweetDataset(test_df, tokenizer, max_len, purpose)

    # Create DataLoaders
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return test_dataloader


# Function to evaluate model on test set
def inference(model, device, test_dataloader, label_dict, test_texts, test_csv, save_path, purpose, task):

    model.eval()
    preds, labels = [], []
    all_probs = []

    with torch.no_grad():
        for batch in test_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            
            predictions = torch.argmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)

            preds.extend(predictions.cpu().numpy())
            if purpose == 'evaluate':
                labels.extend(batch['label'].cpu().numpy())
            all_probs.extend(probs.cpu().numpy())  # Store the softmax probabilities

    # Create a reverse mapping: {0: 'Joy', 1: 'Anger', ...}
    reverse_label_dict = {value: key for key, value in label_dict.items()}
    
    # Decode integers to emotions
    decoded_preds = [reverse_label_dict[pred] for pred in preds]
    if purpose == 'evaluate':
        decoded_labels = [reverse_label_dict[label] for label in labels]    
    
    # Create a DataFrame with texts, true labels, predictions, and probabilities
    test_preds = pd.DataFrame({
        'text': test_texts,
        'pred': decoded_preds,
        'probabilities': all_probs  # model's confidence in each class
    })

    if purpose == 'evaluate':
        test_preds['label'] = decoded_labels
    
    # Save results
    test_set_name = test_csv.split('.')[0]
    test_preds.to_csv(save_path + f'/{test_set_name}_{purpose}_{task}.csv', index=False)

    return preds, labels



def evaluate(preds, labels, label_dict):
    
    print("\nTest set results...", flush=True)
    
    # Print classification report
    print("\nClassification Report:", flush=True)
    print(classification_report(labels, preds, target_names=list(label_dict.keys())), flush=True)

    # Print confusion matrix
    conf_matrix = confusion_matrix(labels, preds)

    conf_matrix_df = pd.DataFrame(conf_matrix, index=list(label_dict.keys()), columns=list(label_dict.keys()))
    print("\nConfusion Matrix:", flush=True)
    print(conf_matrix_df, flush=True)



# Main function
def main(task, purpose, encoder, lowercase, test_csv, max_len, batch_size, model_path):
    
    freeze_encoder = True
    
    # create save_path
    encoder_name = encoder.split('/')[-1]
    dataset_name = test_csv.split('.')[0]
    save_path = f'./inference_eval/{task}/{encoder_name}_{dataset_name}'
    os.makedirs(save_path, exist_ok=True)

    set_seed() # use fixed seed (default=42) for reproducibility
    
    # Preprocess labels: Encode emotion labels (Joy, Anger, Sadness, Worry, Neutral, Surprise)
    filename = model_path + "/label_mapping.json"
    with open(filename, 'r') as json_file:
        label_dict = json.load(json_file)

    print("\nLoaded label mapping:", label_dict)
    
    # load data and clean texts
    test_df, original_test_texts = load_data(test_csv, lowercase, label_dict, purpose)
    
    
    # Initialize the tokenizer
    tokenizer_path = os.path.dirname(model_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path + "/tokenizer/", trust_remote_code=True, clean_up_tokenization_spaces=True)

    # create the dataloaders
    test_dataloader = create_dataloaders(test_df, tokenizer, max_len, batch_size, purpose)

    # set device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("\nGPU utilized...", flush=True)
    else:
        device = torch.device("cpu")
        print("\nCPU utilized...", flush=True)


    # Load the classifier
    model = model_module.Classifier(encoder, freeze_encoder, len(list(label_dict.keys())))
    
    model.load_state_dict(torch.load(model_path + "/model.pt", weights_only=True))
    
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    total_params /= 1e+6
    print(f"\nModel size (million parameters): {round(total_params)}", flush=True)


    preds, labels = inference(model, device, test_dataloader, label_dict, original_test_texts, test_csv, save_path, purpose, task)
    
    if purpose == 'inference':
        pass
    elif purpose == 'evaluate':
        evaluate(preds, labels, label_dict)
    else:
        raise ValueError("'purpose' argument values are inference/evaluate.")
    

    shutil.move(f"./inference_eval/{test_csv}", save_path + f"/{test_csv}")



# Function to parse arguments from cmd
def parse_arguments():
    
    parser = argparse.ArgumentParser()
    
    # Adding arguments
    parser.add_argument('--task', type=str, required=True)
    parser.add_argument('--purpose', type=str, required=True) # example='inference'
    parser.add_argument('--encoder', type=str, required=True)
    parser.add_argument('--lowercase', type=str, required=True) # example='true'
    parser.add_argument('--test_csv', type=str, required=True)
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--batch_size', type=int, required=True) # example=16
    parser.add_argument('--model_path', type=str, required=True)
    
    return parser.parse_args()



# Execute the script
if __name__ == "__main__":

    args = parse_arguments()

    if args.lowercase == 'true':
        args.lowercase = True
    elif args.lowercase == 'false':
        args.lowercase = False
    else:
        raise ValueError("'lowercase' argument values are true/false.")

    model_module = importlib.import_module(f"classifiers.{args.task}")

    t0 = time.time()

    main(args.task, args.purpose, args.encoder, args.lowercase, args.test_csv, 
         args.max_len, args.batch_size, args.model_path)

    print(f"\nTotal running time: {format_time(time.time() - t0)}\n", flush=True)


#######################################
