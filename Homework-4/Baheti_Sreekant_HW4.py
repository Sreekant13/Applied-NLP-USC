import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from sklearn.metrics import precision_recall_fscore_support
from seqeval.metrics import classification_report
from collections import defaultdict

import warnings
warnings.filterwarnings("ignore")

# Hyperparameters (as per assignment)
EMBEDDING_DIM = 100
HIDDEN_DIM = 256
LINEAR_DIM = 128
DROPOUT = 0.33
EPOCHS = 15
LEARNING_RATE = 0.1
MOMENTUM = 0.99
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4

# Check GPU availability
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# Paths to data files
glove_path = "data/glove.6B.100d.txt"
train_file = "data/train"
dev_file = "data/dev"
test_file = "data/test"

# We will define a dataset class for loading NER data
class NERDataset(Dataset):
    # We will initialize the dataset by reading and processing the input file
    def __init__(self, file_path, word2idx, tag2idx=None, is_test=False):
        self.sentences, self.labels = self._read_data(file_path, word2idx, tag2idx, is_test)

    # We will define a function to read data from a given file path
    def _read_data(self, file_path, word2idx, tag2idx, is_test):
        sentences, labels = [], []  # We will store sentences and their respective labels
        current_sentence, current_labels = [], []  # We will store the current sentence and labels as we process the file
        
        # Here we open the file and read it line by line
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()  # We remove any leading/trailing whitespace
                
                # Here we check for empty lines, which indicate sentence boundaries
                if not line:
                    if current_sentence:  # If we have accumulated words, we save the sentence
                        sentences.append(current_sentence)
                        if not is_test: labels.append(current_labels)  # We save labels only for non-test datasets
                        current_sentence, current_labels = [], []  # Reset the temporary storage for the next sentence
                    continue  # Move to the next line
                
                # We will split the line into components (word index, word, and optionally tag)
                parts = line.split()
                
                # Here we process test data, which only has word index and word
                if is_test and len(parts) == 2:
                    idx, word = parts
                    # We will convert words into indices using the word2idx dictionary, using '<UNK>' for unknown words
                    current_sentence.append(word2idx.get(word, word2idx['<UNK>']))
                
                # Here we process train/dev data, which includes word index, word, and tag
                elif not is_test and len(parts) == 3:
                    idx, word, tag = parts
                    # We will convert words into indices using word2idx, and tags into indices using tag2idx
                    current_sentence.append(word2idx.get(word, word2idx['<UNK>']))
                    current_labels.append(tag2idx[tag])
        
        # We will return the processed sentences and labels (or just sentences for test data)
        return sentences, labels if not is_test else sentences

    # We will define a function to return the total number of sentences in the dataset
    def __len__(self): return len(self.sentences)
    
    # We will define a function to retrieve a specific item (sentence and its labels if available)
    def __getitem__(self, idx):
        if self.labels: return torch.tensor(self.sentences[idx]), torch.tensor(self.labels[idx])
        return torch.tensor(self.sentences[idx])
    
# We will define a function to handle padding dynamically
def collate_fn(batch):
    # Here we check if the batch consists of test data (which is a tensor of sentences)
    if isinstance(batch[0], torch.Tensor):  # Test data
        sentences = [item for item in batch]  # We will extract sentences from the batch
        max_len = max(len(s) for s in sentences)  # We will determine the maximum sentence length in the batch
        
        # We will create a zero tensor to store padded sentences
        padded = torch.zeros(len(batch), max_len, dtype=torch.long)
        
        # Here we copy each sentence into the padded tensor
        for i, s in enumerate(sentences): 
            padded[i, :len(s)] = s
        
        return padded  # We will return the padded tensor for test data
    
    else:  # Here we handle train/dev data, which consists of both sentences and labels
        sentences, labels = zip(*batch)  # We will extract sentences and labels separately
        max_len = max(len(s) for s in sentences)  # We will determine the maximum sentence length in the batch
        
        # We will create zero tensors to store padded sentences and labels
        padded_sentences = torch.zeros(len(batch), max_len, dtype=torch.long)
        padded_labels = torch.full((len(batch), max_len), fill_value=-1, dtype=torch.long)
        
        # Here we copy each sentence and label sequence into the respective padded tensors
        for i, (s, l) in enumerate(zip(sentences, labels)):
            padded_sentences[i, :len(s)] = s
            padded_labels[i, :len(l)] = l

        return padded_sentences, padded_labels  # We will return the padded tensors for train/dev data
    
# We will define the BiLSTM model architecture
class BiLSTM_NER(nn.Module):
    # Here we initialize the BiLSTM model with embedding, LSTM, and classification layers
    def __init__(self, vocab_size, tagset_size, pretrained_embeddings=None):
        super().__init__()
        
        # We will create an embedding layer to convert word indices into dense vectors
        self.embedding = nn.Embedding(vocab_size, EMBEDDING_DIM, padding_idx=0)
        
        # If pretrained embeddings are provided, we initialize and freeze them
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = False  # We will freeze embeddings to retain pretrained knowledge
        
        # Here we define a bidirectional LSTM layer to capture both forward and backward context
        self.lstm = nn.LSTM(EMBEDDING_DIM, HIDDEN_DIM, bidirectional=True, 
                           num_layers=1, dropout=DROPOUT, batch_first=True)
        
        # We will use a linear layer to project the LSTM output into a lower-dimensional representation
        self.fc = nn.Linear(HIDDEN_DIM*2, LINEAR_DIM)
        
        # We apply an ELU activation function to introduce non-linearity
        self.elu = nn.ELU()
        
        # Finally, we define a classification layer that maps to the tagset size
        self.classifier = nn.Linear(LINEAR_DIM, tagset_size)
    
    # Here we define the forward pass of the model
    def forward(self, x):
        x = self.embedding(x)  # We convert input word indices to dense embeddings
        x, _ = self.lstm(x)  # We pass embeddings through the BiLSTM layer
        x = self.fc(x)  # We apply the linear transformation
        x = self.elu(x)  # We apply the ELU activation function
        return self.classifier(x)  # We output predictions for each token
    
# GloVe Handling with Case Sensitivity
def load_glove(glove_path, word2idx):
    # We initialize embeddings randomly within a small range (-0.25, 0.25)
    embeddings = np.random.uniform(-0.25, 0.25, (len(word2idx), EMBEDDING_DIM))
    
    # We ensure that the padding token has zero embedding
    embeddings[word2idx['<PAD>']] = np.zeros(EMBEDDING_DIM)
    
    # Here we create a dictionary to store the GloVe embeddings
    glove = defaultdict(list)
    
    # We open the GloVe file and read each line
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()  # We split the line into word and embedding values
            word = parts[0].lower()  # We convert the word to lowercase since GloVe is case-insensitive
            vector = np.array(parts[1:], dtype=np.float32)  # We extract and convert embedding values to a numpy array
            glove[word] = vector  # We store the word-vector mapping in our dictionary
    
    # Here we iterate over our vocabulary and replace embeddings if available in GloVe
    for word, idx in word2idx.items():
        if word == '<UNK>' or word == '<PAD>':  # We skip special tokens
            continue
        lword = word.lower()  # Convert word to lowercase for lookup in GloVe dictionary
        if lword in glove:
            embeddings[idx] = glove[lword]  # We replace the random embedding with the pre-trained GloVe embedding
    
    # We return the embeddings as a PyTorch tensor
    return torch.tensor(embeddings, dtype=torch.float)

# Evaluation with seqeval (Entity-Level)
def evaluate(model, dataloader, idx2tag):
    # We will set the model to evaluation mode
    model.eval()
    
    # Here we initialize lists to store true and predicted tags
    true_tags, pred_tags = [], []
    
    # We will disable gradient calculation for inference
    with torch.no_grad():
        for sentences, labels in dataloader:
            # We move sentences and labels to the appropriate device (CPU/GPU)
            sentences, labels = sentences.to(device), labels.to(device)
            
            # We will get the model outputs (logits)
            outputs = model(sentences)
            
            # We take the argmax to get the predicted class indices
            preds = torch.argmax(outputs, dim=-1).cpu().numpy()
            
            # Here we iterate over predictions and corresponding labels
            for pred, label in zip(preds, labels.cpu().numpy()):
                # We identify valid positions (where labels are not padding)
                valid = label != -1
                
                # We will convert indices back to tags using idx2tag mapping
                true = [idx2tag[l] for l, v in zip(label, valid) if v]
                pred = [idx2tag[p] for p, v in zip(pred, valid) if v]
                
                # We store the true and predicted tags
                true_tags.append(true)
                pred_tags.append(pred)
    
    # We will compute and return the classification report using seqeval
    return classification_report(true_tags, pred_tags, output_dict=True)

def train(model, train_loader, dev_loader, optimizer, idx2tag, model_path):
    # First, we define the loss function and tell it to ignore padding labels
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    
    # We also set up a scheduler that will reduce the learning rate if validation loss doesn't improve
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, verbose=True
    )

    # We initialize the best validation loss with a very high value
    best_val_loss = float('inf')

    # Now, we begin looping over each epoch
    for epoch in range(EPOCHS):
        # At the start of each epoch, we set the model into training mode
        model.train()
        total_loss = 0.0  # We reset the total loss counter for this epoch

        # Then, we loop through each batch in the training data
        for sentences, labels in train_loader:
            # We move both inputs and labels onto the correct device (GPU or CPU)
            sentences, labels = sentences.to(device), labels.to(device)
            
            # Before the backward pass, we need to zero out any previously accumulated gradients
            optimizer.zero_grad()
            
            # We pass the batch of sentences through the model to get the outputs
            outputs = model(sentences)
            
            # After this, we compute the loss between the outputs and the true labels
            loss = criterion(outputs.view(-1, outputs.shape[-1]), labels.view(-1))
            
            # We backpropagate the gradients from the loss through the model
            loss.backward()
            
            # Then we update the model’s parameters using the optimizer
            optimizer.step()
            
            # Finally, we add the batch loss to the total loss for the epoch
            total_loss += loss.item()

        # Once all batches are done, we calculate the average training loss for this epoch
        avg_train_loss = total_loss / len(train_loader)

        # Now, we set the model to evaluation mode before running on validation data
        model.eval()
        dev_loss = 0.0  # We initialize the total dev loss

        # We do not need to compute gradients during evaluation
        with torch.no_grad():
            for sentences, labels in dev_loader:
                # We move validation data to the correct device
                sentences, labels = sentences.to(device), labels.to(device)
                
                # We pass the dev sentences through the model
                outputs = model(sentences)
                
                # Then, we calculate the loss on the dev set
                loss = criterion(outputs.view(-1, outputs.shape[-1]), labels.view(-1))
                
                # We accumulate the dev loss across batches
                dev_loss += loss.item()

        # After evaluating all dev batches, we compute the average dev loss
        avg_dev_loss = dev_loss / len(dev_loader)

        # Next, we evaluate model predictions to compute precision, recall, and F1 score
        report = evaluate(model, dev_loader, idx2tag)
        f1 = report['macro avg']['f1-score']
        precision = report['macro avg']['precision']
        recall = report['macro avg']['recall']

        # We print the metrics for this epoch to monitor training progress
        print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}, Dev Loss: {avg_dev_loss:.4f}, "
              f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

        # After this, if the current dev loss is the best so far, we save the model weights
        if avg_dev_loss < best_val_loss:
            best_val_loss = avg_dev_loss
            torch.save(model.state_dict(), model_path)
            print(f"Saved best model to {model_path} (based on Dev Loss)")

        # Finally, we tell the scheduler to check whether learning rate needs to be reduced
        scheduler.step(avg_dev_loss)

# Main Execution
if __name__ == "__main__":
    # We will load data files and build vocabulary sets
    words = set()  # We initialize a set to store unique words
    tags = set()   # We initialize a set to store unique tags
    
    # We iterate over training and development files to collect words and tags
    for file in [train_file, dev_file]:
        with open(file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue  # We skip empty lines (sentence boundaries)
                parts = line.split()
                if len(parts) == 3:  # We ensure that the line contains word and tag
                    words.add(parts[1])  # We add the word to our vocabulary set
                    tags.add(parts[2])   # We add the tag to our tag set
    
    # We will create word-to-index and tag-to-index mappings
    word2idx = {word: i+2 for i, word in enumerate(words)}  # We assign unique indices to words
    word2idx['<PAD>'] = 0  # We assign index 0 for padding
    word2idx['<UNK>'] = 1  # We assign index 1 for unknown words
    tag2idx = {tag: i for i, tag in enumerate(tags)}  # We assign unique indices to tags
    idx2tag = {i: tag for tag, i in tag2idx.items()}  # We create reverse mapping for predictions
    
    # Print Vocabulary Size and Number of NER Tags
    print(f"Vocabulary Size: {len(word2idx)}")
    print(f"Number of NER Tags: {len(tag2idx)}")
    
    # We will create dataset instances for training, development, and test data
    train_dataset = NERDataset(train_file, word2idx, tag2idx)
    dev_dataset = NERDataset(dev_file, word2idx, tag2idx)
    test_dataset = NERDataset(test_file, word2idx, is_test=True)
    
    # We will create data loaders to facilitate batch processing
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    
    # Task 1: Train BiLSTM model without GloVe embeddings
    model1 = BiLSTM_NER(len(word2idx), len(tag2idx)).to(device)
    optimizer1 = optim.SGD(model1.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    train(model1, train_loader, dev_loader, optimizer1, idx2tag, "blstm1.pt")
    
    # Task 2: Train BiLSTM model with GloVe embeddings
    glove_embeddings = load_glove("data/glove.6B.100d.txt", word2idx)  # We load GloVe embeddings
    model2 = BiLSTM_NER(len(word2idx), len(tag2idx), glove_embeddings).to(device)
    optimizer2 = optim.SGD(model2.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    train(model2, train_loader, dev_loader, optimizer2, idx2tag, "blstm2.pt")
    
print("Checking train_loader contents:")
for batch in train_loader:
    print(batch)  # Ensure TRAIN data is loading
    break  # Only print one batch

print("Checking dev_loader contents")
for batch in dev_loader:
    print(batch)  # Ensure DEV data is loading
    break  # Only print one batch

print("Checking test_loader contents")
for batch in test_loader:
    print(batch)  # Ensure TEST data is loading
    break  # Only print one batch

def generate_predictions(model, data_loader, original_file, output_file, idx2tag, is_test=False):
    model.eval()  # We set the model to evaluation mode
    predictions = []  # We prepare a list to store formatted predictions

    with open(original_file, 'r', encoding='utf-8') as f:
        original_lines = [line.strip() for line in f]  # We read all lines from the original input file

    pointer = 0  # We initialize a pointer to track position in the original file

    with torch.no_grad():  # We disable gradient computation for inference
        for batch in data_loader:
            if isinstance(batch, tuple):
                sentences, labels = batch  # For dev/train data, extract both sentences and labels
            else:
                sentences = batch  # For test data, we only have sentences
                labels = None

            sentences = sentences.to(device)  # Move sentences to the correct device
            outputs = model(sentences)  # Forward pass through the model
            preds = torch.argmax(outputs, dim=-1).cpu().numpy()  # Take the highest scoring tag for each token
            sentences_cpu = sentences.cpu().numpy()  # Move input sentences to CPU for processing

            for i in range(len(sentences)):
                sentence = sentences_cpu[i]  # We pick one sentence at a time
                pred = preds[i]  # Corresponding predictions

                valid_len = (sentence != 0).sum()  # We calculate how many non-padding tokens are there
                tags = [idx2tag[p] for p in pred[:valid_len]]  # Map predicted indices to tag names

                tag_ptr = 0  # Initialize a pointer for the current sentence tags
                while pointer < len(original_lines):
                    line = original_lines[pointer]  # Get the current line from the original file
                    if not line:
                        predictions.append('\n')  # If line is empty, it's a sentence break
                        pointer += 1
                        break

                    parts = line.split()  # We will split the line into parts (word and possibly gold label)
                    if len(parts) < 2:
                        pointer += 1  # Also we skip malformed or incomplete lines
                        continue

                    pred_tag = tags[tag_ptr] if tag_ptr < len(tags) else 'O'  # We will get predicted tag or default to 'O'
                    tag_ptr += 1

                    predictions.append(f"{parts[0]} {parts[1]} {pred_tag}\n")  # WE will format the output line
                    pointer += 1  # and move to the next line in the original file

    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(predictions)  # We will then save all formatted predictions to the output file

    print(f"Saved predictions to {output_file}")  # And confirm completion

# Generate predictions after training
generate_predictions(model1, dev_loader, "data/dev", "dev1.out", idx2tag)
generate_predictions(model2, dev_loader, "data/dev", "dev2.out", idx2tag)

generate_predictions(model1, test_loader, "data/test", "test1.out", idx2tag, is_test=True)
generate_predictions(model2, test_loader, "data/test", "test2.out", idx2tag, is_test=True)