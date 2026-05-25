import json
import numpy as np
from collections import defaultdict, Counter
from pathlib import Path

THRESHOLD = 2  # Rare word threshold
SMOOTHING = 1e-6  # Small value for smoothing

# Task 1: Vocabulary Creation
def create_vocab(train_file, threshold=THRESHOLD, vocab_file="vocab.txt"):
    word_counts = Counter()  # First we will initialize a Counter dictionary to store word frequencies

    # Then we will open the training file in read mode
    with open(train_file, 'r') as f:
        for line in f:  # We will iterate through each line in the file
            parts = line.strip().split('\t')  # We will split line into parts using tab as the delimiter
            if len(parts) == 3:  # We will ensure the line has exactly three parts (expected format)
                _, word, _ = parts  # We will extract the word (ignoring other parts)
                word_counts[word] += 1  # We will increment the count for the extracted word here

    vocab = {'<unk>': 0}  # We will initialize vocabulary with an unknown token <unk> at index 0
    index = 1  # We will start indexing words from 1 (since 0 is reserved for <unk>)
    unk_count = 0  # We will counter to track occurrences of words replaced by <unk>

    # Next step is to sort words by frequency in descending order and iterate over them
    for word, count in sorted(word_counts.items(), key=lambda x: x[1], reverse=True):
        if count >= threshold:  # We will see if word frequency meets or exceeds the threshold
            vocab[word] = index  # We will assign the word a unique index
            index += 1  # We will increment index for the next word
        else:
            unk_count += count  # If below threshold, than we will count occurrences as <unk> replacements

    # We will  now open the output vocabulary file in write mode
    with open(vocab_file, 'w') as f:
        # We will  write the <unk> token, its index, and total occurrences of rare words
        f.write(f"<unk>\t0\t{unk_count}\n")
        for word, idx in vocab.items():  # We will iterate over the vocabulary dictionary
            if word != "<unk>":  # We will skip <unk> since it's already written
                f.write(f"{word}\t{idx}\t{word_counts[word]}\n")  # We will write word, index, and frequency

    # Finally we will print summary statistics as asked in the assignment and
    print(f"Selected threshold for unknown words replacement: {threshold}")
    print(f"Total vocabulary size: {len(vocab)}")
    print(f"Total occurrences of '<unk>': {unk_count}")

    return vocab  # we will return the created vocabulary dictionary


# Task 2: Model Learning
def train_hmm(train_file, model_file="hmm.json"):
    transition_counts = defaultdict(Counter)  # transition_counts stores counts of tag transitions (previous tag → current tag)
    emission_counts = defaultdict(Counter)  # emission_counts stores counts of word emissions for each tag
    state_counts = Counter()  # state_counts stores counts of how often each tag appears

    # We will read the training file and count transitions and emissions for our model training
    with open(train_file, 'r') as f:
        prev_tag = None  # We need to keep track of the previous tag for transition counting so we will assign it as None
        for line in f:
            parts = line.strip().split('\t')  # We will split line into parts using tab as a delimiter
            if len(parts) == 3:  # We need to ensure that the format is a valid format (that is: ID, word, tag)
                _, word, tag = parts  # We will extract word and tag (only)
                emission_counts[tag][word] += 1  # We will count word occurrence for the given tag
                state_counts[tag] += 1  # We will count occurrences of this tag

                # If there is a previous tag, we will record the transition
                if prev_tag: 
                    transition_counts[prev_tag][tag] += 1
                # Else we will update prev_tag for the next iteration
                prev_tag = tag  
            # Else we will reset prev_tag when encountering an empty line (sentence boundary)
            else:
                prev_tag = None  

    # We will calculate transition probabilities here
    transition_probs = {}  # transition_probs Dictionary to store transition probabilities

    for prev_tag in transition_counts:  # We will iterate over each previous tag
        transition_probs[prev_tag] = {}  # We will initialize dictionary for this tag
        total_transitions = sum(transition_counts[prev_tag].values())  # Finally we will get total transitions from this tag
        
        for tag, count in transition_counts[prev_tag].items():  # We will iterate over each possible next tag and compute probability
            transition_probs[prev_tag][tag] = count / total_transitions  

    # We will calculate emission probabilities here
    emission_probs = {}  # emission_probs Dictionary to store emission probabilities

    for tag in emission_counts:  # We will iterate over each tag
        emission_probs[tag] = {}  # We will initialize dictionary for this tag
        total_emissions = state_counts[tag]  # Finally we will get total emissions for this tag
        
        for word, count in emission_counts[tag].items():  # We will iterate over each word emitted by the tag and compute probability
            emission_probs[tag][word] = count / total_emissions 

    # We will create the model dictionary containing transition and emission probabilities
    model = {
        "transition": transition_probs, 
        "emission": emission_probs
        }

    # Finally we will save the model to a JSON file(as asked in the assignment)
    with open(model_file, 'w') as f:
        json.dump(model, f, indent=4)  # We will save it with indentation for readability

    # We will also compute and print the required values as per the assignment
    # Calculate the total number of transition parameters
    num_transition_params = 0  
    for prev_tag in transition_probs:  # We will iterate over each previous tag in the transition probabilities
        num_transition_params += len(transition_probs[prev_tag])  # And will then count the number of possible next tags

    # Calculate the total number of emission parameters
    num_emission_params = 0  
    for tag in emission_probs:  # We will iterate over each tag in the emission probabilities
        num_emission_params += len(emission_probs[tag])  # And will then count the number of words emitted by the tag

    # Finally we will print the values as per the assignment asks
    print(f"Total number of transition parameters: {num_transition_params}")
    print(f"Total number of emission parameters: {num_emission_params}")
    
    return model  # And will return the trained model as a dictionary


# Step 3: Greedy Decoding
def greedy_decode(dev_file, model_file, output_file="greedy.out", top_k=3):
    # Firstly we will load the trained HMM model from the JSON file
    with open(model_file, 'r') as f:
        model = json.load(f)

    transition = model["transition"]  # We will fetch transition probabilities from the model
    emission = model["emission"]  # We will fetch emission probabilities from the model
    all_tags = list(emission.keys())  # We will fetch the list of all possible tags

    # We will compute tag priors (most frequently occurring tag in training data)
    # We will calculate tag frequencies by summing up all word emissions for each tag
    tag_frequencies = {}

    for tag in all_tags:  # We will iterate over all possible tags
        total_emissions = sum(emission[tag].values())  # We will add all the emission counts for this tag
        tag_frequencies[tag] = total_emissions  # And store the total count in the dictionary

    most_common_tag = max(tag_frequencies, key=tag_frequencies.get)  # Here we will find the most common tag

    # Open the development file for reading and the output file for writing here to store the data
    with open(dev_file, 'r') as f, open(output_file, 'w') as out:
        prev_tags = []  # We will store the top-K previous tags to improve context prediction
        for line in f:
            parts = line.strip().split('\t')  # We will split the line using tab as a delimiter
            if len(parts) == 3:  # We will check if the line contains (index, word, true_tag)
                idx, word, _ = parts  # We will extract the index and word; we will ignore the true tag

                # Check if the word is unseen (not present in any tag's emission probabilities)
                is_unseen = True  # We will assume the word is unseen by default

                for tag in all_tags:  # We will iterate through all possible tags
                    # If the word is found in any tag's emission list we will mark it as seen
                    if word in emission[tag]:  
                        is_unseen = False  
                        break  # We will add break  statement, since we dont need to check further, and will exit the loop

                # If the word is unseen, we will replace it with "<unk>"
                if is_unseen:
                    word = "<unk>"

                # For greedy, we will consider top-K previous tags to get better context
                best_tag = most_common_tag  # We will first default the best_tag to the most common tag
                best_prob = -float("inf")  # We will initialize the best probability with a very low value

                for tag in all_tags:  # We will iterate through all possible tags
                    # We will compute the transition probability by averaging over the top-K previous tags
                    # We will initialize transition score
                    total_transition_score = 0 
                    num_prev_tags = max(len(prev_tags), 1)  # We will ensure we don't divide by zero

                    # We will loop through each previous tag to compute the transition probability
                    for prev_tag in prev_tags:
                        transition_prob = transition.get(prev_tag, {}).get(tag, SMOOTHING)  # We will get probability, or use a small default value if missing
                        total_transition_score += transition_prob  # We will add the transition probability to the total

                    # We will normalize the transition score by dividing by the number of previous tags
                    transition_score = total_transition_score / num_prev_tags

                    emission_score = emission[tag].get(word, SMOOTHING)  # We will get emission probability or use a small default value

                    total_score = transition_score * emission_score  # here we will compute the total probability

                    if total_score > best_prob:  # If this tag has the highest probability so far, we will update it
                        best_prob = total_score
                        best_tag = tag

                # We will write the predicted tag to the output file
                out.write(f"{idx}\t{word}\t{best_tag}\n")

                # We will update the list of previous tags (only keep the most recent top-K tags)
                prev_tags.append(best_tag)
                if len(prev_tags) > top_k:
                    prev_tags.pop(0)
            else:
                out.write("\n")  # Else, we will write a newline to indicate a sentence boundary
                prev_tags = []  # And we will reset previous tags at the sentence boundary


# Step 4: Viterbi Decoding
def viterbi_decode(dev_file, model_file, output_file="viterbi.out"):
    # We will load the trained HMM model from the JSON file
    with open(model_file, 'r') as f:
        model = json.load(f)

    transition = model["transition"]  # We will extract transition probabilities
    emission = model["emission"]  # We will extract emission probabilities
    all_tags = list(emission.keys())  # We will get the list of all possible tags

    # Open the development file for reading and the output file for writing
    with open(dev_file, 'r') as f, open(output_file, 'w') as out:
        sentences = []  # We will use this list to store sentences
        current_sentence = []  # We will use this list for temporary storage for a single sentence

        # Read the input file and separate sentences
        for line in f:
            parts = line.strip().split('\t')  # We will split line into parts using tab as a delimiter
            if len(parts) == 3:  # If the line contains (index, word, true_tag)
                current_sentence.append((parts[0], parts[1]))  # We will store index and word
            else:  # Else, if the line is empty, it indicates a sentence boundary
                if current_sentence:
                    sentences.append(current_sentence)  # We will add completed sentence to the list
                current_sentence = []  # We will reset for the next sentence

        # We will process each sentence using the Viterbi algorithm
        for sentence in sentences:
            V = [{}]  # Viterbi matrix to store probabilities for each state at each time step
            path = {}  # Dictionary to store the best path for each tag

            # We will initialize base case (first word)
            for tag in all_tags:
                if sentence[0][1] in emission[tag]:
                    word = sentence[0][1]
                else:
                    word = "<unk>"
                V[0][tag] = emission[tag].get(word, 1e-6)  # We will assign emission probability or a small default value
                path[tag] = [tag]  # Initialize path for each tag
            
            # Viterbi algorithm: We will iterate over each word in the sentence
            for t in range(1, len(sentence)):
                V.append({})  # Create a new column in the Viterbi matrix
                new_path = {}  # Dictionary to store new best paths
                
                for curr_tag in all_tags:  # We will iterate over all possible tags for the current word
                    best_prob = -float("inf")  # Initialize the best probability with a very small value
                    best_prev_tag = None  # Variable to store the best previous tag

                    # We will iterate over all possible previous tags
                    for prev_tag in all_tags:
                        # We will retrieve transition probability from prev_tag to curr_tag (default to 1e-6 if missing)
                        transition_prob = transition[prev_tag].get(curr_tag, 1e-6)

                        # We will retrieve emission probability of the current word given curr_tag (default to 1e-6 if missing)
                        emission_prob = emission[curr_tag].get(sentence[t][1], 1e-6)

                        # We will compute the total probability by multiplying:
                        total_prob = V[t-1][prev_tag] * transition_prob * emission_prob

                        # We will update best probability and previous tag if this path is the best so far
                        if total_prob > best_prob:
                            best_prob = total_prob
                            best_prev_tag = prev_tag

                    # We will assign the best found probability and previous tag
                    prob, prev_tag = best_prob, best_prev_tag

                    V[t][curr_tag] = prob  # We will store the maximum probability for this tag at time step t
                    new_path[curr_tag] = path[prev_tag] + [curr_tag]  # We will update the best path

                path = new_path  # Finally we will update paths to the new best paths
            
            # We will find the best final tag by selecting the one with the highest probability
            best_tag = max(V[-1], key=V[-1].get)
            best_path = path[best_tag]  # We will retrieve the corresponding best path

            # We will write the results to the output file
            for i, (idx, word) in enumerate(sentence):
                out.write(f"{idx}\t{word}\t{best_path[i]}\n")
            out.write("\n")  # We will add a newline to separate sentences


def calculate_accuracy(dev_file, pred_file):
    correct, total = 0, 0  # We will initialize counters for correct predictions and total words
    
    # Open the development file and the predicted output file
    with open(dev_file, 'r') as dev, open(pred_file, 'r') as pred:
        dev_lines = dev.readlines()  # We will read all lines from the dev file
        pred_lines = pred.readlines()  # We will read all lines from the prediction file
        
        # We will iterate through both files line by line
        for dev_line, pred_line in zip(dev_lines, pred_lines):
            if dev_line.strip() and pred_line.strip():  # We will ignore empty lines
                dev_parts = dev_line.strip().split('\t')  # We will split the dev line into parts
                pred_parts = pred_line.strip().split('\t')  # We will split the predicted line into parts
                
                if len(dev_parts) == 3 and len(pred_parts) == 3:  # We will ensure both lines have index, word, and tag
                    _, _, dev_tag = dev_parts  # We will extract the true tag
                    _, _, pred_tag = pred_parts  # We will extract the predicted tag
                    
                    if dev_tag == pred_tag:  # If the predicted tag matches the true tag than we will increment correct count
                        correct += 1  
                    total += 1  # We will increment total word count for the denominator 
    
    # We will calculate accuracy percentage here
    accuracy = (correct / total) * 100 if total > 0 else 0
    print(f"Accuracy for {pred_file}: {accuracy:.2f}%")  # Print the accuracy
    return accuracy  # And return the accuracy value

# Main function
if __name__ == "__main__":
    train_file = "train"
    dev_file = "dev"
    test_file = "test"
    
    # Step 1: Create Vocabulary
    vocab = create_vocab(train_file)
    
    # Step 2: Train HMM Model
    model = train_hmm(train_file)
    
    # Step 3: Greedy Decoding
    greedy_decode(dev_file, "hmm.json")
    
    # Step 4: Viterbi Decoding
    viterbi_decode(dev_file, "hmm.json")
    
    greedy_out = "greedy.out"  
    viterbi_out = "viterbi.out"  
    greedy_accuracy = calculate_accuracy(dev_file, greedy_out)
    viterbi_accuracy = calculate_accuracy(dev_file, viterbi_out)