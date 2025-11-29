# Section 1: Library imports
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
import re

## Static Parameters
# MODEL_PATH = "Model/bert-base-uncased-sentiment-analysis-sst2"
# Use the model name from the Hugging Face Hub instead of a local path
MODEL_PATH = "textattack/bert-base-uncased-SST-2"




## section 3 Sentiment score

# text cleaning function
def clean_text(text):
    """
    Clean the input text by performing the following operations:
    1. Convert the text to lowercase.
    2. Remove all non-alphanumeric characters except spaces and semicolons.
    3. Replace multiple spaces with a single space and strip leading/trailing spaces.

    Args:
        text (str): The input text to be cleaned.

    Returns:
        str: The cleaned text.
    """
    try:
        # Convert text to lowercase
        text = text.lower()
        
        # Remove non-alphanumeric characters except spaces and semicolons
        text = re.sub(r'[^a-z0-9\s;/]', ' ', text)
        text = re.sub(r'\d+', ' ', text)
        
        # Replace multiple spaces with a single space and strip leading/trailing spaces
        text = re.sub(r'\s+', ' ', text).strip()
    except Exception as e:
        # If an exception occurs, pass silently (not recommended for debugging purposes)
        pass
    
    return text

## function to create model and tokenizer

def create_model(model_path):
    """
    Load a pre-trained tokenizer and model for sequence classification.

    This function initializes a tokenizer and a model from the specified 
    pre-trained model path. The tokenizer is used for text tokenization, 
    and the model is used for sequence classification tasks such as sentiment analysis.

    Args:
        model_path (str): The path to the pre-trained model directory or model name.

    Returns:
        tuple: A tuple containing:
            - tokenizer (transformers.PreTrainedTokenizer): The tokenizer for the model.
            - model (transformers.PreTrainedModel): The sequence classification model.
    """
    # Load the tokenizer from the pre-trained model path
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_path)
    
    # Load the model for sequence classification from the pre-trained model path
    model = AutoModelForSequenceClassification.from_pretrained(pretrained_model_name_or_path=model_path)
    
    return tokenizer, model

# function to chunk the text
def chunk_text(text, tokenizer, max_length):
    """
    Chunk the input text into smaller pieces based on the tokenizer's tokenization.

    This function splits the text into chunks such that each chunk contains a maximum 
    number of tokens specified by `max_length`. This is useful for processing long texts 
    that exceed the model's maximum input length.

    Args:
        text (str): The input text to be chunked.
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer used to tokenize the text.
        max_length (int): The maximum number of tokens allowed in each chunk.

    Returns:
        list: A list of text chunks, where each chunk is a string of tokens joined by spaces.
    """
    tokens = tokenizer.tokenize(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_length, len(tokens))
        chunks.append(tokens[start:end])
        start += max_length 
        if start >= len(tokens):
            break
    return [" ".join(chunk) for chunk in chunks]

# Function to perform sentiment analysis on chunks
def analyze_sentiment(text, tokenizer, model):
    """
    Perform sentiment analysis on the input text by processing it in chunks.

    This function splits the input text into chunks (if necessary), tokenizes each chunk, 
    and uses a pre-trained model to compute sentiment scores for each chunk. The sentiment 
    scores are returned as a list of probabilities.

    Args:
        text (str): The input text to analyze.
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer used for tokenization.
        model (transformers.PreTrainedModel): The pre-trained model for sequence classification.

    Returns:
        list: A list of sentiment scores for each chunk. Each score is a numpy array of 
              probabilities for each sentiment class.
    """
    # Chunk the text into smaller pieces with a maximum length of 512 tokens
    chunks = chunk_text(text, tokenizer, max_length=512)
    scores = []

    # Process each chunk
    for chunk in chunks:
        # Tokenize the chunk and prepare input tensors
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, padding=True, max_length=512)
        
        # Perform forward pass through the model
        outputs = model(**inputs)
        
        # Extract logits (raw model outputs)
        logits = outputs.logits
        
        # Apply softmax to convert logits into probabilities
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        
        # Append the probabilities for the current chunk
        scores.append(probs[0])

    return scores

# Function to aggregate sentiment scores considering sign
def aggregate_sentiment_with_sign(scores):
    """
    Aggregate sentiment scores by considering the sign of the sentiment.

    This function processes sentiment scores for each chunk of text, assigns a sign 
    based on whether the sentiment is negative or positive, and calculates the mean 
    signed score. It also determines the final sentiment label.

    Args:
        scores (list): A list of sentiment scores for each chunk. Each score is a list 
                       [prob_negative, prob_positive].

    Returns:
        tuple: A tuple containing:
            - mean_signed_score (float): The mean of the signed sentiment scores.
            - final_label (int): The final sentiment label (1 for positive, 0 for negative).
    """
    signed_scores = []

    # Process each score to assign a sign and calculate the signed score
    for score in scores:
        # Determine the sentiment sign: -1 for negative, +1 for positive
        sentiment_sign = -1 if np.argmax(score) == 0 else 1
        
        # Multiply the highest probability by its sign
        signed_scores.append(sentiment_sign * max(score))

    # Calculate the mean of the signed scores
    mean_signed_score = np.mean(signed_scores)

    # Determine the final sentiment label: 1 for positive, 0 for negative
    final_label = 1 if mean_signed_score > 0 else 0

    return mean_signed_score, final_label

## sentiment score function

def sentiment_score_calculation(text):
    """
    Calculate the sentiment score and label for the given text.

    This function cleans the input text, processes it using a pre-trained sentiment 
    analysis model, and aggregates the sentiment scores to compute a final score 
    and label.

    Args:
        text (str): The input text for sentiment analysis.

    Returns:
        tuple: A tuple containing:
            - final_score (float): The rounded mean signed sentiment score.
            - final_label (int): The final sentiment label (1 for positive, 0 for negative).
    """
    # Clean the input text
    text = clean_text(text)
    
    # Load the tokenizer and model
    tokenizer, model = create_model(MODEL_PATH)
    
    # Analyze sentiment for the text
    scores = analyze_sentiment(text, tokenizer, model)
    
    # Aggregate sentiment scores to calculate the final score and label
    final_score, final_label = aggregate_sentiment_with_sign(scores)
    
    # Return the rounded final score and the final label
    return round(final_score, 2), final_label
    
def display_sentiment(sentiment_label):
    if sentiment_label == 0:
        return "Negative Sentiment"
    elif sentiment_label == 1:
        return "Positive Sentiment"

## Section 5: Fuctions to calculate final output scores and recommendation messages
def final_output_sentiment_score(text):
    sentiment_score, sentiment_label =sentiment_score_calculation(text)
    display_message_2= display_sentiment(sentiment_label)

    return display_message_2, sentiment_score
