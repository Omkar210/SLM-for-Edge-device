import re

def tokenize(text):
    """
    Beginner-Friendly Tokenizer:
    1. Strips leading and trailing quote characters typed in terminal.
    2. Converts text to lowercase.
    3. Splits text into individual words and punctuation marks using regex.
    """
    # Clean quote marks if user types quotes around query
    clean_text = text.strip().strip('"').strip("'")
    
    # Convert text to lowercase
    lower_text = clean_text.lower()
    
    # Extract words (including contraction apostrophes) and standalone punctuation
    tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", lower_text)
    
    # Return non-empty tokens
    return [token for token in tokens if token.strip()]
