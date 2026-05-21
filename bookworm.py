from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from nltk.tokenize import word_tokenize
from multiprocessing import Pool
from collections import Counter
from pathlib import Path
import en_core_web_sm
import pandas as pd
import numpy as np
import requests
import argparse
import math
import re
import json

nlp = en_core_web_sm.load()


parser = argparse.ArgumentParser(
    prog="Bookworm",
    description="Program using the Gutenberg project collection to retrieve numerous data about books.",
    epilog="Text at the bottom of help",
)
group = parser.add_mutually_exclusive_group()
group.add_argument(
    "--lexdiv",
    nargs="+",
    help="The --lexdiv <id> option returns various book metrics into a dictionary.",
)
group.add_argument(
    "--entities",
    nargs="+",
    help="The --entities <id> option returns locations and characters into lists into a dictionnary.",
)
group.add_argument(
    "--similar",
    nargs="+",
    help="The --similar <id> option returns book titles that appear to be similar to the book's id given.",
)
group.add_argument(
    "--card",
    nargs="+",
    help="The --card <id> option returns a book card featuring numerous information about a book.",
)
parser.add_argument(
    "--bonus",
    action="store_true",
    help="The --bonus extends already existing features by providing more elements and information depending on the option selected.",
)
# add an option --topics who work when this is written by the user
group.add_argument(
    "--topics",
    nargs="+",
)
# add an option --summarize who work when this is write by the user
group.add_argument(
    "--summarize",
    nargs="+",
)
group.add_argument(
    "--compare_topics",
    nargs="+",
)
# read and valid the order of the user
args = parser.parse_args()


def get_book_text(book_id, cleaned=False):
    """
    Gets the content of the book based on its id in the guteberg project website.
    It includes a header, the written text and the footer.

    Args :
        book_id (str) : numerical string character representing the id of the book in the gutenberg project.
        cleaned (int) : boolean to allow or not the removal of the header and footer of the content.

    Returns :
        str: the content of the book, with or without header/footer.
    """
    # Gets the content of the book with its id on Internet.
    try:
        url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
        print(f"Getting the book {book_id}'s content...")
        response = requests.get(url)

        # Checks whether the page is correct or not.
        if response.status_code != 200:
            raise ValueError("Invalid ID as input.")

        # Remove the header and footer if specified.
        if cleaned:
            print("Cleaning text...")
            return clean_text(response.text)
        else:
            return response.text
    except ValueError as e:
        print("Error :", e)
        exit()


def clean_text(text):
    """
    Removes the header and footer from the page's content.

    Arg:
        text (str) :

    Returns :
        The orignal content of the book/ what was written by the author.
    """
    # Searches where the orginal content starts.
    start_match = re.search(r"\*\*\* START OF [^\*]*\*\*\*", text)
    if start_match:
        text = text[start_match.end() :]

    # Searches where the orginal content ends.
    end_match = re.search(r"\*\*\* END OF [^\*]*\*\*\*", text)
    if end_match:
        text = text[: end_match.start()]

    # Strips the header and footer.
    text = re.sub(r"\s+", " ", text).strip()

    # Lower the text characters.
    text = text.lower()

    return text


def valid_input(arg):
    """
    Checks if the string given by the user is a numerical character or not.

    Args :
        arg (string): String the user has given in the args. It has to be an numerical character to suceed the test.

    Return :
        Returns a boolean of the result.
    """
    print("Checking input is valid...")

    # Checking if only one argument has been given.
    try:
        if len(arg) != 1:
            raise ValueError("Expected just 1 argument.")
        # Checking if the argument given can be converted to an int.
        if not is_int(arg[0]):
            raise ValueError("Argument is not int type.")
    except ValueError as e:
        print("Error :", e)
        exit()


def is_int(arg):
    """
    Checks whether or not the string given can be converted to an integer,
    hence verifying if the argument given is an integer.

    Args :
        arg (str) : Argument given from the CLI.

    Returns :
       Returns a boolean of the result.
    """
    # Tries to confirm arg is a numerical character by attempting to covert it to an int.
    try:
        int(arg)
        return True
    except ValueError:
        return False


def process_text(book_id):
    """
    Streamlining to directly get the "typ" field of a book's metrics,
    which is the number of unique words in a text.

    Args :
        book_id (str) : Numerical string character representing the id of the book in the gutenberg project.

    Return :
        Returns the number of unique words.
    """
    # Streamline the process by directly getting the text and its metrics.
    text = get_book_text(book_id)
    metrics = get_book_metrics(text)
    return metrics.get("typ")


def process_topic():
    """
    Streamlining to directly get the topics of a book.


    Args :
        ...

    Return :
        Returns ...
    """
    pass


# ------------------------------------------------------------------------------------- #


def extract_topics(text):
    """
    Extract the main topic (top 10 words) from each section of a book with using LDA

    Args:
        text (str): The cleaned text of the book.

    Returns:
        dict: A dictionary following the pattern {1: list[str], 2: list[str], ...}
              containing the top 10 keywords for each section
    """
    print("Extracting topics...")
    # split the text at every time we face a "chapter" word and ignore the start part that is not useful for us (the foreword)
    sections = re.split(r"\bchapter\b", text)[1:]
    # delete every section who dont have more than 1000  caractere for filter the sommary
    sections = [s for s in sections if len(s.strip()) > 1000]

    # if no section is find with the word "chapter" we do that :
    if not sections:
        # Split the text when we have 4 consecutive lines break (because when we have 4 consecutives lines break, its when we change the chapter in the gutemberg project site) and keep the big blocks
        sections = [
            s for s in re.split(r"(?:\n\s*){4,}", text) if len(s.strip()) > 1000
        ]
        # if the split fail we do that :
        if not sections:
            # we decide the entire book is only one section
            sections = [text]

    # Create a dictionnary empty for stores the key word of every chapter
    topics_dict = {}
    # Initialise the tool for count every word, this is the countvectorizer and we ignore the connecting word for a better ranking

    vectorizer = CountVectorizer(stop_words="english")
    # Run every section one by one, start with the number 1, because 0 is not a section and python always start with the 0
    for i, section in enumerate(sections, 1):
        try:
            # Split the section in sentence with the following characacters : . ! ? and only keep the sentence with more than 5 characters
            documents = [s for s in re.split(r"[.!?]+", section) if len(s.strip()) > 5]
            # If the list of sentences is empty we take the entire section for only one document, its avoid error
            if not documents:
                documents = [section]
            # Transform the senetence in a mathematical matrix, count every frequency of occurence of word s
            X = vectorizer.fit_transform(documents)
            # configure the LDA algorithm for extract only one unique theme
            lda = LatentDirichletAllocation(n_components=1, random_state=42)
            # train the lda algorithm on our matrix of word
            lda.fit(X)

            # extract the list with all vocabulary find by the vectorizer
            feature_names = vectorizer.get_feature_names_out()
            # Extract the rank of "important" word for the find theme
            topic = lda.components_[0]

            # sort the word by score and retrieve the index of the 10 more "important" word
            top_words_idx = topic.argsort()[:-11:-1]
            # Convert the matematical index in real word in the form of list
            top_words = [feature_names[idx] for idx in top_words_idx]
            # add the list of the 10 key word in the dictionnary for the chapter
            topics_dict[i] = top_words
        except ValueError:
            # if we have an mathematical error, (like if the text is empty) we assign a empty list
            topics_dict[i] = []

    # Return the final dictionnary with the theme and every chapter
    return topics_dict


def extract_summary(text):
    """
    Condense the text into a short summary by extracting the most relevant sentences

    Args:
        text (str): The cleaned text of the book

    Returns:
        str: A concatenated string of the best sentences representing the summary
    """
    print("Extracting summary...")

    # split the text when we face the word "chapter" and ignore the start part that is not useful for us (the foreword)
    sections = re.split(r"\bchapter\b", text)[1:]
    # keep only the block with more than 1000 characters
    sections = [s for s in sections if len(s.strip()) > 1000]

    # if the classic method of splitting fail :
    if not sections:
        # we calcul the necessary size for cut the book in 10 equal parts
        chunk_size = len(text) // 10
        # initialise the list which will contain this 10 parts
        sections = []
        # if the book is not empty :
        if chunk_size > 0:
            # we create a loop for create 10 slice
            for i in range(10):
                # calcul the index of the start of the slice
                start = i * chunk_size
                # calcul the final index, except for the last slice because its going to the end of the text
                end = (i + 1) * chunk_size if i < 9 else len(text)
                # add the cut slice to the list of sections
                sections.append(text[start:end])
        else:
            # if the calcul fail, we take all the text in a single text.
            sections = [text]
    # initialise a empty list for store the resume of every section
    final_summaries = []
    # run every sliced sections
    for section in sections:
        # separate the sentence, add a "." at the end of every sentence, filter the sentence : between 20 and 150 characters only
        sentences = [
            s.strip() + "."
            for s in re.split(r"[.!?]+", section)
            if 20 < len(s.strip()) < 150
        ]
        # if the section contens 2 sentence or less, we dont resume it, its not necessary
        if len(sentences) <= 2:
            # we put directly the sentence together
            summary = " ".join(sentences)
            # if the resume is empty
            if summary:
                # we clean the multiple space and we add the final list
                final_summaries.append(re.sub(r"\s+", " ", summary).strip())
            # run directly to the next section
            continue

        try:
            # we init the algorithm tf-idf for evaluate the importance of the words, rank word function
            vectorizer = TfidfVectorizer(stop_words="english")
            # we create the matrix of scores with tf-idf for every sentence of the section
            tfidf_matrix = vectorizer.fit_transform(sentences)

            # calcul the final score of every sentence in adding up the score of his word: the sentences with the most commons word will get less point than some sentences with a lot of rare words
            sentence_scores = np.array(tfidf_matrix.sum(axis=1)).flatten()

            # find the index of the 2 sentences having the best score of the chapter

            top_indices = sentence_scores.argsort()[-2:][::-1]
            # sort these 2 index for keep it in the chronologiqual order of reading
            top_indices.sort()
            # put one by one the 2 best sentence of the section and its the fnal resume of the section
            summary = " ".join([sentences[idx] for idx in top_indices])
            # if the resume exist :
            if summary:
                # clean the strange characters like a space weird and add the text to the global list
                final_summaries.append(re.sub(r"\s+", " ", summary).strip())
        except ValueError:
            # ignore the error and pass to the next chapter
            continue
    # join every paragraphs of the resume of every section, with a simple space beetween them, and give the final text
    return " ".join(final_summaries)


if args.topics or args.summarize:
    # download the book and clean the parasite text of gutenberg

    if args.topics:
        valid_input(args.topics)
        book_text = get_book_text(args.topics[0], cleaned=True)
    if args.summarize:
        valid_input(args.summarize)
        book_text = get_book_text(args.summarize[0], cleaned=True)

    # if --topics is activate
    if args.topics:
        # start the function of extraction theme on the text
        topics = extract_topics(book_text)
        # present the dictionnary of theme in the terminal
        print(topics)
    # if --summarize option is activate : same, start the extraction of the resume and present th etext in the terminal
    if args.summarize:
        summaries = extract_summary(book_text)
        print(summaries)

# ------------------------------------------------------------------------------------- #


def get_book_metrics(text):
    """
    Get various data about a book's text by tokenizing it and calculating.

    Args :
        text (str) : string containing the content of the book.

    Return :
        Returns a dictionnary containing different calculated data about the content of the book.
    """

    print("Calculating book metrics...")

    # Splits the content into words into a list.
    word_tokens = word_tokenize(text)
    lex_dict = {
        "tok": int,  # total number of word tokens
        "typ": int,  # number of unique word tokens
        "hap": int,  # number of word tokens occurring only once
        "ttr": float,  # number of unique words tokens divided by number of word tokens
        "mwl": float,  # mean number of characters per word token
        "mwf": float,  # number of word token divided by number of unique word tokens
    }
    lex_dict["tok"] = len(word_tokens)

    # Iterate to append once every unique word.
    unique_token_list = set(word_tokens)

    lex_dict["typ"] = len(unique_token_list)

    # Iterate to append words that occur only once.

    once_token_list = [word for word, c in Counter(word_tokens).items() if c == 1]
    lex_dict["hap"] = len(once_token_list)

    lex_dict["ttr"] = len(unique_token_list) / len(word_tokens)

    lex_dict["mwl"] = len("".join(word_tokens)) / len(word_tokens)

    lex_dict["mwf"] = len(word_tokens) / len(unique_token_list)

    return lex_dict


def get_msttr(text):
    """
    Gets the mean segmental type-token ratio of a given text,
    where the text is split into segments to avoid length bias.
    Args :
        text (str) : content of a text.

    Return :
        Returns the MSTTR of the text.
    """
    print("Calculating MSTTR...")

    # Tokenizes the text. ans setting up the segments' length.
    tokens = word_tokenize(text)
    n = 100

    # Splits the text into segments of n words long.
    split_tokens = [tokens[i : i + n] for i in range(0, len(tokens), n)]

    # Loops through each segment to compute its TTR.
    msttr_list = []
    for segment in split_tokens:
        unique_tokens = set(segment)
        ttr = len(unique_tokens) / len(segment)
        msttr_list.append(ttr)

    # Computes the MSTTR by getting the mean of the sum of TTRs.
    msttr = sum(msttr_list) / len(msttr_list)

    return msttr


def get_mattr(text):
    """
    Gets the measure of moving average type-token ratio or average ratio of window's unique words of a text.
    This means using a moving window throughout the text that will output the mean of the sum of these parts.

    Args :
        text (str) : content of a text.

    Return :
        Returns the mattr of the text.
    """
    print("Calculating MATTR...")

    # Tokenizes the text into words.
    tokens = word_tokenize(text)

    # word window setup.
    windows_ttr = []
    window_width = 50
    last_index = len(tokens) - window_width

    # Loops through the text by only taking into account words in the window,
    # then computes the window's TTR.
    # It then advances by one word and keeps doing it until the last_index variable has been reached.
    for start in range(last_index):
        window = tokens[start : start + window_width]
        wordCount = Counter(window)
        uniqueWords = list(wordCount.keys())
        ttr = (len(uniqueWords)) / (len(window))
        windows_ttr.append(ttr)

    # MATTR is equal to the mean of the sum of the windows' ttr.
    mattr = sum(windows_ttr) / len(windows_ttr)
    return mattr


def get_mtld(text):
    """
    Gets the measure of textual lexical diversity of a text.
    Keeps track of the ttr by adding word by word to a list.
    When it goes down under a certain threshold,
    it counts how many times by clearing the list and restarting until the end of the text.

    Args :
        text (str) : content of a text.

    Return :
        Returns the MTLD of the text which equalsto the total number of tokens divided
        by the number fo types the ttr went under the threshold.
    """
    print("Calculating MTLD...")

    # Setting up a threshold and splitting up the text into words.
    threshold = 0.72
    words = text.split()
    total_words = len(words)

    # Initializing factors (times the ttr went under the threshold) and tokens (number of words) variables and types list to contain only unique words.
    factors = 0
    types = set()
    tokens = 0

    # Adding word by word to the types list until the ttr of this list goes under the threshold,
    # in which case it clears the list and the number of tokens while continuing this process until the end.
    # It stores each time this happens in factors.
    for word in words:
        tokens += 1
        types.add(word)

        ttr = len(types) / tokens

        if ttr < threshold:
            factors += 1
            types = set()
            tokens = 0

    # At the end of the text, the last segment that does not go under the threshold
    # also gets added.
    if tokens > 0:
        ttr = len(types) / tokens
        factors += (1 - ttr) / (1 - threshold)

    # Total number of factors divided by the number of factors is equal to the mtld.
    mtld = total_words / factors
    return mtld


def get_evenness(text):
    """
    Gets the evenness of a text, which is between 0 and 1.
    The more it nears 1, the more each distinct word has a the same number of appearance in the text.

    Args :
        text (str) : content of a text.

    Return :
        Returns the evenness of the text.
    """
    # Splitting text into words and storing its length.
    words = text.split()
    total_words = len(words)

    # Counts occurence of every word and store number of unique words in the text.
    word_freqs = Counter(words)
    distinct_word_count = len(word_freqs)

    # Computing Shannon entropy which is the product of the probability of every word in the text and its logarithm.
    entropy = 0
    for count in word_freqs.values():
        probability = count / total_words
        entropy -= probability * math.log(probability)

    # Computing evenness which equals to entropy divided by the number of unique words in the text.
    evenness = entropy / math.log(distinct_word_count)
    return evenness


def get_adv_metrics(text):
    """
    Gets various advanced metrics from a given text.

    Args :
        text (str) : content of a text.

    Return :
        Returns a dictionnary containing the MSTTR, MATTR, TMLD and evenness of the given text.
    """
    return {
        "MSTTR": get_msttr(text),
        "MATTR": get_mattr(text),
        "MTLD": get_mtld(text),
        "Evenness": get_evenness(text),
    }


if args.lexdiv:
    try:

        valid_input(args.lexdiv)
        # Gets only the content of the book.
        text = get_book_text(args.lexdiv[0], True)
        if args.bonus:
            print(get_adv_metrics(text))
        print(get_book_metrics(text))

    except ValueError as e:
        print("Error :", e)


# ---------------------------------------------------------------------------------------- #


def get_entities(text):
    """
    Get the characters and locations from a text's book.

    Args :
        text (str) : string containing the context of the book.

    Return :
        Returns a dictionnary with a character field and a location field.
    """

    print("Getting entities...")
    entities_dict = {"characters": list[str], "locations": list[str]}
    character_list = set()
    location_list = set()

    # Loads the model.
    nlp.max_length = 5000000

    # Tries to assign a label to every word.
    doc = nlp(text)
    # Iterate through the tuple containing words and their label, adding only persons and locations to lists.
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            character_list.add(ent.text.strip())
        if ent.label_ == "GPE" or ent.label_ == "LOC":
            location_list.add(ent.text)

        entities_dict["characters"] = list(character_list)
        entities_dict["locations"] = list(location_list)

    return entities_dict


if args.entities:
    try:

        valid_input(args.entities)
        text = get_book_text(args.entities[0], True)
        print(get_entities(text))
    except ValueError as e:
        print("Error :", e)

# ---------------------------------------------------------------------------------------- #


def create_custom_catalog():
    """
    Creates a custom_catlog.csv from the original PG's dataset containing specific rows
    and additional columns such as typ (number of unique words).

    Args :
        ...
    Return :
        Returns nothing. Only creates a .csv in the cache folder.
    """
    print("Creating custom catalog...")

    # ids of the books that have to be included in the similar function.
    custom_catalog_list = [
        11,
        12,
        16,
        35,
        36,
        55,
        84,
        108,
        113,
        120,
        159,
        164,
        236,
        345,
        834,
        863,
        1661,
        61262,
        68283,
        69087,
        70114,
    ]

    # Gets the already-made dataset from the PG's website.
    catalog_df = pd.read_csv(
        "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv", nrows=71_000
    )

    # Creating a dataset from the original with only rows that we need.
    custom_catalog = catalog_df[catalog_df["Text#"].isin(custom_catalog_list)].copy()

    # Multiprocessing on the list of ids.
    text_ids = custom_catalog["Text#"].tolist()

    # Computes the 'typ' column for every entry in the dataset through multiprocessing.
    with Pool(21) as p:
        values_list = p.map(process_text, text_ids)

    # Assigns the results to the column.
    custom_catalog["typ"] = values_list

    # Create a cached dataset to avoid computing this process everytime.
    custom_catalog.to_csv("./cache/custom_catalog.csv", index=False)


def get_similar_books(book_id):
    """
    Get similar books to the book's id given, using the title,
    category, bookshelves, and the number of unique words in the text.

    Args :
        book_id (str) : Numerical string character representing the id of the book
        in the gutenberg project.

    Return :
        Returns a list containing titles of the 5 most similar books.
    """
    print("Getting similar books...")
    # Checks if there is a cached dataset.
    my_file = Path("./cache/custom_catalog.csv")
    if not my_file.is_file():
        # Creates a dataset with the data needed to compare books.
        create_custom_catalog()

    # Gets the cached dataset.
    custom_catalog = pd.read_csv("./cache/custom_catalog.csv")

    # If the id of the book the user gives is not in the dataset, returns an empty list.
    if int(book_id) not in custom_catalog["Text#"].to_list():
        return []

    # Merge every column into a single string.
    custom_catalog["text"] = (
        custom_catalog["Title"].fillna("")
        + " "
        + custom_catalog["Subjects"].fillna("")
        + " "
        + custom_catalog["Bookshelves"].fillna("")
        + " "
        + custom_catalog["typ"].fillna("").astype(str)
    )

    # Transforms every value in the column to vectors with a text vectorizer to form a matrix.
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(custom_catalog["text"])

    # Gets the specified book's position based on the index of the id.
    book_index = custom_catalog[custom_catalog["Text#"] == int(book_id)].index[0]
    book_position = custom_catalog.index.get_loc(book_index)

    # Compares all books vectors to the book specified.
    scores = cosine_similarity(tfidf_matrix[book_position], tfidf_matrix)[0]

    # Enumerates the scores' list to be able to be able to link each result to its book.
    scores_list = scores.tolist()
    scores_list = list(enumerate(scores_list))

    # Sorts it by descending order to obtain the highest results at the beginning.
    scores_list = sorted(scores_list, key=lambda x: x[1], reverse=True)

    # Retrieves the 5 first highest values to obtain titles of the corresponding books.
    similar_book_list = []
    for pos, _ in scores_list[1:6]:
        similar_book_list.append(custom_catalog.iloc[pos]["Title"])

    return similar_book_list


if args.similar:
    try:
        valid_input(args.similar)
        print(get_similar_books(args.similar[0]))

    except ValueError as e:
        print("Error :", e)

# ---------------------------------------------------------------------------------------- #


def get_info(book_id):
    """
    Get specific information about a book contained in the OG's dataset online.

    Args :
        book_id (str) : Numerical string character representing the id of the book in the gutenberg project.

    Return :
        Returns a dictionnary containing the title, the author and the bookshelves of the book.
    """
    print("Getting info about the book...")

    # Gets the already-made dataset from the PG's website.
    catalog_df = pd.read_csv(
        "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv", sep=","
    )
    # Locates the row of the specified book through the id.
    row = catalog_df.loc[catalog_df["Text#"] == int(book_id)]

    # If the book does not exists, information about it neither.
    if row.empty:
        return {}

    # Gets the first result.
    row = row.iloc[0]

    # Assigns the corresponding data.
    info_dict = {
        "id": str(row["Text#"]),
        "authors": row["Authors"],
        "bookshelves": row["Bookshelves"],
        "title": row["Title"],
        "language": row["Language"],
        "subjects": row["Subjects"],
    }
    return info_dict


def get_card(book_id):
    text = get_book_text(book_id, True)
    card_dict = {
        "info": get_info(book_id),
        "lexdiv": get_book_metrics(text),
        "topics": extract_topics(text),
        "entities": get_entities(text),
        "summary": extract_summary(text),
        "similar": get_similar_books(book_id),
    }

    return card_dict


if args.card:
    valid_input(args.card)
    print(get_card(args.card[0]))


# ---------------------------------------------------------------------------------------- #


def compare_topic_models(text):
    """
    Compare the results of LDA and LSA topics modeling algorithms on the text

    Args:
        text : T
        he cleaned text of the book

    Returns:
        dict: a dictionary containing the results of the two models

    """

    # split the text when we face the word "chapter" and ignore the foreword
    sections = re.split(r"\bchapter\b", text)[1:]
    # keep only the blocks with more than 1000 characters
    sections = [s for s in sections if len(s.strip()) > 1000]

    # if the classic method of splitting fails :
    if not sections:
        # split by 4+ consecutive newlines and keep big blocks
        sections = [
            s for s in re.split(r"(?:\n\s*){4,}", text) if len(s.strip()) > 1000
        ]
        # if the second split fails :
        if not sections:
            # treat entire text as one single section
            sections = [text]

    # create a dictionary to store both models' results
    results = {"LDA": {}, "LSA": {}}

    # init CountVectorizer for LDA, its couting the occurrence of words and remove stop words
    count_vectorizer = CountVectorizer(stop_words="english")
    # init TfidfVectorizer for LSA its evaluate the "word importance" and remove stop words
    tfidf_vectorizer = TfidfVectorizer(stop_words="english")

    # run every section one by one, start with 1 because 0 is not a section
    for i, section in enumerate(sections, 1):
        try:
            # separate the section into sentences and filter short one
            documents = [s for s in re.split(r"[.!?]+", section) if len(s.strip()) > 5]
            # if no valid sentences, take the entire section as one document
            if not documents:
                documents = [section]

            # lda implementation
            # transform sentences into a matrix of word counts
            X_count = count_vectorizer.fit_transform(documents)
            # configure and train the LDA algorithm for 1 unique theme
            lda = LatentDirichletAllocation(n_components=1, random_state=2)
            lda.fit(X_count)
            # extract vocabulary and sort the top 10 words for LDA
            feature_names_lda = count_vectorizer.get_feature_names_out()
            top_words_idx_lda = lda.components_[0].argsort()[:-11:-1]
            results["LDA"][i] = [feature_names_lda[idx] for idx in top_words_idx_lda]

            # lsa implementation
            # transform sentences into a matrix of word importance
            X_tfidf = tfidf_vectorizer.fit_transform(documents)
            # configure and train the lsa  algorithm for 1 unique theme
            lsa = TruncatedSVD(n_components=1, random_state=2)
            lsa.fit(X_tfidf)
            # extract vocabulary and sort the top 10 words for LSA (same way lda and lsa)
            feature_names_lsa = tfidf_vectorizer.get_feature_names_out()
            top_words_idx_lsa = lsa.components_[0].argsort()[:-11:-1]
            results["LSA"][i] = [feature_names_lsa[idx] for idx in top_words_idx_lsa]

        except ValueError:
            # if a mathematical error occurs, assign empty lists for this chapter
            results["LDA"][i] = []
            results["LSA"][i] = []

    return results


# if --compare_topics option is activated :
if args.compare_topics:
    # start the comparison function on the text

    valid_input(args.compare_topics)
    text = get_book_text(args.compare_topics[0], cleaned=True)

    comparison = compare_topic_models(text)
    print("\n=== TOPIC MODELING COMPARISON LDA vs LSA ===\n")

    # iterate through the chapters in the dictionary
    for chapter in comparison["LDA"]:
        lda_words = comparison["LDA"][chapter]
        lsa_words = comparison["LSA"][chapter]

        # skip the display if both lists are empty
        if not lda_words and not lsa_words:
            continue

        # find words present in BOTH models using set intersection
        common_words = set(lda_words).intersection(set(lsa_words))
        # find words exclusively found by LDA
        lda_unique = set(lda_words) - set(lsa_words)
        # find words exclusively found by LSA
        lsa_unique = set(lsa_words) - set(lda_words)

        # print the formatted results and statistics for the section
        print(f"--- Section {chapter} ---")
        print(f"LDA : {lda_words}")
        print(f"LSA : {lsa_words}")
        print(f"Common words ({len(common_words)}/10) : {list(common_words)}")
        print(f"Unique to LDA : {list(lda_unique)}")
        print(f"Unique to LSA : {list(lsa_unique)}\n")

# ---------------------------------------------------------------------------------------- #


def streamlit_card(book_id):
    if streamlit_valid_input(book_id):
        return get_card(book_id)
    else:
        return "Error : Invalid ID as input."


def streamlit_valid_input(input):
    """
    Checks if the string given by the user is a numerical character or not.

    Args :
        arg (string): String the user has given in the args. It has to be an numerical character to suceed the test.

    Return :
        Returns a boolean of the result.
    """
    print("Checking input is valid...")

    # Checking if the argument given can be converted to an int.
    if not is_int(input):
        return False
    return True
