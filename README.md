# Bookworm Project

Lightweight project giving out information about books listed in the [Project Gutenberg](https://www.gutenberg.org/) library using natural language processing in python.

## Contents :

This repository contains :
- bookworm : Main file. Used to output various information about a book using argparse.
- streamlit_app.py : Streamlit app. Used to run a card viewer that allows to better vizualize books' data. 

## How to use it :

1.  Clone the repository and go to the root of the project.
2.  Create a virtual environnement.
```bash
python -m venv env
source env/bin/activate        # Linux / Mac
env\Scripts\activate           # Windows
```
3. Install dependencies
```bash
pip install -r requirements.txt
```
4. Various options are available using a book's id :
- ```python bookworm.py --lexdiv <ID>``` - Returns various book metrics from the book chosen.
- ```python bookworm.py --topics <ID>``` - Returns topic words of each section of the book chosen.
- ```python bookworm.py --entities <ID>``` - Returns locations and characters from the book chosen.
- ```python bookworm.py --summarize <ID>``` - Returns a summary of the chosen book.
- ```python bookworm.py --similar <ID>``` -  Returns similar book titles to te book chosen based on several criterias.
- ```python bookworm.py --card <ID>``` - Returns a card containing of all the information above of the book chosen.
- ```python bookworm.py --compare_topics <ID>``` - Returns a comparison of the --topics function using LSA and LDA models.

5. To run the card viewer, simple execute at the root :<br>
``` streamlit run streamlit_app.py```

## How does it work?

1. --lexdiv (--bonus)

By first getting the book's content from the Gutenberg Project's website, we can split its text by tokens (or words if you like) in a list. From there, we can calculate various metrics such as 'tok' which is simply the how many are there in the text or 'typ' which is the number of unique words used throughout the text. <br>
List of metrics :
- TOK : Tokens - Total number of word tokens.
- TYP : Types - Number of unique word tokens.
- HAP : Hapax legomena -Number of word tokens occurring only once.
- TTR : Type-Token Ratio - Number of unique words tokens divided by number of word tokens.
- MWL : Mean Word length - Mean number of characters per word token.
- MWF : Mean Word Frequency - Number of word token divided by number of unique word tokens.

Additional metrics include :
- MSTTR : Mean Segmental Type-Token Ratio - Divides the text into segments to calculate the mean of the sum of their TTR. Less sensitive to long texts.
- MATTR : Moving average Type-Token Ratio -  Mean of the sum of the TTR of the window moving across the text. Less sensitive to long texts.
- MTLD : Measure of textual Lexical Diversity - Tracks the Type-Token Ratio (TTR) as it moves through the text word by word which is less sensitive to text length.
- Evenness : Shannon Evenness - Balance of word usage frequencies, from 0 to 1, with 1 meaning every word is used as often as the others.

![lexdiv_image](./img/lexdiv_diagram.png)

2. --topics

After retrieving and cleaning the book's text, we divide it into distinct sections (preferably by chapters, or falling back to large line breaks if chapter no find). Each section is then processed using a Count Vectorizer to convert the text into a matrix while filtering out common English stop words. Finally, an LDA model analyzes this matrix to extract the top 10 keywords that best describe the main topic of each section.

![topics_image](./img/topics_diagram.png)

3. --entities

As usual, getting the book's content from the Internet is the first thing that has to be done. Then, we have to load the model that will assign a label to each word that has been tokenized. By labelizing every word, we can finally iterate through every one of them to check which ones were labeled as characters or locations and assigns to different lists that will be displayed.

![entities_image](./img/entities_diagram.png)

4. --summarize

Similarly, the text is first split into chapters or, if not possible, into 10 equal blocks. We then extract and filter the sentences based on their length (between 20 and 150 characters) to avoid useless dialogues or excessively long phrases. Using a TF-IDF Vectorizer, we mathematically score each sentence based on the importance and rarity of its words. The highest-scoring sentences of each section are then selected and concatenated to generate a concise summary of the entire book.

![summarize_image](./img/summarize_diagram.png)

5. --similar

This time, we need to check first if there's already a cached dataset to avoid creating it once more. If not, a dataset based on the original dataset in on the website is created with specific rows and additional columns such as 'typ' for every book. Using this dataset, we vectorize the sum of every column of every row to create a matrix that we will compare to the value of the book chosen with cosine_similarity function. We finally take books with the highest values and display their titles.

![similar_image](./img/similar_diagram.png)

6. --card

This option allows the user to display in one go all of the above options in one dictionnary.

![card_image](./img/card_diagram.png)

7. --compare-topics

This option provides a side-by-side comparison between two different topic modeling algorithms: LDA (probability-based) and LSA (geometric vector-based). Using the same sectioning logic as the --topics argument, the text is fed into both a Count Vectorizer for the LDA model and a TF-IDF Vectorizer for the LSA model. After extracting the top 10 keywords from both method, the script uses mathematicals set operation to instantly compare the lists, displaying the common words found by both model as well as the unique words exclusive to each one.


![compare_topics_image](./img/compare_topics_diagram.png)

## Credits

This project was made by [Zephyr6352](https://github.com/Zephyr6352) and [Chompy0](https://github.com/Chompy0).


