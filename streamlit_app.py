import streamlit as st
from bookworm import streamlit_card
from wordcloud import WordCloud
import matplotlib.pyplot as plt


st.set_page_config(layout="wide")
st.title("Card viewer.", text_alignment="center")


# Initialize state variables.
if "info" not in st.session_state:
    st.session_state.info = {"waiting data input": "waiting data."}
if "lexdiv" not in st.session_state:
    st.session_state.lexdiv = {"waiting data input": "waiting data."}
if "topics" not in st.session_state:
    st.session_state.topics = {"waiting data input": "waiting data."}
if "entities" not in st.session_state:
    st.session_state.entities = {"waiting data input": "waiting data."}
if "summary" not in st.session_state:
    st.session_state.summary = "Awaiting input to summarize."
if "similar" not in st.session_state:
    st.session_state.similar = {"Waiting data  input.": "waiting data."}


def get_card():
    """
        Assigns all the data retrieved from the get_card()
        function to the state variables in the streamlit.

    Return:
        Does not return anything.
    """

    # Retrieve the value of book_id through the input field and button.
    book_id = st.session_state.book_id
    # Get the data from the get_card() function thorugh a customized function.
    card_info = streamlit_card(book_id)

    # Checking if the data retrieved is correct or is an error message.
    if isinstance(card_info, str):
        st.write(card_info)
        return
    # Assigning state variables with the data retrieved.
    st.session_state.info = card_info.get("info", {})
    st.session_state.lexdiv = card_info.get("lexdiv", {})
    st.session_state.topics = card_info.get("topics", {})
    st.session_state.entities = card_info.get("entities", {})
    st.session_state.summary = card_info.get("summary", "")
    st.session_state.similar = card_info.get("similar", [])


# Number input to receive a book_id variable.
book_id = st.number_input(
    "Card ID",
    min_value=1,
    max_value=80000,
    key="book_id",
)
# Executes the get_card() function to assign state variables with the book data.
st.button("Search", on_click=get_card)

# First container containing basic information about the book.
with st.container(border=True):
    with st.container(width=500, horizontal_alignment="center"):
        st.write(f'Title : {st.session_state.info.get("title")}')
        st.write(f'Author : {st.session_state.info.get("authors")}')
        st.write(f'Bookshelves : {st.session_state.info.get("bookshelves")}')
        st.write(f'Language : {st.session_state.info.get("language")}')
        st.write(f'Subjects : {st.session_state.info.get("subjects")}')

# Expander containing all the information retrieved.
with st.expander("Book card"):
    # Expander containing the summary.
    with st.expander("Summary"):
        st.markdown(
            st.session_state.summary,
        )
    # Column separating book metrics and word topics by chapter.
    col = st.columns(2, width="stretch")

    # Book metrics expander.
    with col[0].expander("Book metrics"):
        st.title("Book metrics:")
        st.table(
            st.session_state.lexdiv,
            border=True,
            width="content",
        )
    # Word topics by chapter expander.
    with col[1].expander("Word topics by chapter"):
        st.title("word topics by chapter:")
        st.table(st.session_state.topics, border=True, width="stretch")

    # Second column under the first one separating characters/locations table and similar books.
    col2 = st.columns(2, width="stretch")

    # Characters and locations expander.
    with col2[0].expander("Characters and locations"):
        st.title("Characters and locations:")
        st.table(
            {
                "Characters": st.session_state.entities.get("characters"),
                "Locations": st.session_state.entities.get("locations"),
            },
            width="stretch",
        )

    # Similar books expander.
    with col2[1].expander("Similar books"):
        st.title("Similar books:")
        st.table(st.session_state.similar, border=True, width="stretch")

# Wordcloud expander.
with st.expander("Wordcloud"):
    with st.container(width="stretch", horizontal_alignment="center"):
        wordcloud = WordCloud(width=800, height=400, background_color="white").generate(
            st.session_state.summary
        )

        fig, ax = plt.subplots(figsize=(20, 10))
        ax.imshow(wordcloud, cmap="plasma", interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
