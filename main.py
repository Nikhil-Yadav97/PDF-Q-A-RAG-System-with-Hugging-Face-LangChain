import os
import warnings
import logging
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from dotenv import load_dotenv


def format_mcq(text: str) -> str:
    """
    Converts raw LLM output into clean numbered multiple-choice format.
    Ensures each option starts on a new line and adds spacing.
    """
    lines = text.split("\n")
    clean_lines = []

    for line in lines:
        line = line.strip()
        if line:
            # Add bullet or number if missing
            if not line[0].isalnum():
                line = "- " + line
            clean_lines.append(line)

    return "\n".join(clean_lines)

# Load variables from .env
load_dotenv()
hf_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)

st.title("📄 PDF Q&A with LangChain")
st.write("Upload a PDF and ask questions about it.")

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # Load PDF and split into chunks
    loader = PyMuPDFLoader("temp.pdf")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    for doc in docs:
        chunks.extend(splitter.split_text(doc.page_content))

    # Embedding model and vectorstore
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_texts(
        chunks,
        embedding_model,
        persist_directory="./chroma_db"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # Hugging Face LLM
    llm = HuggingFaceEndpoint(
        repo_id="google/gemma-2-2b-it",
        task="text-generation",
        huggingfacehub_api_token=hf_token,
        temperature=0.3,
        max_new_tokens=256
    )
    model = ChatHuggingFace(llm=llm)
    parser = StrOutputParser()

    # Prompt templates
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are an AI assistant. Use the following context to answer the question.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
    )

    quiztemplate = PromptTemplate(
        input_variables=["context", "topic"],
        template="""
You are an AI assistant. Use the following context to generate some quiz questions on given topic: {topic}

Context:
{context}

Topic:
{topic}

Quiz:
"""
    )

    # Chains
    chain1 = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | model
        | parser
    )

    chain2 = (
        {"context": retriever, "topic": RunnablePassthrough()}
        | quiztemplate
        | model
        | parser
    )

    # User input
    query = st.text_input("Enter your question or quiz topic:")

    # Q&A button
    if st.button("Get Answer") and query.strip():
        answer = chain1.invoke(query)
        st.subheader("Answer")
        st.write(answer)
        st.success("Output Generated ✅")

    # Quiz button
    if st.button("Generate Quiz") and query.strip():
        quiz = chain2.invoke(query)
        st.subheader("Quiz")
        st.text(format_mcq(quiz))  # formatted output
        st.success("Quiz Generated Successfully ✅")
