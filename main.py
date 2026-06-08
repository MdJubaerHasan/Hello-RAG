from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import  GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Please put a .env file which has your GEMINI_API_KEY in the root directory
# Loading the variables from .env file

load_dotenv()

# Loading the raw text file

print("Loading the document....")
loader = TextLoader("story.txt")
document = loader.load()

# Chopping the text into smaller pieces (chunks)

print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = text_splitter.split_documents(document)

print(f"Successfully split the story into {len(chunks)} chunks")
print("---")
print("First chunk preview:", chunks[0].page_content)


print("Generating embeddings and building the vector store...")

# initialize the Google Gemini embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")

# Translate chunks to vectors and store them
vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="./chroma_db")

print("Vector store successfully created")


print("Setting up the retriever and LLM...")

# Initialize the LLM (The "Brain" that will write the final answer)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Set up our database to act as a retriever (grabbing top 3 chunks)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Create the strict instruction for the LLM
system_prompt = (

    "You are an assistant for the question-answering task."
    "Use the following pieces of retrieved context to answer the question."
    "if the answer is not in the context, say 'I don't know based on the text. "
    "\n\n"
    "Context: {context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# Chain the components together into a single pipeline
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# Ask the question

question = "What is the bestselling pastry and what does it taste like?"
print(f"\nQuestion: {question}")
print("Thinking...\n")

# Run the pipeline
response = rag_chain.invoke({"input": question})

print("---Final Answer---")
print(response["answer"])