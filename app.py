import os
import anthropic
import chainlit as cl
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

CHROMA_DIR = "./chroma_db"
TOP_K = 4  # number of chunks to retrieve per question

# Load vector store once at startup
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
client = anthropic.Anthropic()


def retrieve_context(question: str) -> str:
    """Retrieve the most relevant chunks for a question."""
    docs = retriever.invoke(question)
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_prompt(context: str, question: str) -> str:
    return f"""You are a helpful assistant. Answer the user's question using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}"""


@cl.on_chat_start
async def start():
    await cl.Message(
        content="👋 Hi! I'm ready to answer questions about your PDF. Ask me anything!"
    ).send()


@cl.on_message
async def main(message: cl.Message):
    question = message.content

    # Step 1: Retrieve relevant chunks
    context = retrieve_context(question)

    # Step 2: Build prompt
    prompt = build_prompt(context, question)

    # Step 3: Stream response from Claude
    response = cl.Message(content="")
    await response.send()

    with client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            await response.stream_token(text)

    await response.update()
