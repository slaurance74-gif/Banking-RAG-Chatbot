
import streamlit as st
import chromadb
from pypdf import PdfReader
from google import genai
from google.genai import errors
import uuid
import time

# 1. Application settings
st.set_page_config(
    page_title="Banking RAG Chatbot",
    page_icon="🏦"
)

st.title("🏦 Banking RAG Chatbot")
st.write("Upload bank PDF documents and ask questions.")

# 2. Connect to Gemini
client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)

# 3. Create a separate vector database collection for this browser session
@st.cache_resource
def get_database():
    return chromadb.PersistentClient(path="./chroma_db")


db = get_database()

if "document_collection_name" not in st.session_state:
    st.session_state.document_collection_name = f"bank_documents_{uuid.uuid4().hex}"

if "processed_documents" not in st.session_state:
    st.session_state.processed_documents = None

collection = db.get_or_create_collection(
    name=st.session_state.document_collection_name
)

# 4. Function to divide text into chunks
def create_chunks(text, chunk_size=800):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(
            words[i:i + chunk_size]
        )

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# 5. Upload PDF documents
uploaded_files = st.file_uploader(
    "Upload bank PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Documents"):

    if uploaded_files:
        document_signature = tuple(
            (pdf.name, getattr(pdf, "size", None))
            for pdf in uploaded_files
        )

        if st.session_state.processed_documents != document_signature:
            db.delete_collection(name=st.session_state.document_collection_name)
            collection = db.create_collection(
                name=st.session_state.document_collection_name
            )

            total_chunks = 0

            for pdf in uploaded_files:
                reader = PdfReader(pdf)

                for page_number, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    chunks = create_chunks(text)

                    for chunk in chunks:
                        collection.add(
                            ids=[str(uuid.uuid4())],
                            documents=[chunk],
                            metadatas=[{
                                "source": pdf.name,
                                "page": page_number + 1
                            }]
                        )
                        total_chunks += 1

            st.session_state.processed_documents = document_signature
            st.session_state.messages = []

            st.success(
                f"Successfully stored {total_chunks} chunks!"
            )
        else:
            st.info("These documents have already been processed.")

    else:
        st.warning("Please upload a PDF first.")


# 6. Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# 7. Ask questions
question = st.chat_input(
    "Ask about bank accounts, loans, interest rates..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        # Check whether documents exist
        if collection.count() == 0:

            answer = "Please upload and process a PDF document first."

        else:

            # 8. Retrieve relevant document chunks
            results = collection.query(
                query_texts=[question],
                n_results=min(4, collection.count())
            )

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]

            context = ""

            for doc, metadata in zip(documents, metadatas):

                context += (
                    f"\nSource: {metadata['source']}, "
                    f"Page: {metadata['page']}\n"
                    f"{doc}\n"
                )

            # 9. Prepare Gemini prompt
            prompt = f"""
            You are a strict document-based banking assistant.

            Answer ONLY from the provided context below.
            Do not use outside knowledge or make assumptions.
            The context may contain topically similar text that does not answer the question.

            If the relevant answer is not explicitly supported by the context,
            respond exactly:
            "Information not found in the given database."

            Context:
            {context}

            Question:
            {question}

            Give a simple and clear answer.
            If you answer, mention the source PDF and page number.
            """

            # 10. Generate answer with automatic retry
            answer = None

            for attempt in range(4):

                try:

                    response = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=prompt
                    )

                    answer = (
                        response.text or "No answer generated."
                    )

                    break

                except errors.ServerError:

                    if attempt < 3:

                        wait_time = 2 ** (attempt + 1)

                        st.warning(
                            f"Gemini is busy. Retrying in {wait_time} seconds..."
                        )

                        time.sleep(wait_time)

                    else:

                        answer = (
                            "Gemini is currently experiencing high demand. "
                            "Please try again later."
                        )

                except errors.APIError as e:

                    answer = f"Gemini API error: {e}"
                    break

        # 11. Display answer
        st.markdown(answer)

    # 12. Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
