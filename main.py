
# from dotenv import load_dotenv
# load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_chroma import Chroma
from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
import streamlit as st
import os
import tempfile

#제목
st.title("ChatPDF")
st.write("---")

#파일업로드
uploaded_file = st.file_uploader("Choose a file", type=['pdf'])
st.write("---")


#loader
def pdf_to_document(uploaded_file):
    temp_dir = tempfile.TemporaryDirectory()
    temp_filepath = os.path.join(temp_dir.name, uploaded_file.name)
    with open(temp_filepath, "wb") as f:
        f.write(uploaded_file.getvalue())
    loader = PyPDFLoader(temp_filepath)
    pages = loader.load_and_split()
    return pages


#업로드되면 동작하는 코드
if uploaded_file is not None:
    pages = pdf_to_document(uploaded_file)

    #splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=20,
        length_function = len,
        is_separator_regex = False,
        )

    texts = text_splitter.split_documents(pages)

    #Embedding, 정보를 가져오는 역할
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-large")

    #load it into Chroma

    # db = Chroma.from_documents(texts, embeddings_model)
    db = FAISS.from_documents(texts, embeddings_model)
    st.header("PDF에게 질문해보세요!")
    
    #Question
    question = st.text_input("질문을 입력하세요.")
    
    if st.button("질문하기"):
        with st.spinner("답변 중..."):
            llm = ChatOpenAI(model="gpt-3.5-turbo",temperature=0, max_tokens=4095)
            qa_chain = RetrievalQA.from_llm(
                retriever=db.as_retriever(), llm=llm
            )
            result = qa_chain.invoke({"query": question})

            st.write(result["result"])
