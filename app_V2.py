import streamlit as st
import os
import torch

from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from langchain.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate

# --- Sayfa Ayarları ---
st.set_page_config(page_title="Aksa Dersleri Asistanı", layout="wide")

# --- Sabit Ayarlar ---
PERSIST_DIRECTORY = "./chroma_db_optimized"  
SOURCE_DIRECTORY = "./data"     
MODEL_NAME = "llama3.1"            

# --- Embedding Modeli Seçimi 
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"


st.title(f"Aksa Dersleri - Akademik Asistan (v2.0)")

# --- Özel Prompt Şablonu ---
custom_prompt_template = """
Sen uzman bir akademik asistansın. Aşağıdaki "Bağlam" (Context) bilgisini kullanarak soruyu cevapla.

ÖNEMLİ KURALLAR:
1. Sadece verilen bağlamı kullan. Genel bilgini kullanma.
2. Bağlamda bilgi yoksa "Bu bilgi sağlanan dökümanlarda bulunmuyor." de.
3. Terminoloji Sözlüğü: "Kudüs", "Beytülmakdis", "İliya", "Ursalim" ve "Aelia" terimlerinin hepsi AYNI YERİ (Kudüs şehrini) ifade eder.
4. ATIF KURALI: Cevabında kullandığın her bilginin sonuna mutlaka [Kaynak: DosyaAdı, Sayfa: X] formatında atıf yap.

Bağlam:
{context}

Soru:
{question}

Cevap:
"""

QA_CHAIN_PROMPT = PromptTemplate.from_template(custom_prompt_template)

# --- Yan Menü ---
with st.sidebar:
    st.header(" Veri İşleme Merkezi")
    st.info(f"Model: {MODEL_NAME} | Emb: E5-Large")
    
    if st.button("Sistemi Kur / Veritabanını Güncelle"):
        with st.spinner("PDF'ler optimize ediliyor ve 'E5-Large' ile vektörleniyor..."):
            try:
                # 1. Yükleme
                if not os.path.exists(SOURCE_DIRECTORY):
                    os.makedirs(SOURCE_DIRECTORY)
                
                loader = PyPDFDirectoryLoader(SOURCE_DIRECTORY)
                data = loader.load()
                
                if not data:
                    st.warning("Klasör boş! Lütfen PDF ekleyin.")
                else:
                    # 2. Optimize Edilmiş Parçalama 
                    # chunk_size biraz küçültüldü ama overlap artırıldı (Bağlam kaybını önlemek için)
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1200, 
                        chunk_overlap=250,
                        separators=["\n\n", "\n", ". ", " ", ""] # Paragraf bütünlüğünü korumaya çalışır
                    )
                    all_splits = text_splitter.split_documents(data)
                    
                    # 3. Embedding
                    device_target = 'cuda' if torch.cuda.is_available() else 'cpu'
                    embedding_model = HuggingFaceEmbeddings(
                        model_name=EMBEDDING_MODEL_NAME,
                        model_kwargs={'device': device_target}
                    )
                    
                    # 4. Veritabanı (Chroma)
                    vectorstore = Chroma.from_documents(
                        documents=all_splits,
                        embedding=embedding_model,
                        persist_directory=PERSIST_DIRECTORY
                    )
                    
                    st.success(f" İşlem Tamam {len(all_splits)} veri parçası indekslendi.")
            
            except Exception as e:
                st.error(f"Hata: {e}")

# --- Sohbet Ekranı ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Araştırma sorunuzu girin..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        if not os.path.exists(PERSIST_DIRECTORY):
            st.error("Veritabanı bulunamadı. Lütfen önce kurulumu yapın.")
        else:
            try:
                # Modelleri Yükle
                device_target = 'cuda' if torch.cuda.is_available() else 'cpu'
                embedding_model = HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL_NAME,
                    model_kwargs={'device': device_target}
                )
                
                vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embedding_model)
                
                llm = ChatOllama(
                    model=MODEL_NAME,
                    temperature=0.1, # Daha tutarlı cevaplar için düşürdük
                    base_url="http://localhost:11434"
                )
                
                # Retrieval Zinciri 
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=vectorstore.as_retriever(
                        search_type="similarity",
                        search_kwargs={"k": 7}
                    ),
                    return_source_documents=True,
                    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT} 
                )
                
                # Cevap Üret
                with st.spinner("Akademik kaynaklar taranıyor..."):
                    response = qa_chain.invoke({"query": prompt})
                
                answer = response['result']
                source_docs = response['source_documents']
                
                message_placeholder.markdown(answer)
                
                # Kanıt Kısmı
                with st.expander("🔍 Referans Alınan Pasajlar"):
                    seen_sources = set()
                    for doc in source_docs:
                        # Aynı sayfayı tekrar tekrar göstermemek için filtre
                        source_id = f"{doc.metadata.get('source')} - S{doc.metadata.get('page')}"
                        if source_id not in seen_sources:
                            st.markdown(f"**📄 {os.path.basename(doc.metadata.get('source', 'Bilinmiyor'))}** (Sayfa: {doc.metadata.get('page', 0)})")
                            st.caption(f"Letin: ...{doc.page_content[:300]}...")
                            seen_sources.add(source_id)

                st.session_state.messages.append({"role": "assistant", "content": answer})
                
            except Exception as e:
                st.error(f"Sistem Hatası: {e}")