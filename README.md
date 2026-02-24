# Aksa-Course-Assistant-v2 (Advanced RAG)

Bu proje, akademik dökümanlar ve ders notları üzerinde yüksek doğrulukla çalışan, yerel bir **Akademik Araştırma Asistanı**dır. v2.0 ile birlikte çok dilli embedding desteği ve sıkı atıf kuralları içeren bir asistan yapısına geçilmiştir.



## v2.0 Yenilikleri
* **Gelişmiş Embedding:** `multilingual-e5-large` modeli ile Türkçe ve İngilizce dökümanlarda üstün semantik anlama.
* **Akademik Atıf Sistemi:** Model, her cevabında kullandığı bilgiyi `[Kaynak: Dosya, Sayfa: X]` formatında belirtmek üzere programlanmıştır.
* **Özel Prompt Mühendisliği:** Halüsinasyonları (uydurma cevapları) önleyen, sadece bağlama (context) odaklanan sıkı talimat seti.
* **Optimize Edilmiş Parçalama:** `RecursiveCharacterTextSplitter` ile paragraf bütünlüğünü koruyan akıllı metin bölme.

##  Teknik Özellikler
* **LLM:** Ollama (Llama 3.1)
* **Embedding:** `intfloat/multilingual-e5-large` (HuggingFace)
* **Vector Store:** ChromaDB (Persist Optimized)
* **Framework:** LangChain & Streamlit
* **Donanım Hızlandırma:** CUDA / MPS (Apple Silicon) / CPU otomatik algılama.

## Gereksinimler
1.  **Ollama:** Arka planda çalışıyor olmalıdır (`ollama serve`).
2.  **Llama 3.1:** `ollama run llama3.1` ile modelin indirilmiş olması gerekir.
3.  **Python 3.10+**

##  Kurulum ve Başlatma

1.  **Repoyu yerelinize çekin:**
    ```bash
    git clone [https://github.com/karakuzuibrahim/Aksa-Course-Assistant-v2.git](https://github.com/karakuzuibrahim/Aksa-Course-Assistant-v2.git)
    cd Aksa-Academic-Assistant
    ```

2.  **Bağımlılıkları yükleyin:**
    ```bash
    pip install streamlit langchain langchain-community chromadb pypdf sentence-transformers torch
    ```

3.  **Dökümanları Yerleştirin:**
    * PDF dosyalarınızı projenin içindeki `./data` klasörüne atın.

4.  **Uygulamayı çalıştırın:**
    ```bash
    streamlit run app.py
    ```

##  Kullanım Rehberi
1.  **İndeksleme:** Uygulama açıldığında sol menüdeki **"Sistemi Kur / Veritabanını Güncelle"** butonuna tıklayın. Bu işlem dökümanlarınızı vektörleştirip `chroma_db_optimized` klasörüne kaydedecektir.
2.  **Soru-Cevap:** Araştırma sorunuzu girin. Asistan, dökümanlar arasından en alakalı **7 parçayı (k=7)** tarayarak size akademik bir özet sunacaktır.
3.  **Referans Kontrolü:** Cevabın altındaki **"Referans Alınan Pasajlar"** kısmından, modelin hangi metinlere dayanarak cevap verdiğini denetleyebilirsiniz.

