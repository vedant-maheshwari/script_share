"""
Advanced Cross-Encoder Multi-Vector RAG Pipeline for SVD Attention Intervention Experiments
=========================================================================================
This script utilizes:
1. PyMuPDF4LLM for rich markdown extraction (preserving tables).
2. Parent-Child Multi-Vector Retrieval: Splitting into dense Parent chunks (for the LLM)
   and granular Child chunks (to eliminate Semantic Dilution during retrieval).
3. Hybrid Search: BM25 (Sparse) + FAISS (Dense) over the Child chunks.
4. Cross-Encoder Reranking: Recalibrating the massive reconstituted Parent chunks against the prompt.

DEPENDENCIES:
    pip install langchain langchain-community langchain-huggingface sentence-transformers faiss-cpu pymupdf4llm rank_bm25
"""

import os
import json
import uuid
import pymupdf4llm
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

PDF_PATH = "/Users/vedantmaheshwari/.gemini/antigravity/scratch/neurIPS_BTL/nihms-1917198.pdf"
OUTPUT_JSON = "./rag_augmented_prompts.json"

# Semantic Parent Chunks (passed to LLM)
PARENT_CHUNK_SIZE = 2500       
PARENT_CHUNK_OVERLAP = 250     

# Granular Child Chunks (indexed for Vector/BM25 Search)
CHILD_CHUNK_SIZE = 400
CHILD_CHUNK_OVERLAP = 50

# Retrieval & Reranking Strategy
CHILDREN_TO_FETCH_PER_RETRIEVER = 10    # e.g., 10 FAISS + 10 BM25 children
FINAL_PARENTS_TO_KEEP = 2               # Absolute best 3 parents to pass to Phi-2
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ═══════════════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════════════
# RAW_PROMPTS = [
#     # --- Category 1: Multi-Hop Diagnostic Deduction ---
#     "A patient presents with chronic progressive cerebellar ataxia, parkinsonism, and a DaTSCAN demonstrating asymmetric dopamine terminal degeneration. What is the most likely diagnosis, and what specific pontine MRI finding is classically associated with this condition?",
#     "A child presents with a subacute onset of ataxia, and laboratory tests reveal elevated alpha-fetoprotein and carcinoembryonic antigen (CEA). Based on the provided tables, what is the genetic disorder, and what specific extra-CNS manifestations are associated with it?",
#     "If a patient exhibits truncal titubation, postural tremor, and profoundly slowed saccades, which specific spinocerebellar ataxia (SCA) type is most likely, and what type of genetic mutation causes it?",
    
#     # --- Category 2: Comparative & Differentiating Logic ---
#     "According to the text, how does the clinical examination differentiate between sensory ataxia and true cerebellar ataxia, particularly regarding the patient's reliance on visual input and their performance on the Romberg test?",
#     "Contrast the expected disease progression rate and primary ocular findings of SCA1, SCA2, and SCA6.",
#     "Differentiate the triggers for attacks in Episodic Ataxia type 1 (EA1) versus Episodic Ataxia type 2 (EA2).",
    
#     # --- Category 3: Treatment & Management Synthesis ---
#     "A patient is diagnosed with Niemann-Pick type C after presenting with vertical supranuclear ophthalmoplegia. What specific disease-modifying therapy and dosage is recommended for this disorder?",
#     "What are the pharmacological treatment options for managing nystagmus in a patient with cerebellar ataxia?",
#     "For a patient presenting with ataxia secondary to a suspected Wernicke encephalopathy, what is the immediate, targeted therapeutic intervention?",
    
#     # --- Category 4: Mechanistic & Anatomical Mapping ---
#     "Explain the anatomical pathway that dictates why damages to the ipsilateral cerebellum result in ipsilateral limb ataxia.",
#     "If a patient presents with ataxia and palatal tremor, what specific finding on an MRI would indicate hypertrophic degeneration, and in what anatomical structure would it be located?",
#     "How does the degeneration of the cerebellar posterior lobe contribute to the non-motor symptoms of cerebellar cognitive affective syndrome?",
    
#     # --- Category 5: Negative Constraints & \"Trick\" Prompts ---
#     "Based strictly on the provided text, what is the exact dosage of varenicline recommended for Episodic Ataxia type 1?",
#     "Does the provided document recommend amantadine as a first-line disease-modifying therapy for Spinocerebellar Ataxia type 3? Explain based strictly on the text.",
#     "According to the document, is double vision a highly common, early symptom in pure cerebellar disease?",
    
#     # --- Category 6: Spatial Parsing & Table Extraction ---
#     # "Extract the SARA score ratings specifically for the 'Sitting' assessment. Present the output as a valid JSON object where keys are the scores and values are the exact descriptions.",
#     # "Create a comparative list showing the genetic mutation, CNS manifestations, and extra-CNS manifestations for Ataxia telangiectasia versus Abetalipoproteinemia.",
#     # "According to the Scale for the Assessment and Rating of Ataxia (SARA), what specific physical behaviors define a score of 4 on the 'Stance' assessment?",
    
#     # --- Category 7: Clinical Triage & Sequential Logic ---
#     "A 65-year-old male presents with severe staggering, needing a walker to walk less than 10 meters, which corresponds to a specific SARA gait score. He also exhibits an asymmetric DaTSCAN. What is the likely diagnosis, and what other specific clinical rating scale should be used to evaluate his eye movements?",
#     "A clinician is evaluating an adult patient with newly onset, progressive cerebellar ataxia. Outline the exact step-by-step diagnostic investigatory workflow for reversible and immune-mediated causes, including specific serum and CSF tests, before moving to genetic testing.",
#     "If a patient presents with chronic cerebellar ataxia and a family history suggesting a mitochondrial disorder, what specific test should be performed to detect heteroplasmy?",
#     "A patient presents with acute ataxia following a viral infection. Based on the document, what is one of the most common viral causes of acute infectious ataxia, and what are its typical pancerebellar clinical manifestations?"
# ]

# RAW_PROMPTS = [
#     "For the below Presentation, perform top-3 differntial diagnosis, A 32-year-old woman with progressive gait instability, dysarthria, and oscillopsia over 6 months. She has a history of autoimmune thyroiditis. MRI: cerebellar atrophy. CSF: mild lymphocytic pleocytosis.",
#     "For the below Presentation, perform top-3 differntial diagnosis.18-year-old male with progressive ataxia, pes cavus, loss of vibration sense, and cardiomyopathy. Explain the justification in 3 sentences.",
#     "A 19-year-old man has progressive gait ataxia, areflexia, impaired vibration sense, dysarthria, and pes cavus. His sister has similar symptoms. Echocardiogram is normal. Serum vitamin E is profoundly low. Provide differential diagnoses. Explain the justification in 3 sentences"
# ]

RAW_PROMPTS = [
    "A 27-year-old woman reports recurrent episodes of vertigo, diplopia, dysarthria, and gait ataxia lasting several hours. Episodes are triggered by exercise and stress. Between attacks she has mild nystagmus. MRI is normal. Provide differential diagnoses",
    "A 54-year-old man presents with progressive gait ataxia, cognitive slowing, and dysarthria. He takes phenytoin for epilepsy and has high serum phenytoin levels. MRI shows cerebellar volume loss. Provide differential diagnoses.",
    "A 58-year-old man has slowly progressive cerebellar ataxia, dysarthria, urinary urgency, erectile dysfunction, and orthostatic hypotension. MRI shows pontocerebellar atrophy and a hot-cross-bun sign. No family history. Provide differential diagnoses.",
    "A 10-year-old child has progressive ataxia, oculomotor apraxia, recurrent sinopulmonary infections, telangiectasias, and elevated alpha-fetoprotein. Provide differential diagnoses.",
    "A 36-year-old man has progressive ataxia, dysarthria, vertical supranuclear gaze palsy, dystonia, splenomegaly, and psychiatric symptoms. Provide differential diagnoses.",
    "A 49-year-old patient develops rapidly progressive ataxia, myoclonus, visual hallucinations, cognitive decline, and akinetic mutism over 4 months. MRI diffusion imaging shows cortical ribboning and basal ganglia hyperintensity. Provide differential diagnoses.",
    "A 47-year-old woman has subacute gait ataxia, dysarthria, and nystagmus. She has autoimmune thyroid disease, low-titer anti-GAD antibodies, and a recently discovered ovarian mass. MRI shows no structural lesion. Provide top differential diagnoses and rank them.",
    
]

def run_rag_pipeline():
    # 1. Document Extraction
    print(f"📄 Loading Document with PyMuPDF4LLM...")
    if not os.path.exists(PDF_PATH):
        print(f"⚠️ Warning: PDF file not found at {PDF_PATH}")
        return
        
    print("🪄 Extracting rich markdown...")
    md_text = pymupdf4llm.to_markdown(PDF_PATH)

    # 2. Multi-Vector (Parent-Child) Splitter Logic
    print("✂️ Splitting document logically by Markdown headers...")
    headers_to_split_on = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    md_header_splits = markdown_splitter.split_text(md_text)
    
    # -- PARENT Splitter --
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=PARENT_CHUNK_SIZE, chunk_overlap=PARENT_CHUNK_OVERLAP,     
        separators=["\n\n", "\n", "|", " ", ""]
    )
    parent_chunks = parent_splitter.split_documents(md_header_splits)
    print(f"✅ Generated {len(parent_chunks)} rich Parent chunks (for the LLM).")

    # -- CHILD Splitter & doc_id Mapping --
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE, chunk_overlap=CHILD_CHUNK_OVERLAP,     
        separators=["\n\n", "\n", "|", " ", ""]
    )
    
    parent_store = {}
    child_chunks = []
    
    for doc in parent_chunks:
        doc_id = str(uuid.uuid4())
        # Store the parent payload securely mapped to the ID
        parent_store[doc_id] = doc
        
        # Sub-divide into highly searchable child sentences/rows
        sub_docs = child_splitter.split_documents([doc])
        for sub_doc in sub_docs:
            sub_doc.metadata['doc_id'] = doc_id
        child_chunks.extend(sub_docs)

    print(f"✅ Generated {len(child_chunks)} surgical Child chunks (mapped to Parents).")

    if not child_chunks:
        print("⚠️ No chunks generated. Aborting.")
        return

    # 3. Hybrid Indexing over **CHILDREN**
    print("🔑 Initializing BM25 Sparse Keyword Retriever on Children...")
    bm25_retriever = BM25Retriever.from_documents(child_chunks)
    bm25_retriever.k = CHILDREN_TO_FETCH_PER_RETRIEVER

    print(f"🚀 Loading Dense Search Model: {EMBEDDING_MODEL_NAME}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    
    print("🧠 Building FAISS Vector Index on Children...")
    vectorstore = FAISS.from_documents(child_chunks, embeddings)
    faiss_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": CHILDREN_TO_FETCH_PER_RETRIEVER, "fetch_k": 30}
    )

    print("🤝 Fusing Retrievers into Ensemble...")
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever], weights=[0.5, 0.5]
    )

    # 4. Cross-Encoder Init
    print(f"🎯 Loading Cross-Encoder: {CROSS_ENCODER_MODEL_NAME}")
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL_NAME)

    # 5. Hybrid Retrieval + Parent Reconstitution + Reranking
    augmented_prompts = []
    print(f"\n🔍 Processing {len(RAW_PROMPTS)} prompts via Multi-Vector Hybrid Reranking...")
    
    for prompt in RAW_PROMPTS:
        # A. Hybrid search over child tables/sentences
        retrieved_children = ensemble_retriever.invoke(prompt)
        
        # B. Map children -> Parent UUIDs -> Full Parent Documents (Deduplicated)
        seen_doc_ids = set()
        unique_parents = []
        for child in retrieved_children:
            doc_id = child.metadata.get('doc_id')
            if doc_id and doc_id not in seen_doc_ids:
                seen_doc_ids.add(doc_id)
                unique_parents.append(parent_store[doc_id])
                
        # C. Cross-Encoder Reranking
        pairs = [[prompt, doc.page_content] for doc in unique_parents]
        scores = cross_encoder.predict(pairs)
        
        scored_docs = zip(scores, unique_parents)
        sorted_docs = sorted(scored_docs, key=lambda x: x[0], reverse=True)
        
        # D. Absolute best 3 parents
        best_parents = [doc for score, doc in sorted_docs[:FINAL_PARENTS_TO_KEEP]]
        
        context_str = "\n\n".join([f"Chunk {idx+1}:\n{doc.page_content}" for idx, doc in enumerate(best_parents)])
        
        augmented_prompt = (
            f"Context Information:\n"
            f"--------------------\n"
            f"{context_str}\n"
            f"--------------------\n\n"
            f"Based strictly on the context information above, answer the following request.\n"
            f"Request: {prompt}"
        )
        augmented_prompts.append(augmented_prompt)
            
    # 6. Save results
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(augmented_prompts, f, indent=4)
        
    print("\n✅ Multi-Vector Cross-Encoded Pipeline complete!")
    print(f"💾 Augmented prompts saved to: {OUTPUT_JSON}")

if __name__ == "__main__":
    run_rag_pipeline()
