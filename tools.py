# tools.py

import os
import time
import pypdf
import logging
import requests
import traceback
from Bio import Entrez
from io import BytesIO
from datetime import datetime
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun, ArxivQueryRun
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

logging.getLogger("pypdf").setLevel(logging.ERROR)

def search_pmc_eutils(query: str, max_results: int = 8) -> list[dict]:
    Entrez.apikey = os.getenv("NCBI_API_KEY")
    Entrez.email = os.getenv("NCBI_EMAIL")
    if not Entrez.apikey or not Entrez.email:
        print("Warning: NCBI API Key or email not found. Proceeding, but requests may be throttled.")

    print(f"[DEBUG] Searching PubMed Central (PMC) with E-utils for: '{query}' (max_results={max_results})")

    handle = Entrez.esearch(db="pmc", term=query, retmax=max_results)
    record = Entrez.read(handle, validate=False)
    handle.close()

    pmcids = record.get('IdList', [])

    print("[DEBUG] Entrez.esearch response:", record)
    print("[DEBUG] PMCIDs returned:", pmcids)

    if not pmcids:
        print("[ERROR] No PMCIDs returned for query.")
        return []

    handle = Entrez.efetch(db="pmc", id=pmcids, rettype="full", retmode="xml")
    records = Entrez.read(handle, validate=False)
    handle.close()

    import requests

    papers = []
    for pmcid in pmcids:
        print(f"[DEBUG] Fetching XML for PMCID: {pmcid}")
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml"
        response = requests.get(url)
        if response.status_code == 200:
            print(f"[DEBUG] XML for PMCID {pmcid}:\n", response.text)
            paper_dict = {"pmcid": pmcid, "xml": response.text}
            papers.append(paper_dict)
        else:
            print(f"Error retrieving data for PMCID {pmcid}: {response.status_code}")
            papers.append({"pmcid": pmcid, "xml": None})
        time.sleep(0.34)
        
def fetch_pmc_full_text(pmcid: str) -> str:
    from Bio import Entrez
    import re

    if not pmcid:
        return "Error: No PMCID provided."

    print(f"Fetching full text for PMCID: {pmcid}...")
    try:
        handle = Entrez.efetch(db="pmc", id=pmcid, rettype="XML", retmode="text")
        xml_text = handle.read()
        handle.close()
        # Fix for the error: decode bytes to string if needed
        if isinstance(xml_text, bytes):
            xml_text = xml_text.decode('utf-8')
        clean_text = re.sub('<[^<]+?>', '', xml_text)
        print(f"Successfully fetched and cleaned text for PMCID: {pmcid}.")
        return clean_text
    except Exception as e:
        print(f"Error fetching PMCID {pmcid}: {e}")
        return f"Error fetching full text for PMCID {pmcid}: {e}"

def create_rag_retriever(texts: list[str], titles: list[str]):
    """
    Creates a FAISS vector store and retriever from a list of texts.
    """
    print("Creating RAG retriever...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    
    docs = []
    for i, text in enumerate(texts):
        if isinstance(text, str) and text.strip():
            split_docs = text_splitter.split_text(text)
            for doc_text in split_docs:
                docs.append(Document(page_content=doc_text, metadata={"source": titles[i]}))
    
    if not docs:
        print("Warning: No text content available to create RAG retriever.")
        return None

    vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())
    print("RAG retriever created successfully.")
    return vectorstore.as_retriever()


search_tool = DuckDuckGoSearchRun()
arxiv_tool = ArxivQueryRun()

pubmed_search_tool = Tool(
    name="pubmed_search",
    func=search_pmc_eutils,
    description=(
        "Use this tool to search for biomedical and scientific papers on PubMed. "
        "The input is a search query string. "
        "The tool returns a list of dictionaries, where each dictionary contains the paper's "
        "'title', 'authors', 'summary' (abstract), 'pmid', and 'pmcid'. "
        "The 'pmcid' is crucial for finding the full text."
    )
)

all_tools = [search_tool, arxiv_tool, pubmed_search_tool]

def save_to_txt(data: str, filename_prefix: str = "research_report"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.txt"
    report_content = f"--- Research Report ---\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n{data}"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_content)