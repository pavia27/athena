# tools.py

import os
import requests
import pypdf
import logging
from io import BytesIO
from datetime import datetime
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun, ArxivQueryRun
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from Bio import Entrez

logging.getLogger("pypdf").setLevel(logging.ERROR)

def search_pubmed_eutils(query: str, max_results: int = 8) -> list[dict]:
    Entrez.api_key = os.getenv("NCBI_API_KEY")

    if not Entrez.api_key:
        print("Warning: NCBI API Key not found. Proceeding without it, but requests may be throttled.")

    print(f"Searching PubMed with E-utils for: '{query}'")
    
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
    record = Entrez.read(handle)
    handle.close()
    pmids = record["IdList"]

    if not pmids:
        return []

    handle = Entrez.efetch(db="pubmed", id=pmids, rettype="abstract", retmode="xml")
    records = Entrez.read(handle)["PubmedArticle"]
    handle.close()

    papers = []
    for record in records:
        try:
            title = record["MedlineCitation"]["Article"]["ArticleTitle"]
            pmid = record["MedlineCitation"]["PMID"]
            
            abstract_parts = record["MedlineCitation"]["Article"].get("Abstract", {}).get("AbstractText", [])
            abstract = "\n".join(abstract_parts)

            authors_list = record["MedlineCitation"]["Article"].get("AuthorList", [])
            authors = [
                f"{author.get('LastName', '')}, {author.get('ForeName', '')}"
                for author in authors_list if author.get('LastName')
            ]

            pmcid = None
            article_ids = record["PubmedData"]["ArticleIdList"]
            for article_id in article_ids:
                if article_id.attributes.get("IdType") == "pmc":
                    pmcid = str(article_id)
                    break
            
            papers.append({
                "title": title,
                "authors": authors,
                "summary": abstract,
                "pmid": str(pmid),
                "pmcid": pmcid,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            })
        except KeyError:
            continue
            
    return papers

def fetch_pmc_full_text(pmcid: str) -> str:
    if not pmcid:
        return "Error: No PMCID provided."
    
    print(f"Fetching full text for PMCID: {pmcid}...")
    try:
        handle = Entrez.efetch(db="pmc", id=pmcid, rettype="XML", retmode="text")
        xml_text = handle.read()
        handle.close()
        import re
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
    func=search_pubmed_eutils,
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