# tools.py

import os
import requests
import pypdf
import logging
from io import BytesIO
from datetime import datetime
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun, ArxivQueryRun

# --- NEW: Import Entrez from biopython ---
from Bio import Entrez

# Suppress noisy logging
logging.getLogger("pypdf").setLevel(logging.ERROR)

# --- NEW: E-utils Search Function ---
def search_pubmed_eutils(query: str, max_results: int = 8) -> list[dict]:
    """
    Searches PubMed using NCBI E-utilities to find papers and returns
    a list of dictionaries with their metadata.

    Args:
        query: The search term for PubMed.
        max_results: The maximum number of results to return.

    Returns:
        A list of dictionaries, where each dictionary represents a paper
        and contains the title, abstract, authors, pmid, and pmcid.
    """
    Entrez.api_key = os.getenv("NCBI_API_KEY")

    if not Entrez.api_key:
        print("Warning: NCBI API Key not found. Proceeding without it, but requests may be throttled.")

    print(f"Searching PubMed with E-utils for: '{query}'")
    
    # 1. ESearch: Find PubMed IDs (PMID) for the query
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
    record = Entrez.read(handle)
    handle.close()
    pmids = record["IdList"]

    if not pmids:
        return []

    # 2. EFetch: Retrieve detailed records for the found PMIDs
    handle = Entrez.efetch(db="pubmed", id=pmids, rettype="abstract", retmode="xml")
    records = Entrez.read(handle)["PubmedArticle"]
    handle.close()

    papers = []
    for record in records:
        try:
            title = record["MedlineCitation"]["Article"]["ArticleTitle"]
            pmid = record["MedlineCitation"]["PMID"]
            
            # Safely extract abstract text
            abstract_parts = record["MedlineCitation"]["Article"].get("Abstract", {}).get("AbstractText", [])
            abstract = "\n".join(abstract_parts)

            # Format authors
            authors_list = record["MedlineCitation"]["Article"].get("AuthorList", [])
            authors = [
                f"{author.get('LastName', '')}, {author.get('ForeName', '')}"
                for author in authors_list if author.get('LastName')
            ]

            # Find the PMCID (for full-text access)
            pmcid = None
            article_ids = record["PubmedData"]["ArticleIdList"]
            for article_id in article_ids:
                if article_id.attributes.get("IdType") == "pmc":
                    pmcid = str(article_id)
                    break
            
            papers.append({
                "title": title,
                "authors": authors,
                "abstract": abstract,
                "pmid": str(pmid),
                "pmcid": pmcid,
            })
        except KeyError:
            continue
            
    return papers

search_tool = DuckDuckGoSearchRun()
arxiv_tool = ArxivQueryRun()

pubmed_eutils_tool = Tool(
    name="pubmed_search",
    func=search_pubmed_eutils,
    description=(
        "Use this tool to search for biomedical and scientific papers on PubMed. "
        "The input is a search query string. "
        "The tool returns a list of dictionaries, where each dictionary contains the paper's "
        "'title', 'authors', 'abstract', 'pmid', and 'pmcid'. "
        "The 'pmcid' is the PubMed Central ID and is crucial for finding the full text."
    )
)

# --- Updated list of all tools ---
all_tools = [search_tool, arxiv_tool, pubmed_eutils_tool]


# --- Helper functions (download_and_parse_pdf, save_to_txt) remain the same ---
def download_and_parse_pdf(url: str) -> str | None:
    # ... (this function remains the same as before)
    print(f"Attempting to download and parse from: {url}")
    try:
        # Handle Arxiv abstract URLs
        if "arxiv.org/abs" in url:
            url = url.replace("/abs/", "/pdf/")
            print(f"Converted Arxiv URL to: {url}")
        
        # --- NEW: Handle PMC URLs ---
        # Example PMC URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12345/
        if "ncbi.nlm.nih.gov/pmc/articles" in url and not url.endswith('/'):
            url += '/'
        # The PDF link is often at a path like 'pdf/main.pdf'
        # We will try a common pattern
        if "ncbi.nlm.nih.gov/pmc/articles" in url:
            pdf_url = f"{url.strip('/')}/pdf"
            print(f"Attempting to find PDF at derived PMC URL: {pdf_url}")
            pass


        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()

        if "application/pdf" not in response.headers.get("Content-Type", ""):
            print(f"Skipping URL (not a PDF): {url}")
            return None

        pdf_file = BytesIO(response.content)
        
        reader = pypdf.PdfReader(pdf_file)
        full_text = "".join(page.extract_text() for page in reader.pages)
        
        print(f"Successfully parsed PDF from: {url}")
        return full_text.strip()

    except requests.exceptions.RequestException as e:
        print(f"Error downloading {url}: {e}")
    except Exception as e:
        print(f"Error parsing PDF from {url}: {e}")
        
    return None

def save_to_txt(data: str, filename_prefix: str = "research_report"):
    # ... (this function remains the same)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.txt"
    report_content = f"--- Research Report ---\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n{data}"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_content)