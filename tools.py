import os
import time
import logging
from Bio import Entrez
from datetime import datetime
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun, ArxivQueryRun

logging.getLogger("pypdf").setLevel(logging.ERROR)

def search_pubmed_abstracts(query: str, max_results: int = 8) -> list[dict]:
    """
    Searches PubMed and returns titles and abstracts for papers.
    Returns a list of dictionaries with title, authors, abstract, pmid, and pmcid.
    """
    Entrez.api_key = os.getenv("NCBI_API_KEY")
    Entrez.email = os.getenv("NCBI_EMAIL")
    
    if not Entrez.api_key or not Entrez.email:
        print("Warning: NCBI API Key or email not found. Proceeding, but requests may be throttled.")
    
    #print(f"[DEBUG] Searching PubMed for: '{query}' (max_results={max_results})")
    
    try:
        # Search PubMed
        handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
        record = Entrez.read(handle, validate=False)
        handle.close()
        
        pmids = record.get('IdList', [])
        #print(f"[DEBUG] PMIDs returned: {pmids}")
        
        if not pmids:
            print("[ERROR] No PMIDs returned for query.")
            return []
        
        # Fetch details for each PMID
        handle = Entrez.efetch(db="pubmed", id=pmids, rettype="abstract", retmode="xml")
        records = Entrez.read(handle, validate=False)
        handle.close()
        
        papers = []
        for article in records['PubmedArticle']:
            try:
                medline = article['MedlineCitation']
                article_data = medline['Article']
                
                # Extract title
                title = article_data.get('ArticleTitle', 'No title available')
                
                # Extract authors
                authors = []
                if 'AuthorList' in article_data:
                    for author in article_data['AuthorList'][:5]:  # Limit to first 5 authors
                        if 'LastName' in author and 'Initials' in author:
                            authors.append(f"{author['LastName']} {author['Initials']}")
                
                # Extract abstract
                abstract = "No abstract available"
                if 'Abstract' in article_data and 'AbstractText' in article_data['Abstract']:
                    abstract_parts = article_data['Abstract']['AbstractText']
                    if isinstance(abstract_parts, list):
                        abstract = ' '.join(str(part) for part in abstract_parts)
                    else:
                        abstract = str(abstract_parts)
                
                # Extract PMID
                pmid = str(medline['PMID'])
                
                # Extract PMCID if available
                pmcid = None
                if 'ArticleIdList' in article['PubmedData']:
                    for id_item in article['PubmedData']['ArticleIdList']:
                        if hasattr(id_item, 'attributes') and id_item.attributes.get('IdType') == 'pmc':
                            pmcid = str(id_item)
                            break
                
                paper_dict = {
                    "title": title,
                    "authors": authors,
                    "abstract": abstract,
                    "pmid": pmid,
                    "pmcid": pmcid,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                }
                
                papers.append(paper_dict)
                #print(f"[DEBUG] Added paper: {title[:50]}...")
                
            except Exception as e:
                print(f"[ERROR] Error parsing article: {e}")
                continue
        
        time.sleep(0.34)  # Rate limiting
        return papers
        
    except Exception as e:
        print(f"[ERROR] Error searching PubMed: {e}")
        return []

# Initialize tools
search_tool = DuckDuckGoSearchRun()
arxiv_tool = ArxivQueryRun()

pubmed_search_tool = Tool(
    name="pubmed_search",
    func=search_pubmed_abstracts,
    description=(
        "Use this tool to search for biomedical and scientific papers on PubMed. "
        "The input is a search query string. "
        "The tool returns a list of dictionaries, where each dictionary contains the paper's "
        "'title', 'authors', 'abstract', 'pmid', 'pmcid', and 'url'."
    )
)

all_tools = [search_tool, arxiv_tool, pubmed_search_tool]

def save_to_txt(data: str, filename_prefix: str = "research_report"):
    """Saves the research report to a timestamped text file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.txt"
    report_content = f"--- Research Report ---\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n{data}"
    
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_content)
    
    print(f"[SUCCESS] Report saved to: {filename}")
    return filename
