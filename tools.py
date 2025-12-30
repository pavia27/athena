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
    Searches PubMed Central (PMC) and returns titles and abstracts for papers.
    Returns a list of dictionaries with title, authors, abstract, pmid, and pmcid.
    """
    Entrez.api_key = os.getenv("NCBI_API_KEY")
    Entrez.email = os.getenv("NCBI_EMAIL")

    if not Entrez.api_key or not Entrez.email:
        print("Warning: NCBI API Key or email not found. Proceeding, but requests may be throttled.")

    print(f"[DEBUG] Searching PubMed Central (PMC) for: '{query}' (max_results={max_results})")

    try:
        # Search PubMed Central (PMC)
        handle = Entrez.esearch(db="pmc", term=query, retmax=max_results)
        record = Entrez.read(handle, validate=False)
        handle.close()

        pmcids = record.get('IdList', [])
        print(f"[DEBUG] PMCIDs returned: {pmcids}")

        if not pmcids:
            print("[ERROR] No PMCIDs returned for query.")
            return []

        # Fetch details for each PMCID from PMC
        handle = Entrez.efetch(db="pmc", id=pmcids, rettype="xml", retmode="xml")
        records = Entrez.read(handle, validate=False)
        handle.close()

        papers = []

        # Handling Biopython's parsed structure which can be tricky
        # records usually is a dict (or DictionaryElement) containing 'pmc-articleset'

        articles_list = []

        # 1. Locate the list of articles
        if isinstance(records, list):
            articles_list = records
        else:
             # Try dictionary access (works for dict and DictionaryElement)
             try:
                 if 'pmc-articleset' in records:
                     content = records['pmc-articleset']
                     # content might be the list itself or contain 'article'
                     if isinstance(content, list):
                         articles_list = content
                     elif hasattr(content, 'keys') and 'article' in content:
                         articles_list = content['article']
                     else:
                         articles_list = [content] # Single item
                 elif 'article' in records:
                     articles_list = records['article']
                 else:
                     # Fallback: maybe the records object IS the article or list of articles
                     articles_list = [records]
             except Exception as e:
                 print(f"[DEBUG] Could not traverse records normally: {e}")
                 articles_list = []

        # Ensure we have a list
        if not isinstance(articles_list, list):
            articles_list = [articles_list]

        # 2. Iterate through articles
        for article in articles_list:
            try:
                # article should be a DictionaryElement or dict
                # If it's a ListElement (which behaves like a list), we might need to take the first item
                # BUT the error says 'ListElement' object has no attribute 'get', which means
                # 'article' is a ListElement but we are treating it like a dict.

                # Check if article is list-like
                current_article = article
                if isinstance(current_article, list): 
                    # If it's a list, the actual article dict is likely the first element
                    if len(current_article) > 0:
                        current_article = current_article[0]
                    else:
                        continue # Empty list

                # Now current_article should be dict-like. 
                # Biopython ListElements don't have .get(), but DictionaryElements do.
                if not hasattr(current_article, 'get'):
                    # If it still doesn't have .get, maybe it's a string or something else?
                    # print(f"[DEBUG] Article item is type {type(current_article)}")
                    continue

                # --- Extract Metadata ---

                # 'front' section
                front = current_article.get('front', {})
                if isinstance(front, list): front = front[0]

                # 'article-meta' section
                article_meta = front.get('article-meta', {})
                if isinstance(article_meta, list): article_meta = article_meta[0]

                # --- Title ---
                title_group = article_meta.get('title-group', {})
                if isinstance(title_group, list): title_group = title_group[0]

                title = title_group.get('article-title', 'No title available')
                # Title might be a string or a list of strings/objects
                if isinstance(title, list):
                    title = ' '.join(str(t) for t in title)
                else:
                    title = str(title)

                # --- Authors ---
                authors = []
                contrib_group = article_meta.get('contrib-group', [])
                # contrib-group can be a dict or a list of dicts
                if isinstance(contrib_group, dict):
                    contrib_group = [contrib_group]

                for group in contrib_group:
                    contribs = group.get('contrib', [])
                    if isinstance(contribs, dict): contribs = [contribs]

                    for contrib in contribs:
                        if contrib.get('contrib-type') == 'author':
                            name = contrib.get('name', {})
                            surname = name.get('surname', '')
                            given_names = name.get('given-names', '')
                            if surname:
                                authors.append(f"{surname} {given_names}".strip())
                    if len(authors) >= 5: break # Limit authors

                if not authors: authors = ["Unknown authors"]

                # --- Abstract ---
                abstract = "No abstract available"
                abstract_elem = article_meta.get('abstract', {})

                # Abstract can be complex
                abstract_parts = []

                # Helper to extract text from abstract elements
                def extract_text(elem):
                    texts = []
                    if isinstance(elem, list):
                        for item in elem: texts.extend(extract_text(item))
                    elif isinstance(elem, dict):
                        # Try 'p', 'sec', 'title'
                        if 'p' in elem: texts.extend(extract_text(elem['p']))
                        elif 'sec' in elem: texts.extend(extract_text(elem['sec']))
                        # If it has text content directly (Biopython StringElement)
                        if hasattr(elem, 'split'): texts.append(str(elem))
                    elif isinstance(elem, str):
                        texts.append(elem)
                    return texts

                # If abstract_elem is a list (multiple abstracts?), take first or merge?
                # Usually we want the main abstract.
                if isinstance(abstract_elem, list):
                    for item in abstract_elem:
                        abstract_parts.extend(extract_text(item))
                else:
                    abstract_parts.extend(extract_text(abstract_elem))

                if abstract_parts:
                    abstract = ' '.join(abstract_parts)

                # --- IDs (PMID, PMCID) ---
                pmcid = None
                pmid = None

                article_ids = article_meta.get('article-id', [])
                if isinstance(article_ids, dict): article_ids = [article_ids]

                for aid in article_ids:
                    # Biopython elements often have .attributes
                    pub_id_type = ""
                    if hasattr(aid, 'attributes'):
                        pub_id_type = aid.attributes.get('pub-id-type', '')
                    elif isinstance(aid, dict):
                         # Fallback if it's a plain dict
                        pub_id_type = aid.get('pub-id-type', '')

                    if pub_id_type == 'pmc':
                        pmcid = str(aid)
                    elif pub_id_type == 'pmid':
                        pmid = str(aid)

                # Construct URL
                if pmcid:
                    url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmcid}/"
                elif pmid:
                    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                else:
                    url = ""

                paper_dict = {
                    "title": title,
                    "authors": authors,
                    "abstract": abstract,
                    "pmid": pmid if pmid else "",
                    "pmcid": pmcid if pmcid else None,
                    "url": url
                }

                papers.append(paper_dict)
                print(f"[DEBUG] Added paper: {title[:50]}...")

            except Exception as e:
                print(f"[ERROR] Error parsing article: {e}")
                continue

        time.sleep(0.34)  # Rate limiting
        return papers

    except Exception as e:
        print(f"[ERROR] Error searching PubMed Central: {e}")
        import traceback
        traceback.print_exc()
        return []

# Initialize tools
search_tool = DuckDuckGoSearchRun()
arxiv_tool = ArxivQueryRun()

pubmed_search_tool = Tool(
    name="pubmed_search",
    func=search_pubmed_abstracts,
    description=(
        "Use this tool to search for biomedical and scientific papers on PubMed Central (PMC). "
        "The input is a search query string. "
        "The tool returns a list of dictionaries, where each dictionary contains the paper's "
        "'title', 'authors', 'abstract', 'pmid', 'pmcid', and 'url'. "
        "PMC contains full-text open access articles."
    )
)

all_tools = [search_tool, arxiv_tool, pubmed_search_tool]

def save_to_txt(data: str, filename_prefix: str = "research_report"):
    """Saves the research report to a timestamped text file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.md"
    report_content = f"--- Research Report ---\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n{data}"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"[SUCCESS] Report saved to: {filename}")
    return filename