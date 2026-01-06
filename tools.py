import os
import time
import logging
import json
from Bio import Entrez
from datetime import datetime
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun, ArxivQueryRun

logging.getLogger("pypdf").setLevel(logging.ERROR)

def search_pubmed_abstracts(query: str, max_results: int = 8) -> list[dict]:
    """
    Searches PubMed Central (PMC) and returns titles and abstracts.
    """
    Entrez.api_key = os.getenv("NCBI_API_KEY")
    Entrez.email = os.getenv("NCBI_EMAIL")

    if not Entrez.api_key or not Entrez.email:
        print("Warning: NCBI API Key or email not found.")

    print(f"[DEBUG] Searching PMC for: '{query}'")

    try:
        # Search
        handle = Entrez.esearch(db="pmc", term=query, retmax=max_results)
        record = Entrez.read(handle) # standard read
        handle.close()

        pmcids = record.get('IdList', [])
        print(f"[DEBUG] PMCIDs: {pmcids}")

        if not pmcids:
            return []

        # Fetch
        handle = Entrez.efetch(db="pmc", id=pmcids, rettype="xml", retmode="xml")
        # Use Entrez.read which returns the special Biopython objects
        records = Entrez.read(handle, validate=False)
        handle.close()

        papers = []

        # --- CRITICAL FIX: Navigate carefully without assuming types ---

        # Get the list of articles. 
        # records is usually a dict-like object with 'pmc-articleset' or 'article'
        if 'pmc-articleset' in records:
            articles = records['pmc-articleset']
        elif 'article' in records:
            articles = records['article']
        else:
            articles = [records] # Fallback

        # Ensure it's a list
        if not isinstance(articles, list):
            articles = [articles]

        for i, article_raw in enumerate(articles):
            try:
                # Recursively check if article_raw is a list containing the dict
                # It might be nested multiple times like [[dict]]
                article_dict = article_raw
                while isinstance(article_dict, list):
                    if len(article_dict) == 0:
                         article_dict = None
                         break
                    article_dict = article_dict[0]

                if article_dict is None: continue

                # Double check it works like a dict now
                if not hasattr(article_dict, 'get'):
                    # print(f"[ERROR] Item {i} is still not a dict: {type(article_dict)}")
                    continue

                # --- Extract Metadata (Defensively) ---

                # Front
                front = article_dict.get('front')
                # front might be list wrapped too
                while isinstance(front, list):
                     if not front: break
                     front = front[0]
                if not front: continue

                # Article Meta
                article_meta = front.get('article-meta')
                while isinstance(article_meta, list):
                     if not article_meta: break
                     article_meta = article_meta[0]
                if not article_meta: continue

                # Title
                title_group = article_meta.get('title-group', {})
                if isinstance(title_group, list): title_group = title_group[0]

                title = title_group.get('article-title', 'No title')
                if isinstance(title, list):
                     # Join parts if it's a list of strings/elements
                     title = " ".join([str(x) for x in title])
                else:
                    title = str(title)

                # Authors
                authors = []
                contrib_group = article_meta.get('contrib-group', [])
                if isinstance(contrib_group, dict): contrib_group = [contrib_group]

                for group in contrib_group:
                    contribs = group.get('contrib', [])
                    if isinstance(contribs, dict): contribs = [contribs]

                    for contrib in contribs:
                        if contrib.get('contrib-type') == 'author':
                            name = contrib.get('name', {})
                            if isinstance(name, list): name = name[0] # Sometimes list

                            surname = name.get('surname', '')
                            given = name.get('given-names', '')
                            if surname:
                                authors.append(f"{surname} {given}")

                if not authors: authors = ["Unknown"]

                # Abstract
                abstract_text = "No abstract"
                abstract = article_meta.get('abstract')

                if abstract:
                    # Recursive extractor for mixed content
                    def get_text(elem):
                        text = []
                        if isinstance(elem, list):
                            for item in elem: text.extend(get_text(item))
                        elif isinstance(elem, dict):
                            # Common tags in abstracts
                            for key in ['p', 'sec', 'title', 'bold', 'italic']:
                                if key in elem: text.extend(get_text(elem[key]))
                            # Also check if the dict itself is a StringElement with text
                            if hasattr(elem, 'lower'): # string-like
                                text.append(str(elem))
                        elif isinstance(elem, str):
                            text.append(elem)
                        return text

                    parts = get_text(abstract)
                    if parts:
                        abstract_text = " ".join(parts)

                # IDs
                pmid = ""
                pmcid = ""

                ids = article_meta.get('article-id', [])
                if isinstance(ids, dict): ids = [ids]

                for id_item in ids:
                    # Check attributes (Biopython StringElement)
                    id_type = ""
                    if hasattr(id_item, 'attributes'):
                        id_type = id_item.attributes.get('pub-id-type', '')
                    elif isinstance(id_item, dict):
                        id_type = id_item.get('pub-id-type', '')

                    if id_type == 'pmc':
                        pmcid = str(id_item)
                    elif id_type == 'pmid':
                        pmid = str(id_item)

                # URL
                url = ""
                if pmcid:
                    url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmcid}/"
                elif pmid:
                    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

                papers.append({
                    "title": title,
                    "authors": authors[:5],
                    "abstract": abstract_text,
                    "pmid": pmid,
                    "pmcid": pmcid,
                    "url": url
                })
                print(f"[DEBUG] Added: {title[:40]}...")

            except Exception as e:
                print(f"[ERROR] Parsing item {i}: {e}")
                continue

        time.sleep(0.34)
        return papers

    except Exception as e:
        print(f"[ERROR] Search failed: {e}")
        return []

# Initialize tools
search_tool = DuckDuckGoSearchRun()
arxiv_tool = ArxivQueryRun()

pubmed_search_tool = Tool(
    name="pubmed_search",
    func=search_pubmed_abstracts,
    description="Search PubMed Central (PMC). Input: query string. Returns: list of papers."
)

all_tools = [search_tool, arxiv_tool, pubmed_search_tool]

def save_to_txt(data: str, filename_prefix: str = "research_report"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"--- Research Report ---\n{data}")
    return filename