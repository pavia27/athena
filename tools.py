import os
import time
import logging
from Bio import Entrez
from datetime import datetime
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun, ArxivQueryRun

logging.getLogger("pypdf").setLevel(logging.ERROR)

def search_pubmed_abstracts(query: str, max_results: int = 10) -> list[dict]:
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
        # Search PubMed Central (PMC) instead of PubMed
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

        # PMC XML structure is different from PubMed
        for article in records['pmc-articleset']:
            try:
                # Navigate the PMC XML structure
                front = article.get('front', {})
                article_meta = front.get('article-meta', {})

                # Extract title
                title_group = article_meta.get('title-group', {})
                title = title_group.get('article-title', 'No title available')
                if isinstance(title, list):
                    title = ' '.join(str(t) for t in title)
                elif not isinstance(title, str):
                    title = str(title)

                # Extract authors
                authors = []
                contrib_group = article_meta.get('contrib-group', {})
                if contrib_group:
                    contribs = contrib_group.get('contrib', [])
                    if not isinstance(contribs, list):
                        contribs = [contribs]

                    for contrib in contribs[:5]:  # Limit to first 5 authors
                        if contrib.get('contrib-type') == 'author':
                            name = contrib.get('name', {})
                            surname = name.get('surname', '')
                            given_names = name.get('given-names', '')
                            if surname:
                                authors.append(f"{surname} {given_names}".strip())

                # Extract abstract
                abstract = "No abstract available"
                abstract_elem = article_meta.get('abstract', {})
                if abstract_elem:
                    # Abstract can contain multiple paragraphs
                    abstract_parts = []
                    if isinstance(abstract_elem, dict):
                        # Look for 'p' (paragraph) elements
                        p_elements = abstract_elem.get('p', [])
                        if not isinstance(p_elements, list):
                            p_elements = [p_elements]
                        for p in p_elements:
                            if isinstance(p, str):
                                abstract_parts.append(p)
                            elif isinstance(p, dict):
                                abstract_parts.append(str(p))

                    if abstract_parts:
                        abstract = ' '.join(abstract_parts)
                    elif isinstance(abstract_elem, str):
                        abstract = abstract_elem

                # Extract PMC ID
                article_id_list = article_meta.get('article-id', [])
                if not isinstance(article_id_list, list):
                    article_id_list = [article_id_list]

                pmcid = None
                pmid = None
                for aid in article_id_list:
                    if isinstance(aid, dict):
                        pub_id_type = aid.get('pub-id-type', '')
                        if pub_id_type == 'pmc':
                            pmcid = str(aid.get('#text', ''))
                        elif pub_id_type == 'pmid':
                            pmid = str(aid.get('#text', ''))
                    elif hasattr(aid, 'attributes'):
                        pub_id_type = aid.attributes.get('pub-id-type', '')
                        if pub_id_type == 'pmc':
                            pmcid = str(aid)
                        elif pub_id_type == 'pmid':
                            pmid = str(aid)

                # Construct URL - prefer PMC URL
                if pmcid:
                    url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmcid}/"
                elif pmid:
                    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                else:
                    url = ""

                paper_dict = {
                    "title": title,
                    "authors": authors if authors else ["Unknown authors"],
                    "abstract": abstract,
                    "pmid": pmid if pmid else "",
                    "pmcid": pmcid if pmcid else None,
                    "url": url
                }

                papers.append(paper_dict)
                print(f"[DEBUG] Added paper: {title[:50]}...")

            except Exception as e:
                print(f"[ERROR] Error parsing article: {e}")
                import traceback
                traceback.print_exc()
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
    filename = f"{filename_prefix}_{timestamp}.txt"
    report_content = f"--- Research Report ---\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n{data}"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"[SUCCESS] Report saved to: {filename}")
    return filename