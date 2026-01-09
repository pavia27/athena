import os
import time
import logging
import xml.etree.ElementTree as ET
from Bio import Entrez
from datetime import datetime
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun, ArxivQueryRun

logging.getLogger("pypdf").setLevel(logging.ERROR)

def search_pubmed_abstracts(query: str, max_results: int = 8) -> list[dict]:
    """
    Searches PubMed Central (PMC) and returns titles and abstracts.
    Uses xml.etree.ElementTree for robust XML parsing.
    """
    Entrez.api_key = os.getenv("NCBI_API_KEY")
    Entrez.email = os.getenv("NCBI_EMAIL")

    if not Entrez.api_key or not Entrez.email:
        print("Warning: NCBI API Key or email not found.")

    #print(f"[DEBUG] Searching PMC for: '{query}'")

    try:
        # 1. Search to get IDs
        handle = Entrez.esearch(db="pmc", term=query, retmax=max_results)
        record = Entrez.read(handle)
        handle.close()

        pmcids = record.get('IdList', [])
        #print(f"[DEBUG] PMCIDs: {pmcids}")

        if not pmcids:
            return []

        # 2. Fetch Raw XML
        # We read as bytes/string instead of using Entrez.read()
        handle = Entrez.efetch(db="pmc", id=pmcids, rettype="xml", retmode="xml")
        xml_data = handle.read()
        handle.close()

        # 3. Parse with ElementTree
        try:
            root = ET.fromstring(xml_data)
        except ET.ParseError as e:
            print(f"[ERROR] XML Parse Error: {e}")
            return []

        papers = []

        # Iterate over all <article> tags
        # PMC XML usually has a root <pmc-articleset> containing <article> elements
        articles = root.findall(".//article")
        if not articles:
            # Fallback: maybe the root is the article itself?
            if root.tag == "article":
                articles = [root]

        for i, article in enumerate(articles):
            try:
                # -- Helper to safely find text --
                def get_text(parent, path):
                    elem = parent.find(path)
                    if elem is not None:
                        return "".join(elem.itertext()).strip()
                    return ""

                # -- Helper to find attribute --
                def get_attr(parent, path, attr_name, attr_val):
                    # Finds an element where attribute matches value
                    # e.g. article-id with pub-id-type="pmc"
                    for elem in parent.findall(path):
                        if elem.get(attr_name) == attr_val:
                            return elem.text
                    return None

                # Locate <front> -> <article-meta>
                front = article.find("front")
                if front is None: continue

                meta = front.find("article-meta")
                if meta is None: continue

                # 1. Title
                title = get_text(meta, "title-group/article-title")
                if not title: title = "No title available"

                # 2. Authors
                authors = []
                contrib_group = meta.find("contrib-group")
                if contrib_group is not None:
                    for contrib in contrib_group.findall("contrib"):
                        if contrib.get("contrib-type") == "author":
                            name = contrib.find("name")
                            if name is not None:
                                surname = get_text(name, "surname")
                                given = get_text(name, "given-names")
                                if surname or given:
                                    authors.append(f"{surname} {given}".strip())
                if not authors: authors = ["Unknown"]

                # 3. Abstract
                # Abstracts can be complex. We just want all text inside <abstract>
                abstract_elem = meta.find("abstract")
                if abstract_elem is not None:
                    abstract = "".join(abstract_elem.itertext()).strip()
                else:
                    abstract = "No abstract available"

                # 4. IDs
                pmcid = get_attr(meta, "article-id", "pub-id-type", "pmc")
                pmid = get_attr(meta, "article-id", "pub-id-type", "pmid")

                if not pmcid and not pmid:
                    # Try simple find if attributes logic failed
                    pmcid = get_text(meta, "article-id") 

                # 5. URL
                url = ""
                if pmcid:
                    url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmcid}/"
                elif pmid:
                    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

                papers.append({
                    "title": title,
                    "authors": authors[:5],
                    "abstract": abstract,
                    "pmid": pmid if pmid else "",
                    "pmcid": pmcid if pmcid else None,
                    "url": url
                })
                #print(f"[DEBUG] Added: {title[:40]}...")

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