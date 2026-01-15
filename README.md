# Athena: AI Research Assistant

Athena is a multi-step research assistant built with LangChain and LangGraph that turns a plain‑language research question into a structured literature review.
 
* Translates your question into a targeted PubMed Central search.

* Retrieves titles, authors, abstracts, and links for relevant papers via the NCBI Entrez API.​

* Synthesizes key findings across papers into a narrative analysis.​

* Critiques the literature to highlight gaps, limitations, and future directions.​

* Writes a markdown research report.

## Installation

**Create and activate environment**

```
mamba create -n athena -c conda-forge python=3
source activate athena
```
**Install dependencies**

From the project root:

```
pip install -r requirements.txt
```
This installs python dependencies LangChain, LangGraph, Biopython (Entrez), and tooling for web and arXiv search.​

The LLM used is up to you, but I have had reliable results with gpt-oss:20b and magistral:24b. To install these:

```
ollama pull gpt-oss:20b
ollama pull magistral:24b
```

**Configure environment variables**

Create a .env file in the project root (or otherwise export these variables) so the program can load them with python-dotenv:​

`NCBI_API_KEY – your NCBI Entrez API key (required for stable PubMed usage).`

`NCBI_EMAIL – email address to register with NCBI.`

Example .env:

```
NCBI_API_KEY=your_ncbi_api_key_here
NCBI_EMAIL=your_email@domain.edu
```
*Need help getting and API check this link out: [HERE](https://support.nlm.nih.gov/kbArticle/?pn=KA-05317)*
---
### Athena can be run with the following command :
```
python main.py
```

### Test questions
```
What makes apples red?
Artificial Intelligence and antibiotic resistence
Single-Cell spatial transcriptomics reference integration workflow
```
*Example reports can be located in repository directory*