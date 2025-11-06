import os
import ast
import json
from dotenv import load_dotenv
from langchain.tools import Tool
from typing import List, TypedDict
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langchain_community.llms import HuggingFaceHub
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain.agents import create_tool_calling_agent, AgentExecutor, Agent
from tools import all_tools, save_to_txt, fetch_pmc_full_text, create_rag_retriever


# Load environment variables for API keys
load_dotenv(dotenv_path='/home/mpavia/.env')
# os.environ["OPENAI_API_KEY"] = "your_key_here" #Uncomment and replace if not using .env

class Paper(BaseModel):
    title: str = Field(..., description="The title of the research paper.")  # Required
    authors: list[str] = Field(default_factory=list, description="The list of authors of the paper.")  # Now optional with empty list
    url: str = Field(default="", description="The URL or DOI link to the paper.")  # Optional
    summary: str = Field(default="No summary available.", description="A concise summary...")  # Optional
    pmid: str = Field(default="", description="The PubMed ID of the paper.")  # Optional
    pmcid: str | None = Field(default=None, description="The PubMed Central ID, if available.")


class ResearchState(TypedDict):
    query: str 
    papers: List[Paper]
    full_texts: List[str]
    retriever: object
    analysis: str  
    critique: str 
    report: str

#llm = ChatOpenAI(model="o3-mini")



# use your local Ollama model with tool calling support
#llm = ChatOllama(model="gpt-oss:20b", temperature=0)
llm = ChatOllama(model="magistral:24b", temperature=0)
#llm = ChatOllama(model="qwen3:4b", temperature=0)

def create_agent(prompt: ChatPromptTemplate, tools: list = None):
    if tools is None:
        return prompt | llm
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools)

# --- SEARCH AGENT (No changes) ---
search_agent = create_agent(
    prompt=ChatPromptTemplate.from_messages([
        ("system", "You are an expert research assistant. Your goal is to find relevant scientific papers for a given query."),
        ("system", "Use pubmed_search_tool first to get titles and PMCIDs."),
        ("system", "Use pubmed_search_tool first to get titles and PMCIDs."),
        ("system", "For each paper, use esummary_tool (if available) or web_search for authors, abstract summary, PMID, and DOI/URL."),
        ("system", "Compile into a list of dicts: [{'title': str, 'authors': ['Author1', ...], 'url': str, 'summary': str, 'pmid': str, 'pmcid': str}, ...]."),
        ("system", "If data is missing, use placeholders like [] for authors, '' for url/pmid, 'Summary not found.' for summary."),
        ("system", "Output ONLY the JSON list, e.g., [{'title': '...', ...}]. No other text."),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}")
    ]),
    tools=all_tools
)

def search_node(state: ResearchState):
    print("--- SEARCHING ---")
    query = state["query"]
    result = search_agent.invoke({"query": query})
    
    papers_data = result.get('output', [])
    
    if isinstance(papers_data, str):
        try:
            papers_data = ast.literal_eval(papers_data)
        except (ValueError, SyntaxError):
            try:
                papers_data = json.loads(papers_data)
            except Exception:
                print("--- WARNING: Failed to parse agent output. ---")
                print(f"--- RAW OUTPUT: {papers_data} ---")
                papers_data = []
    if not isinstance(papers_data, list):
        print(f"--- WARNING: Expected a list of papers, but got {type(papers_data)}. ---")
        papers_data = []
            
    papers_list = [Paper(**p) for p in papers_data]
    
    print(f"--- FOUND {len(papers_list)} PAPERS ---")
    for paper in papers_list:
        print(f"  -> Title: {paper.title}")
        print(f"     PMID: {paper.pmid} | PMCID: {paper.pmcid or 'N/A'}")
    return {"papers": papers_list}

def rag_node(state: ResearchState):
    """Fetches full text for papers with PMCIDs and creates a RAG retriever."""
    print("--- FETCHING & INDEXING FULL TEXTS ---")
    papers_with_text = []
    titles = []
    
    for paper in state["papers"]:
        if paper.pmcid:
            full_text = fetch_pmc_full_text(paper.pmcid)
            if not full_text.startswith("Error"):
                papers_with_text.append(full_text)
                titles.append(paper.title)

    if not papers_with_text:
        print("--- NO FULL TEXTS FOUND, SKIPPING RAG ---")
        return {"full_texts": [], "retriever": None}
    
    retriever = create_rag_retriever(papers_with_text, titles)
    
    return {"full_texts": papers_with_text, "retriever": retriever}

def analysis_node(state: ResearchState):
    """The 'Analysis' node. Summarizes and synthesizes the papers using RAG."""
    print("--- ANALYZING (WITH RAG) ---")
    if not state["retriever"]:
        return {"analysis": "No full-text papers were found to analyze."}

    retrieval_tool = Tool(
        name="information_retriever",
        func=state["retriever"].invoke,
        description="Use this tool to retrieve relevant passages from the research papers to answer a question."
    )
    
    analysis_rag_agent = create_agent(
        prompt=ChatPromptTemplate.from_messages([
            ("system", "You are a scientific analysis expert. Your role is to synthesize findings from a body of research using the provided retrieval tool."),
            ("system", "First, formulate a series of questions to understand the key findings, methodologies, and conclusions from the research."),
            ("system", "For each question, use the `information_retriever` tool to find relevant passages."),
            ("system", "Synthesize the retrieved information into a cohesive analysis. Do not add new information or critique the work. Cite the source document for your findings."),
            ("human", "Synthesize the research on the topic: {query}"),
        ]),
        tools=[retrieval_tool]
    )

    result = analysis_rag_agent.invoke({"query": state["query"]})
    return {"analysis": result['output']}

def critique_node(state: ResearchState):
    """The 'Critique' node. Identifies gaps and future directions using RAG."""
    print("--- CRITIQUING (WITH RAG) ---")
    if not state["retriever"]:
        return {"critique": "No full-text analysis was performed, so no critique can be generated."}
        
    retrieval_tool = Tool(
        name="analysis_retriever",
        func=state["retriever"].invoke,
        description="Use this tool to retrieve specific details from the research papers to find gaps, contradictions, or unanswered questions."
    )
    
    critique_rag_agent = create_agent(
        prompt=ChatPromptTemplate.from_messages([
            ("system", "You are a research critic. Your job is to identify gaps and unanswered questions from a body of research."),
            ("system", "Based on the provided analysis, use the `analysis_retriever` tool to find specific passages in the source texts to support your critique."),
            ("system", "Identify the following: \n- Gaps in the current research.\n- Contradictions or conflicting findings between papers.\n- Open questions or areas that require future investigation."),
            ("human", "Here is the analysis of the research: {analysis}\n\nPlease generate a critique based on this and the source texts."),
        ]),
        tools=[retrieval_tool]
    )
    
    result = critique_rag_agent.invoke({"analysis": state["analysis"]})
    return {"critique": result['output']}

writer_agent = create_agent(
    prompt=ChatPromptTemplate.from_messages([
        ("system", "You are a scientific writer. Your task is to compose a final, comprehensive research report in a clear, human-readable format."),
        ("system", "Use the provided analysis, critique, and list of papers to structure the report."),
        ("system", "The report should include the following sections: a detailed summary based on the analysis, a section on open questions and future directions from the critique, and a list of references."),
        ("human", "Please generate a full research report based on the following information:\n\n"
         "## Research Topic ##\n{query}\n\n"
         "## Synthesized Analysis ##\n{analysis}\n\n"
         "## Identified Gaps & Future Directions ##\n{critique}\n\n"
         "## References ##\n{papers}"),
    ])
)

def writer_node(state: ResearchState):
    """The 'Writer' node. Compiles all information into the final report."""
    print("--- WRITING REPORT ---")
    papers_str = "\n".join([f"- {p.title} by {', '.join(p.authors)}. URL: {p.url}" for p in state["papers"]])
    
    report = writer_agent.invoke({
        "query": state["query"],
        "analysis": state["analysis"],
        "critique": state["critique"],
        "papers": papers_str
    })
    return {"report": report.content}

graph = StateGraph(ResearchState)

graph.add_node("search", search_node)
graph.add_node("rag", rag_node)
graph.add_node("analyze", analysis_node)
graph.add_node("critique", critique_node)
graph.add_node("write", writer_node)

graph.set_entry_point("search")
graph.add_edge("search", "rag")
graph.add_edge("rag", "analyze")
graph.add_edge("analyze", "critique")
graph.add_edge("critique", "write")
graph.add_edge("write", END)

research_graph = graph.compile()


if __name__ == "__main__":
    query = input("Hello, I'm Athena, your AI research assistant. What topic can I help you with today? ")
    final_state = None
    for state_update in research_graph.stream({"query": query}):
        last_completed_node = list(state_update.keys())[-1]
        print(f"Finished '{last_completed_node}' step.")
        final_state = state_update[last_completed_node]

    final_report = final_state.get("report", "No report was generated.")
    
    save_to_txt(data=final_report, filename_prefix="research_report_rag")