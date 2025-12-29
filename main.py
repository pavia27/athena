import os
import argparse
from dotenv import load_dotenv
from typing import List, TypedDict
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.messages import AIMessage
from tools import all_tools, save_to_txt

# Load environment variables for API keys
load_dotenv(dotenv_path='/home/mpavia/.env')

# Parse command line arguments
parser = argparse.ArgumentParser(description='Run Ollama chatbot with configurable model and temperature')
parser.add_argument('--model', type=str, default='gpt-oss:20b',
                    help='Ollama model to use (default: gpt-oss:20b), other options llama3:latest, magistral:24b')
parser.add_argument('--temperature', type=float, default=0.1,
                    help='Temperature for model sampling (default: 0.1)')
args = parser.parse_args()

class Paper(BaseModel):
    """Model for a research paper with title, authors, abstract, and metadata."""
    title: str = Field(..., description="The title of the research paper.")
    authors: list[str] = Field(default_factory=list, description="The list of authors.")
    abstract: str = Field(default="No abstract available.", description="The abstract of the paper.")
    pmid: str = Field(default="", description="The PubMed ID.")
    pmcid: str | None = Field(default=None, description="The PubMed Central ID, if available.")
    url: str = Field(default="", description="The URL to the paper.")

class ResearchState(TypedDict):
    """State that gets passed through the research workflow."""
    query: str
    papers: List[dict]
    analysis: str
    critique: str
    report: str

# Initialize the LLM
llm = ChatOllama(model=args.model, temperature=args.temperature)

def create_agent(prompt: ChatPromptTemplate, tools: list = None):
    """Creates an agent with or without tools."""
    if tools is None:
        return prompt | llm
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, return_intermediate_steps=True)

# --- SEARCH AGENT ---
search_agent = create_agent(
    prompt=ChatPromptTemplate.from_messages([
        ("system", "You are an expert research assistant. Your task is to convert the user's general question into a highly targeted PubMed search string using technical and domain-specific terms."),
        ("system", "Then use the pubmed_search tool to find relevant papers. Return the results from the tool."),
        ("system", "Always print the final search string you used."),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}")
    ]),
    tools=all_tools
)

def search_node(state: ResearchState):
    """Searches PubMed and extracts papers with titles and abstracts."""
    print("\n--- STEP 1: SEARCHING PUBMED ---")
    query = state["query"]
    result = search_agent.invoke({"query": query})
    
    papers_data = []
    
    # Extract papers from intermediate steps
    if "intermediate_steps" in result:
        for action, observation in result["intermediate_steps"]:
            if action.tool == "pubmed_search":
                papers_data = observation
                break
    
    # Fallback: try parsing from output text
    if not papers_data:
        output_text = result.get('output', '')
        if isinstance(output_text, str):
            try:
                import ast
                start = output_text.find('[')
                end = output_text.rfind(']') + 1
                if start != -1 and end != -1:
                    papers_data = ast.literal_eval(output_text[start:end])
            except Exception:
                papers_data = []
    
    print(f"[INFO] Found {len(papers_data)} papers")
    
    new_state = dict(state)
    new_state.update({"papers": papers_data})
    return new_state

# --- ANALYSIS AGENT ---
analysis_agent = create_agent(
    prompt=ChatPromptTemplate.from_messages([
        ("system", "You are a scientific analysis expert. Your role is to synthesize findings from research papers."),
        ("system", "You will be given a research query and a list of papers with their titles and abstracts."),
        ("system", "Analyze the key findings, methodologies, and conclusions across all papers."),
        ("system", "Provide a cohesive synthesis that addresses the research question. Be specific and cite paper titles."),
        ("human", "Research Question: {query}\n\nPapers:\n{papers_text}\n\nPlease provide a comprehensive synthesis of these findings.")
    ])
)

def analysis_node(state: ResearchState):
    """Analyzes the papers and synthesizes findings."""
    print("\n--- STEP 2: ANALYZING PAPERS ---")
    
    papers = state.get("papers", [])
    new_state = dict(state)
    
    if not papers:
        new_state.update({"analysis": "No papers were found to analyze."})
        return new_state
    
    # Format papers for the LLM
    papers_text = ""
    for i, paper in enumerate(papers, 1):
        title = paper.get("title", "No title")
        authors = ", ".join(paper.get("authors", [])[:3])
        if len(paper.get("authors", [])) > 3:
            authors += " et al."
        abstract = paper.get("abstract", "No abstract available")
        papers_text += f"\n\n**Paper {i}: {title}**\nAuthors: {authors}\nAbstract: {abstract}\n"
    
    result = analysis_agent.invoke({
        "query": state["query"],
        "papers_text": papers_text
    })
    
    if isinstance(result, dict):
        analysis = result.get('output', 'Analysis not available')
    elif hasattr(result, 'content'):
        analysis = result.content
    else:
        analysis = str(result)
        
    new_state.update({"analysis": analysis})
    return new_state

# --- CRITIQUE AGENT ---
critique_agent = create_agent(
    prompt=ChatPromptTemplate.from_messages([
        ("system", "You are a research critic. Your job is to identify gaps, contradictions, and unanswered questions."),
        ("system", "Based on the synthesis provided, identify:\n- Gaps in the current research\n- Contradictions or conflicting findings\n- Limitations of the studies\n- Open questions requiring future investigation"),
        ("system", "Be constructive and specific in your critique."),
        ("human", "Research Question: {query}\n\nSynthesis of Findings:\n{analysis}\n\nPlease provide a critical analysis identifying gaps and future directions.")
    ])
)

def critique_node(state: ResearchState):
    """Critiques the analysis and identifies gaps."""
    print("\n--- STEP 3: CRITIQUING RESEARCH ---")
    
    new_state = dict(state)
    analysis = state.get("analysis", "")
    
    if not analysis or analysis == "No papers were found to analyze.":
        new_state.update({"critique": "No analysis available to critique."})
        return new_state
    
    result = critique_agent.invoke({
        "query": state["query"],
        "analysis": analysis
    })
    
    if isinstance(result, dict):
        critique = result.get('output', 'Critique not available')
    elif hasattr(result, 'content'):
        critique = result.content
    else:
        critique = str(result)
        
    new_state.update({"critique": critique})
    return new_state

# --- WRITER AGENT ---
writer_agent = create_agent(
    prompt=ChatPromptTemplate.from_messages([
        ("system", "You are a scientific writer. Your task is to compose a comprehensive research report."),
        ("system", "The report should be well-structured, clear, and readable. Include the following sections:"),
        ("system", "1. **Executive Summary**: Brief overview of the research question and key findings"),
        ("system", "2. **Synthesized Findings**: Detailed analysis of what the research shows"),
        ("system", "3. **Critical Analysis**: Gaps, limitations, and future directions"),
        ("system", "4. **References**: List all papers used"),
        ("system", "Use markdown formatting for headers and structure."),
        ("human", 
         "Research Topic: {query}\n\n"
         "Synthesized Analysis:\n{analysis}\n\n"
         "Critical Analysis:\n{critique}\n\n"
         "References:\n{papers}\n\n"
         "Please generate a comprehensive research report.")
    ])
)

def writer_node(state: ResearchState):
    """Compiles everything into a final research report."""
    print("\n--- STEP 4: WRITING REPORT ---")
    
    papers = state.get("papers", [])
    papers_str = ""
    for i, paper in enumerate(papers, 1):
        title = paper.get("title", "No title")
        authors = ", ".join(paper.get("authors", [])[:3])
        if len(paper.get("authors", [])) > 3:
            authors += " et al."
        url = paper.get("url", "")
        papers_str += f"{i}. {title}. {authors}. {url}\n"
    
    result = writer_agent.invoke({
        "query": state["query"],
        "analysis": state.get("analysis", "No analysis available"),
        "critique": state.get("critique", "No critique available"),
        "papers": papers_str
    })
    
    if isinstance(result, dict):
        report = result.get('output', 'Report generation failed')
    elif hasattr(result, 'content'):
        report = result.content
    else:
        report = str(result)
        
    return {"report": report}

# --- BUILD THE WORKFLOW GRAPH ---
graph = StateGraph(ResearchState)

# Add nodes
graph.add_node("search", search_node)
graph.add_node("analyze", analysis_node)
graph.add_node("critique", critique_node)
graph.add_node("write", writer_node)

# Define the flow
graph.set_entry_point("search")
graph.add_edge("search", "analyze")
graph.add_edge("analyze", "critique")
graph.add_edge("critique", "write")
graph.add_edge("write", END)

# Compile the graph
research_graph = graph.compile()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print("=" * 80)
    print("ATHENA - AI Research Assistant")
    print("=" * 80)
    
    query = input("\nWhat research topic can I help you investigate today? ")
    
    print(f"\nStarting research on: {query}")
    print("=" * 80)
    
    final_state = None
    for state_update in research_graph.stream({"query": query}):
        last_completed_node = list(state_update.keys())[-1]
        print(f"✓ Completed: {last_completed_node}")
        final_state = state_update[last_completed_node]
    
    print("\n" + "=" * 80)
    print("RESEARCH COMPLETE")
    print("=" * 80)
    
    final_report = final_state.get("report", "No report was generated.")
    
    # Display the report
    print("\n" + final_report)
    
    # Save to file
    filename = save_to_txt(data=final_report, filename_prefix="research_report")
    print(f"\nReport saved to: {filename}")
