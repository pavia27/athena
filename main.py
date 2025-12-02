import os
import ast
import json
import argparse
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

parser = argparse.ArgumentParser(description='Run Ollama chatbot with configurable model and temperature')
parser.add_argument('--model', type=str, default='qwen3:4b', 
                    help='Ollama model to use (default: qwen3:4b), additional options: gpt-oss:20b or magistral:24b')
parser.add_argument('--temperature', type=float, default=0.1, 
                    help='Temperature for model sampling (default: 0.1)')
args = parser.parse_args()

class Paper(BaseModel):
    title: str = Field(..., description="The title of the research paper.") # Required
    authors: list[str] = Field(default_factory=list, description="The list of authors of the paper.") # Now optional with empty list
    url: str = Field(default="", description="The URL or DOI link to the paper.") # Optional
    summary: str = Field(default="No summary available.", description="A concise summary...") # Optional
    pmid: str = Field(default="", description="The PubMed ID of the paper.") # Optional
    pmcid: str | None = Field(default=None, description="The PubMed Central ID, if available.")

class ResearchState(TypedDict):
    query: str
    papers: List[str]
    full_texts: List[str]
    retriever: object
    analysis: str
    critique: str
    report: str

# use your local Ollama model with tool calling support
llm = ChatOllama(model=args.model, temperature=args.temperature)


def create_agent(prompt: ChatPromptTemplate, tools: list = None):
    if tools is None:
        return prompt | llm
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, return_intermediate_steps=True)

# --- SEARCH AGENT ---
search_agent = create_agent(
    prompt=ChatPromptTemplate.from_messages([
        ("system", "You are an expert research assistant. Your first task is to convert the user's general question or lay query into a highly targeted PubMed search string. Use technical or domain-specific terms."),
        ("system", "Run the pubmed_search_tool to find PubMed Central papers relevant to your revised search string."),
        ("system", "Always print the final search string you used."),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}")
    ]),
    tools=all_tools
)

# Updated search_node
def search_node(state: ResearchState):
    print("--- SEARCHING ---")
    query = state["query"]
    result = search_agent.invoke({"query": query})
    papers_data = []
    # NEW LOGIC: Extract data from the tool execution, not the text response
    if "intermediate_steps" in result:
        for action, observation in result["intermediate_steps"]:
            # Check if the tool called was the pubmed search
            if action.tool == "pubmed_search":
                papers_data = observation
                break
    # Fallback: If papers_data is still empty, try the old parsing method
    if not papers_data:
        output_text = result.get('output', '')
        if isinstance(output_text, str):
            try:
                import ast
                # distinct fix: find the list part of string if embedded in text
                start = output_text.find('[')
                end = output_text.rfind(']') + 1
                if start != -1 and end != -1:
                    papers_data = ast.literal_eval(output_text[start:end])
                else:
                    papers_data = ast.literal_eval(output_text)
            except Exception:
                papers_data = []
    pmcids = [p["pmcid"] for p in papers_data if "pmcid" in p]
    selected_pmcids = pmcids[:8]
    print(f"--- Passing these PMCIDs to next step: {selected_pmcids} ---")
    new_state = dict(state)
    new_state.update({"pmcids": selected_pmcids, "papers": papers_data})
    return new_state


# Update rag_node to pass forward all relevant state and "papers"
def rag_node(state: ResearchState):
    print("--- FETCHING & INDEXING FULL TEXTS ---")
    pmcids = state.get("pmcids", [])
    new_state = dict(state)
    if not pmcids:
        print("--- ERROR: No PMCIDs provided from search. Skipping RAG. ---")
        new_state.update({"full_texts": [], "retriever": None})
        return new_state
    papers_with_text = []
    for pmcid in pmcids:
        full_text = fetch_pmc_full_text(pmcid)
        if not full_text.startswith("Error"):
            papers_with_text.append(full_text)
    if not papers_with_text:
        print("--- NO FULL TEXTS FOUND, SKIPPING RAG ---")
        new_state.update({"full_texts": [], "retriever": None})
        return new_state
    retriever = create_rag_retriever(papers_with_text, pmcids)
    new_state.update({"full_texts": papers_with_text, "retriever": retriever})
    return new_state

# Update analysis_node with pass-through
def analysis_node(state: ResearchState):
    print("--- ANALYZING (WITH RAG) ---")
    new_state = dict(state)
    if not state["retriever"]:
        new_state.update({"analysis": "No full-text papers were found to analyze."})
        return new_state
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
            ("human", "Synthesize the research on the topic: {query}")
        ]),
        tools=[retrieval_tool]
    )
    result = analysis_rag_agent.invoke({"query": state["query"]})
    new_state.update({"analysis": result['output']})
    return new_state

# Update critique_node with pass-through
def critique_node(state: ResearchState):
    print("--- CRITIQUING (WITH RAG) ---")
    new_state = dict(state)
    if not state["retriever"]:
        new_state.update({"critique": "No full-text analysis was performed, so no critique can be generated."})
        return new_state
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
            ("human", "Here is the analysis of the research: {analysis}\n\nPlease generate a critique based on this and the source texts.")
        ]),
        tools=[retrieval_tool]
    )
    result = critique_rag_agent.invoke({"analysis": state["analysis"]})
    new_state.update({"critique": result['output']})
    return new_state

writer_agent = create_agent(
    prompt=ChatPromptTemplate.from_messages([
        ("system", "You are a scientific writer. Your task is to compose a final, comprehensive research report in a clear, human-readable format."),
        ("system", "Use the provided analysis, critique, and list of papers to structure the report."),
        ("system", "The report should include the following sections: a detailed summary based on the analysis, a section on open questions and future directions from the critique, and a list of references."),
        ("human", "Please generate a full research report based on the following information:\n\n"
         "## Research Topic ##\n{query}\n\n"
         "## Synthesized Analysis ##\n{analysis}\n\n"
         "## Identified Gaps & Future Directions ##\n{critique}\n\n"
         "## References ##\n{papers}")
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
    return {"report": report['output'] if isinstance(report, dict) else report.content}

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
    if hasattr(final_report, 'content'):
        final_report = final_report.content
    save_to_txt(data=final_report, filename_prefix="research_report_rag")