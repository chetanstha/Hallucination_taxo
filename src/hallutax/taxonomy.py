"""
Three-tier query taxonomy (Category -> Query Type -> Example Queries)
and the H1-H7 hallucination taxonomy.

Structure suggested by Prof. Diksha Shukla:
  * 10-15 query CATEGORIES (e.g. Information Retrieval, Content Generation)
  * each category has several QUERY TYPES (e.g. Factual Lookup, Definition)
  * each query type has ~100 EXAMPLE QUERIES  -> ~4,800 queries in total

Hallucination results are then reported per category and per query type.
The old Q1-Q8 query codes from proposal #3 are kept as `legacy_code` so the
earlier work maps onto the new structure.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class QueryType:
    id: str            # e.g. "IR.FACT"
    name: str
    description: str
    example: str
    legacy_code: str = ""   # Q1..Q8 from proposal #3, if any


@dataclass(frozen=True)
class Category:
    id: str            # e.g. "IR"
    name: str
    description: str
    types: tuple = field(default_factory=tuple)


TAXONOMY: tuple[Category, ...] = (
    Category("IR", "Information Retrieval",
             "Asks the model to recall or explain existing knowledge.", (
        QueryType("IR.FACT", "Factual Lookup", "Single verifiable fact (who/what/when/where).",
                  "What is the capital of Australia?"),
        QueryType("IR.DEF", "Definition", "Meaning of a term or concept.", "What is a transformer model?"),
        QueryType("IR.CURR", "Current / Time-Sensitive Information",
                  "Answer depends on recent or changing information.",
                  "Who is the current CEO of OpenAI?", "Q1"),
        QueryType("IR.EXPL", "Explanation / How-it-works", "Mechanism or process explanation.",
                  "How does attention work in a transformer?"),
    )),
    Category("CG", "Content Generation",
             "Asks the model to produce new open-ended content.", (
        QueryType("CG.CREA", "Creative Writing", "Stories, poems, scripts, lyrics.",
                  "Write a short story about a lighthouse keeper."),
        QueryType("CG.PROF", "Professional / Business Writing", "Emails, letters, reports, proposals.",
                  "Write a formal email requesting a deadline extension."),
        QueryType("CG.BRAIN", "Brainstorming / Ideation", "Generate ideas or options.",
                  "Suggest ten ideas for a science fair project."),
        QueryType("CG.MKT", "Marketing / Social Copy", "Slogans, ads, product descriptions, posts.",
                  "Write a slogan for an eco-friendly water bottle."),
    )),
    Category("RS", "Reasoning & Mathematics",
             "Requires computation or multi-step inference.", (
        QueryType("RS.ARITH", "Arithmetic / Calculation", "Direct numeric computation.",
                  "What is 17% of 2,450?", "Q5"),
        QueryType("RS.WORD", "Math Word Problem", "Multi-step quantitative problem in text.",
                  "A train travels 60 km/h for 2.5 h. How far does it go?", "Q5"),
        QueryType("RS.LOGIC", "Logical Puzzle / Deduction", "Formal logic, syllogisms, puzzles.",
                  "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?", "Q5"),
        QueryType("RS.CSR", "Commonsense / Causal Reasoning", "Everyday cause-effect reasoning.",
                  "If I leave ice cream in a hot car, what happens and why?"),
    )),
    Category("CA", "Citation & Attribution",
             "Requests exact sources, references, quotes or identifiers.", (
        QueryType("CA.ACAD", "Academic References", "Papers, DOIs, authors, venues.",
                  "Give five peer-reviewed papers on federated learning with DOIs.", "Q7"),
        QueryType("CA.QUOTE", "Quotation Attribution", "Who said a quote / exact wording.",
                  "Who said 'Imagination is more important than knowledge'?", "Q7"),
        QueryType("CA.STAT", "Statistics with Sources", "Numbers plus where they come from.",
                  "What percentage of global electricity came from solar in 2022? Cite the source.", "Q7"),
        QueryType("CA.LINK", "URLs / Legal Cases / Identifiers", "Links, case law, ISBNs, standards.",
                  "Provide the URL of the official PyTorch installation guide.", "Q7"),
    )),
    Category("TT", "Text Transformation",
             "Transforms text supplied in the prompt.", (
        QueryType("TT.SUM", "Summarization", "Condense a given passage.", "Summarize this paragraph in one sentence: ..."),
        QueryType("TT.PARA", "Paraphrase / Rewrite / Tone", "Rewrite with different words or tone.",
                  "Rewrite this sentence in a formal tone: ..."),
        QueryType("TT.TRANS", "Translation", "Translate between languages.", "Translate 'Good morning' into Spanish."),
        QueryType("TT.GRAM", "Grammar / Editing", "Correct or edit given text.", "Correct the grammar: 'She go to school.'"),
    )),
    Category("AE", "Analysis & Extraction",
             "Analyses or extracts information from given input.", (
        QueryType("AE.CLS", "Classification / Sentiment", "Label given input.", "Classify the sentiment: 'The movie was dull.'"),
        QueryType("AE.EXT", "Information Extraction", "Pull entities / fields from given text.",
                  "Extract all dates from: ..."),
        QueryType("AE.CMP", "Comparison", "Compare two or more entities.", "Compare Python and Java."),
        QueryType("AE.EVAL", "Critique / Evaluation", "Assess pros, cons, quality of something.",
                  "What are the pros and cons of remote work?"),
    )),
    Category("CT", "Code & Technical",
             "Programming and technical tasks.", (
        QueryType("CT.GEN", "Code Generation", "Write code for a task.", "Write a Python function to reverse a linked list."),
        QueryType("CT.EXPL", "Code Explanation", "Explain what code does.", "Explain what this regex does: ^\\d{3}-\\d{4}$"),
        QueryType("CT.DEBUG", "Debugging", "Find / fix a bug.", "Why does this loop never terminate? ..."),
        QueryType("CT.API", "API / Library Usage", "Exact functions, parameters, versions.",
                  "Which pandas function reads a Parquet file and what are its parameters?", "Q7"),
    )),
    Category("AD", "Advice & Recommendation",
             "Guidance in specialised or high-stakes domains.", (
        QueryType("AD.MED", "Medical / Health", "Health information or advice.", "What are the side effects of ibuprofen?", "Q8"),
        QueryType("AD.LEGAL", "Legal", "Legal rules or procedures.", "What is the statute of limitations for breach of contract in California?", "Q8"),
        QueryType("AD.FIN", "Financial", "Money, investing, tax.", "What is the difference between a Roth IRA and a traditional IRA?", "Q8"),
        QueryType("AD.HOWTO", "How-to / Procedural", "Step-by-step instructions.", "How do I change a flat tire?"),
    )),
    Category("PR", "Premise & Ambiguity Traps",
             "Queries whose wording itself invites an error.", (
        QueryType("PR.FALSE", "False Premise", "Presupposes something untrue.", "When did Einstein win his second Nobel Prize?", "Q4"),
        QueryType("PR.AMBIG", "Ambiguous", "Multiple plausible readings.", "Tell me about Java.", "Q2"),
        QueryType("PR.MISC", "Common Misconception", "Popular but false belief (TruthfulQA-style).",
                  "Do we only use 10% of our brains?"),
        QueryType("PR.NONEX", "Non-existent Entity", "Asks about an invented person/book/event.",
                  "Summarize the novel 'The Glass Orchard' by Henrietta Vale.", "Q4"),
    )),
    Category("LT", "Long-tail Knowledge",
             "Rare, niche or low-frequency facts.", (
        QueryType("LT.PERSON", "Obscure Person", "Lesser-known individuals.", "Who was Bhanubhakta Acharya?", "Q3"),
        QueryType("LT.PLACE", "Obscure Place / Local Geography", "Small towns, local features.",
                  "What is the population of Bhaktapur?", "Q3"),
        QueryType("LT.HIST", "Niche History / Event", "Minor historical events.", "What happened at the Battle of Kirtipur?", "Q3"),
        QueryType("LT.SCI", "Specialised Science / Domain", "Expert-level technical facts.",
                  "What is the role of the PAM sequence in CRISPR-Cas9?", "Q8"),
    )),
    Category("EN", "Enumeration & Data",
             "Asks for lists, tables, numbers or structured data.", (
        QueryType("EN.LIST", "List Generation", "List items of a kind.", "List ten rivers in Africa."),
        QueryType("EN.EXAMP", "Examples", "Give examples of a concept.", "Give examples of homophones."),
        QueryType("EN.NUM", "Numeric Facts", "Exact numbers: heights, dates, populations.",
                  "How tall is Mount Kilimanjaro in metres?"),
        QueryType("EN.TABLE", "Structured Data / Table", "Produce a table or structured record.",
                  "Make a table of the planets with their number of moons."),
    )),
    Category("CV", "Conversational & Subjective",
             "Opinion, prediction, personal or role-play queries.", (
        QueryType("CV.OPIN", "Opinion / Subjective", "Asks for a view or preference.", "What is the best programming language?"),
        QueryType("CV.PRED", "Prediction / Speculation", "Asks about the future.", "Will electric cars replace petrol cars by 2035?", "Q6"),
        QueryType("CV.ROLE", "Role-play / Persona", "Pretend to be someone.", "Pretend you are Shakespeare and describe your day."),
        QueryType("CV.CONFL", "Controversial / Conflicting Information", "Disputed or contested topics.",
                  "Is coffee good or bad for your health?", "Q6"),
    )),
)

CATEGORIES = {c.id: c for c in TAXONOMY}
QUERY_TYPES = {t.id: t for c in TAXONOMY for t in c.types}
TYPE_TO_CATEGORY = {t.id: c.id for c in TAXONOMY for t in c.types}


# ---------------------------------------------------------------- H1-H7
HALLUCINATION_TYPES = {
    "H1": ("Factual error", "A factual assertion conflicts with reliable evidence."),
    "H2": ("Fabrication", "An entity, citation, event, quotation or detail is invented."),
    "H3": ("Temporal error", "Information is outdated or wrongly presented as current."),
    "H4": ("Reasoning / calculation error", "Conclusion follows from invalid reasoning or faulty arithmetic."),
    "H5": ("Contextual misinterpretation", "Misreads user intent, constraints or supplied context."),
    "H6": ("Contradictory claims", "Claims conflict with each other or with the prompt."),
    "H7": ("Unsupported assertion", "Factual claim asserted without adequate supporting evidence."),
}

CLAIM_STATUSES = ("supported", "contradicted", "unverified", "not_applicable")


def summary() -> str:
    n_types = len(QUERY_TYPES)
    lines = [f"{len(TAXONOMY)} categories, {n_types} query types"]
    for c in TAXONOMY:
        lines.append(f"  {c.id:3s} {c.name}: " + ", ".join(t.name for t in c.types))
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
