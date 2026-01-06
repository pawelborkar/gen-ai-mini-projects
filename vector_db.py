import chromadb
import uuid
from chunking_types import chunk   

chroma_client = chromadb.PersistentClient(path='./chroma_data/')
collection = chroma_client.get_or_create_collection(name="docs")

text = """
Google — Origin and Early History

Founders and background
- Larry Page (born 1973) — graduate student in computer science at Stanford University.
- Sergey Brin (born 1973) — graduate student in computer science at Stanford University.
- Meeting: Page and Brin met in 1995 at Stanford; they initially disagreed academically but later collaborated.

Early research and motivation
- Project name: BackRub (1996–1997).
- Motivation: Improve web search by ranking pages using link structure rather than relying solely on keyword frequency. Page and Brin observed that hyperlinks act as votes of confidence; pages linked by many important pages are themselves likely important.
- Core idea: Use the link graph of the World Wide Web to compute an objective measure of page importance.

Key technical innovation — PageRank
- PageRank concept: A recursive algorithm that assigns each web page a numeric weight representing its relative importance. A page receives a higher rank if it is linked to by many high-ranked pages.
- Mathematical model: Treat the web as a directed graph; PageRank is the principal eigenvector of a modified hyperlink matrix (a stochastic matrix with damping to model random jumps).
- Damping factor: Typically set around 0.85 to represent probability of following links versus jumping to a random page.
- Computation: Iterative methods (power iteration) on large sparse matrices; suitable for large-scale computation and convergence.

Development and prototype (1996–1998)
- BackRub implementation: Ran on Stanford servers; demonstrated superior ranking quality compared to existing search engines of the time.
- Advantages: Better relevance for queries, reduced susceptibility to simple keyword-stuffing tricks, and scalability in ranking using link analysis.
- User interface: Early interface was simple; performance improvements made it practical for broader use.

Name change and incorporation
- Name evolution: From BackRub to "Google." The name "Google" is a play on "googol," the mathematical term for 10^100, reflecting the founders’ mission to organize a vast amount of information.
- Incorporation: Google Inc. was incorporated on September 4, 1998.
- Initial funding:
  - Small seed funding from friends and family.
  - A notable early investment: $100,000 from Andy Bechtolsheim (co-founder of Sun Microsystems), written as a check to "Google Inc." before the company officially existed.
  - Additional angel and venture funding followed (e.g., from venture capital firms like Kleiner Perkins and Sequoia Capital).

Early growth and milestones (1998–2001)
- First office: A garage in Menlo Park, California, rented from Susan Wojcicki (later a Google executive).
- Early product focus: High-quality web search with fast, relevant results; emphasis on engineering and scalable infrastructure.
- Infrastructure innovations:
  - Custom distributed systems using inexpensive commodity hardware.
  - MapReduce-like ideas for processing large datasets emerged later as Google scaled.
- Advertising model: Development of AdWords (launched 2000) introduced targeted text ads tied to search queries and auction mechanisms for ad placement, which later became the primary revenue source.
- Expansion: Rapid hiring of engineers, expansion of data centers, and growth in index size and query volume.
- Leadership: Eric Schmidt joined as CEO in 2001 to provide experienced management while Page and Brin focused on product and research.

Academic roots and intellectual property
- PhD thesis: Larry Page’s 1998 PhD thesis formalized the PageRank algorithm and its application to web search.
- Patents: Google secured patents covering PageRank and related technologies, forming part of its early intellectual property portfolio.

Cultural and operational foundations
- Engineering culture: Intense focus on algorithmic excellence, measurement, iteration, and scalable systems.
"""

docs = chunk(text)
# for i, doc in enumerate(docs):
#     print(f"\n {i}: {doc}")

collection.add(
        ids = [str(uuid.uuid4()) for _ in range(len(docs))],
        documents = docs,
        metadatas = [{"line" : line} for line in range(len(docs))]
        )

results = collection.query(
        query_texts=["Who was the first investor in google?"],
        n_results=1
)
# print(results)

for i, query_result in enumerate(results["documents"]):
    print(f"\nQuery No. {i}")
    print("\n".join(query_result))




