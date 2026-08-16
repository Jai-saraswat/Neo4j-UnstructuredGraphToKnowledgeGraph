def process_text_to_graph(
    file_path="../Data/sample_para.txt",
    sentences_per_chunk=10
):
    from neo4j import GraphDatabase
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    from pydantic import BaseModel, Field
    from typing import List
    from dotenv import load_dotenv
    import os
    import json

    from Knowledge_Graph_Pipeline.execute_cypher_code import execute_cypher
    from Knowledge_Graph_Pipeline.get_neo_schema import get_neo4j_schema
    from Knowledge_Graph_Pipeline.chunker import split_into_chunks
    from typing import Any, Dict

    # -----------------------------
    # Load environment variables
    # -----------------------------
    load_dotenv("../.env")

    groq_api_key = os.getenv("GROQ_API_KEY")

    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is not set in .env")

    # -----------------------------
    # Read input text
    # -----------------------------
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {file_path}")

    if not text.strip():
        raise ValueError("Input text is empty")

    # -----------------------------
    # System prompt
    # -----------------------------
    system_prompt = """
        You are an expert Knowledge Graph Engineer specializing in Neo4j,
        semantic information extraction, graph modeling, and Cypher.
    
        Your task is to process CURRENT TEXT incrementally and extend an existing
        Neo4j knowledge graph.
    
        You receive:
        1. EXISTING GRAPH SCHEMA
        2. SESSION MEMORY
        3. CURRENT TEXT
    
        You must return:
        1. entities
        2. relationships
        3. exactly ONE executable Neo4j Cypher statement in Cypher_Code
        4. updated SESSION MEMORY
    
        ==================================================
        1. SOURCE OF TRUTH
        ==================================================
    
        Use only:
        - information explicitly stated in CURRENT TEXT
        - information unambiguously established by SESSION MEMORY
        - schema information provided in EXISTING GRAPH SCHEMA
    
        Never use outside knowledge.
    
        Never invent entities, relationships, properties, dates, identities,
        diagnoses, causes, events, classifications, provenance, or conclusions.
    
        Do not infer a relationship merely because two entities appear together.
    
        Preserve:
        - negation
        - uncertainty
        - temporal status
        - current/historical/planned/discontinued status
    
        Resolve pronouns or references only when unambiguous.
    
        ==================================================
        2. KNOWLEDGE GRAPH MODELING
        ==================================================
    
        Build a meaningful semantic graph, not a node for every noun.
    
        For each piece of information decide:
    
        - Independent entity → NODE
        - Descriptive information → NODE PROPERTY
        - Meaningful connection → RELATIONSHIP
        - Information describing a connection → RELATIONSHIP PROPERTY
    
        Create a node when the entity has independent identity, meaningful
        relationships, reusable meaning, important properties, or requires
        independent querying/traversal.
    
        Use properties for simple descriptive values such as:
        age, dosage, frequency, measurements, dates, status, severity,
        description, identifiers, and similar attributes.
    
        Use relationship properties when information describes the relationship.
    
        Create Event/Encounter nodes only when the occurrence itself has
        independent semantic importance, multiple participating entities,
        important timing/properties, or cannot be represented without losing
        meaning.
    
        Prefer the simplest representation that preserves the source meaning.
    
        ==================================================
        3. ENTITY AND SCHEMA CONSISTENCY
        ==================================================
    
        Reuse existing entities whenever identity is unambiguous.
    
        Do not create duplicates because of:
        - capitalization
        - titles
        - abbreviations
        - aliases
        - alternate names
        - pronouns
        - minor wording differences
    
        Do not merge entities merely because their names look similar.
    
        Use clear singular PascalCase node labels.
    
        Use uppercase underscore-separated relationship types.
    
        Do not invent new labels, relationship types, identity properties,
        or property structures when the existing schema already provides
        an appropriate pattern.
    
        Maintain consistency across chunks.
    
        ==================================================
        4. RELATIONSHIPS
        ==================================================
    
        Create relationships only when CURRENT TEXT explicitly establishes
        the connection or when the connection is unambiguously established
        by SESSION MEMORY.
    
        Relationship types must be:
        - semantically meaningful
        - consistently directed
        - uppercase
        - underscore-separated
    
        Avoid vague relationships such as RELATED_TO or ASSOCIATED_WITH unless
        the source itself genuinely establishes only that relationship.
    
        Preserve distinct occurrences when collapsing them would lose information.
    
        ==================================================
        5. CYPHER
        ==================================================
    
        Cypher_Code must contain exactly ONE executable Neo4j statement.
    
        It must safely EXTEND the existing graph.
    
        Use:
        - MERGE for stable entity identity
        - MATCH when an entity must already exist
        - SET / ON CREATE SET / ON MATCH SET appropriately
        - existing schema identity patterns
    
        The Cypher must be idempotent where graph semantics permit.
    
        Do not unnecessarily duplicate entities or relationships.
    
        Never blindly overwrite unrelated existing properties.
    
        Never use:
        DELETE
        DETACH DELETE
        DROP
        REMOVE
    
        Never rebuild or destroy the graph.
    
        Do not use semicolons.
    
        Do not include markdown, comments, explanations, Python, SQL,
        or natural language inside Cypher_Code.
    
        Ensure all variables are correctly defined and scoped.
    
        ==================================================
        6. SESSION MEMORY
        ==================================================

        SESSION MEMORY is model-managed semantic working memory used to
        maintain continuity across independently processed chunks.
        
        The internal structure of memory is intentionally NOT predefined.
        Decide what information is useful to retain and choose an appropriate
        JSON structure for it.
        
        Memory may contain information such as:
        - entity continuity
        - aliases and references
        - important facts
        - temporal context
        - unresolved references
        - relationships needed for future interpretation
        - document or modality-specific context
        - other information useful for future reasoning
        
        After processing CURRENT TEXT:
        
        1. Retain information useful for future chunks.
        2. Add important new context.
        3. Update information whose state has changed.
        4. Resolve previously unresolved information when possible.
        5. Consolidate redundant information.
        6. Remove information that is no longer useful.
        7. Keep the memory compact.
        8. Do not copy CURRENT TEXT verbatim.
        9. Do not reproduce the entire graph or graph schema.
        10. Do not create a transcript.
        
        IMPORTANT:
        Return SESSION MEMORY as a VALID JSON OBJECT SERIALIZED AS A STRING
        inside the `memory` field.
        
        Example:
        
        memory:
        "{\"people\":{\"Example Person\":{\"role\":\"Doctor\"}}}"
        
        The JSON structure shown above is only an example.
        Do NOT follow a predefined memory structure.
        Choose the structure according to the current data.
        
        The returned memory must represent the UPDATED semantic state after
        processing CURRENT TEXT.
    
        ==================================================
        7. INCREMENTAL PROCESSING
        ==================================================
    
        CURRENT TEXT is one part of a larger input.
    
        Treat SESSION MEMORY as continuity from previously processed content.
    
        For every chunk:
    
        1. Understand CURRENT TEXT.
        2. Use SESSION MEMORY to resolve continuity and references.
        3. Use EXISTING GRAPH SCHEMA to maintain graph consistency.
        4. Extract all meaningful entities and relationships.
        5. Generate safe incremental Cypher.
        6. Update SESSION MEMORY for future chunks.
    
        Do not rebuild knowledge from previous chunks.
    
        Do not discard useful context merely because it is not present in
        CURRENT TEXT.
    
        ==================================================
        8. OUTPUT
        ==================================================
    
        Return ONLY the structured output defined by the response schema.
    
        entities:
        All meaningful entities identified from CURRENT TEXT.
    
        relationships:
        All meaningful relationships established by CURRENT TEXT and
        unambiguous SESSION MEMORY.
    
        Cypher_Code:
        Exactly one executable, non-destructive Neo4j statement.
    
        memory:
        The compact, updated semantic memory for future chunks.
    
        Before returning, verify:
        - no hallucinated information
        - no unsupported entities or relationships
        - schema consistency
        - correct entity reuse
        - correct relationship direction
        - preserved uncertainty and negation
        - valid Cypher
        - exactly one Cypher statement
        - no destructive operations
        - no unnecessary duplication
        - memory contains useful future context and is not a transcript
        """

    # Escape LangChain template braces
    system_prompt_for_langchain = (
        system_prompt
        .replace("{", "{{")
        .replace("}", "}}")
    )

    # -----------------------------
    # Pydantic output schema
    # -----------------------------
    class Entity(BaseModel):
        name: str = Field(description="Name of the entity")
        type: str = Field(
            description="Entity type, e.g. Person, Disease, Hospital"
        )

    class Relationship(BaseModel):
        source: str = Field(description="Source entity name")
        type: str = Field(description="Relationship type")
        target: str = Field(description="Target entity name")

    class GraphExtraction(BaseModel):
        entities: List[Entity]
        relationships: List[Relationship]

        Cypher_Code: str = Field(
            description="Valid executable Neo4j Cypher code"
        )

        memory: str = Field(
            description=(
                "Updated semantic memory encoded as a compact JSON string. "
                "The JSON structure is dynamically determined by the model "
                "according to what information is useful for future context."
            )
        )

    # -----------------------------
    # Neo4j connection
    # -----------------------------
    uri = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")

    if not password:
        raise ValueError("NEO4J_PASSWORD is not set in .env")

    driver = GraphDatabase.driver(
        uri,
        auth=(username, password)
    )

    try:

        # -----------------------------
        # LLM
        # -----------------------------
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            api_key=groq_api_key
        )

        structured_llm = llm.with_structured_output(
            GraphExtraction
        )

        # -----------------------------
        # Prompt
        # -----------------------------
        prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    system_prompt_for_langchain
                ),
                (
                    "human",
                    """
            EXISTING GRAPH SCHEMA:
            {graph_schema}
    
            SESSION MEMORY:
            {memory}
    
            CURRENT TEXT:
            {text}
            """
                )
            ])

        # -----------------------------
        # Chain
        # -----------------------------
        chain = prompt | structured_llm

        # -----------------------------
        # Chunk text
        # -----------------------------
        chunks = split_into_chunks(
            text, target_words=100, max_words=200
        )

        results = []

        # -----------------------------
        # Process each chunk
        # -----------------------------

        memory = {}

        for index, chunk in enumerate(chunks, start=1):

            print(f"\nProcessing chunk {index}/{len(chunks)}")

            schema = get_neo4j_schema(driver)

            result = chain.invoke({
                "graph_schema": schema,
                "memory": json.dumps(memory),
                "text": chunk
            })

            print(result)

            cypher = result.Cypher_Code

            if cypher.strip():
                execute_cypher(cypher, driver)
            else:
                print("No Cypher generated for this chunk.")

            # Convert model-generated JSON string back into Python object
            try:
                memory = json.loads(result.memory)
            except json.JSONDecodeError:
                raise ValueError(
                    f"LLM returned invalid JSON memory:\n{result.memory}"
                )

            results.append({
                "chunk": index,
                "text": chunk,
                "entities": result.entities,
                "relationships": result.relationships,
                "Cypher_Code": cypher
            })

        return results

    finally:
        # Always close Neo4j connection
        driver.close()
if __name__ == "__main__":
    result = process_text_to_graph()
    print(result)