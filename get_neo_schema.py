from neo4j import GraphDatabase
import json


def get_neo4j_schema(driver):
    schema = {
        "node_labels": [],
        "relationship_types": [],
        "node_properties": {},
        "relationship_properties": {},
        "relationships": []
    }

    with driver.session() as session:

        # -----------------------------------------
        # Node labels
        # -----------------------------------------
        result = session.run("""
            CALL db.labels()
            YIELD label
            RETURN label
            ORDER BY label
        """)

        schema["node_labels"] = [
            record["label"]
            for record in result
        ]

        # -----------------------------------------
        # Relationship types
        # -----------------------------------------
        result = session.run("""
            CALL db.relationshipTypes()
            YIELD relationshipType
            RETURN relationshipType
            ORDER BY relationshipType
        """)

        schema["relationship_types"] = [
            record["relationshipType"]
            for record in result
        ]

        # -----------------------------------------
        # Node properties
        # -----------------------------------------
        result = session.run("""
            CALL db.schema.nodeTypeProperties()
            YIELD nodeType, propertyName, propertyTypes
            RETURN nodeType, propertyName, propertyTypes
            ORDER BY nodeType, propertyName
        """)

        for record in result:
            node_type = record["nodeType"]
            property_name = record["propertyName"]
            property_types = record["propertyTypes"]

            if node_type not in schema["node_properties"]:
                schema["node_properties"][node_type] = {}

            schema["node_properties"][node_type][property_name] = property_types

        # -----------------------------------------
        # Relationship properties
        # -----------------------------------------
        result = session.run("""
            CALL db.schema.relTypeProperties()
            YIELD relType, propertyName, propertyTypes
            RETURN relType, propertyName, propertyTypes
            ORDER BY relType, propertyName
        """)

        for record in result:
            rel_type = record["relType"]
            property_name = record["propertyName"]
            property_types = record["propertyTypes"]

            if rel_type not in schema["relationship_properties"]:
                schema["relationship_properties"][rel_type] = {}

            schema["relationship_properties"][rel_type][property_name] = property_types

        # -----------------------------------------
        # Actual relationships
        # -----------------------------------------
        result = session.run("""
            MATCH (a)-[r]->(b)
            RETURN
                labels(a) AS source_labels,
                a.name AS source,
                type(r) AS relation,
                properties(r) AS relation_properties,
                labels(b) AS target_labels,
                b.name AS target
        """)

        for record in result:
            schema["relationships"].append({
                "source": record["source"],
                "source_labels": record["source_labels"],
                "relation": record["relation"],
                "relation_properties": record["relation_properties"],
                "target": record["target"],
                "target_labels": record["target_labels"]
            })

    return schema