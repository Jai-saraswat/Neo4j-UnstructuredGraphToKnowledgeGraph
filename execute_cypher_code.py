def execute_cypher(cypher, driver):
    with driver.session() as session:
        result = session.run(cypher)
        result.consume()

    print("Cypher executed successfully.")